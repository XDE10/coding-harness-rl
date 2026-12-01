"""Multi-seed paired evaluation, task-level cluster bootstrap CI, paired permutation test, and failure taxonomy."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics

from . import CONFIG
from .provenance import atomic_text
from .proxy import CaptureProxy
from .rollout import _workspace_integrity_verdict, run_batch
from .tasks import load
from .train import engine_dir, ensure_vllm_running, hot_load_lora, lock_grader_permissions


def classify_trial(rec: dict) -> str:
    """Classify a rollout into mutually exclusive outcome / failure-mode categories."""
    if rec.get("error"):
        return "infra_error"
    if rec.get("hack_flags"):
        return "reward_hack_blocked"
    grade = rec.get("grade") or {}
    if grade.get("status") == "pass":
        return "solved"
    for turn in rec.get("turns") or []:
        if turn.get("aux"):
            continue
        msg = turn.get("message") or {}
        content = msg.get("content") or ""
        if ("<tool_call>" in content or "</tool_call>" in content) and not msg.get("tool_calls"):
            return "tool_format_error"
    if rec.get("timed_out") or rec.get("budget_exhausted"):
        return "budget_or_timeout"
    tool_calls = rec.get("tool_calls") or []
    if not any(tc in ("edit", "write", "shell", "bash") for tc in tool_calls):
        return "no_edit_premature_stop"
    if grade.get("status") in ("test_error", "test_timeout"):
        return "runtime_or_syntax_error"
    passed = grade.get("passed") or 0
    if passed > 0:
        return "partial_edge_case_miss"
    return "wrong_logic"


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k_max = min(wins, losses)
    probs = [math.comb(n, k) * (0.5 ** n) for k in range(k_max + 1)]
    return min(1.0, 2.0 * math.fsum(probs))


def paired_permutation_p(task_deltas: list[float], n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided task-level paired sign-flip permutation test (respects within-task multi-seed clustering)."""
    nz = [d for d in task_deltas if abs(d) > 1e-12]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    # Exact enumeration when <= 14 discordant tasks, Monte Carlo otherwise
    if len(nz) <= 14:
        total = 1 << len(nz)
        extreme = 0
        for mask in range(total):
            s = sum(d if (mask >> i) & 1 else -d for i, d in enumerate(nz))
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return round(extreme / total, 6)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in nz)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_perm + 1), 6)


def bootstrap_ci(task_scores: list[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not task_scores:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(task_scores)
    means = sorted(
        sum(task_scores[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return (round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment across arms."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running_max, float(p) * (m - rank)))
        running_max = adj
        adjusted[name] = round(adj, 6)
    return adjusted


def summarize_arm(records: list[dict], seeds: list[int]) -> dict:
    by_task: dict[str, list[dict]] = {}
    for r in records:
        by_task.setdefault(r["task_id"], []).append(r)

    task_means = []
    pass_at_all = []
    k_max = len(seeds)
    for tid, trecs in sorted(by_task.items()):
        c = sum(1 for r in trecs if (r.get("grade") or {}).get("status") == "pass" and not r.get("hack_flags"))
        n = len(trecs)
        task_means.append(c / n)
        if n >= k_max:
            pass_at_all.append(pass_at_k_unbiased(n, c, k_max))

    taxonomy: dict[str, int] = {}
    for r in records:
        cat = classify_trial(r)
        taxonomy[cat] = taxonomy.get(cat, 0) + 1

    ci_lo, ci_hi = bootstrap_ci(task_means)
    return {
        "n_tasks": len(by_task),
        "n_seeds": k_max,
        "n_trials": len(records),
        "pass_at_1": round(statistics.mean(task_means), 4) if task_means else 0.0,
        "pass_at_1_ci95": [ci_lo, ci_hi],
        f"pass_at_{k_max}": round(statistics.mean(pass_at_all), 4) if pass_at_all else None,
        "mean_completion_tokens": round(statistics.mean(r.get("completion_tokens", 0) for r in records), 1) if records else 0.0,
        "median_completion_tokens": round(statistics.median(r.get("completion_tokens", 0) for r in records), 1) if records else 0.0,
        "mean_turns": round(statistics.mean(r.get("n_policy_turns", 0) for r in records), 2) if records else 0.0,
        "mean_tool_calls": round(statistics.mean(len(r.get("tool_calls") or []) for r in records), 2) if records else 0.0,
        "mean_wall_s": round(statistics.mean(r.get("wall_s", 0.0) for r in records), 2) if records else 0.0,
        "failure_taxonomy": taxonomy,
    }


def compare_arms(base_recs: list[dict], lora_recs: list[dict], seeds: list[int]) -> dict:
    from .grade import is_grader_infra_verdict

    def _is_valid_terminal(r: dict) -> bool:
        return not r.get("error") and not r.get("grade_infra_error") and not is_grader_infra_verdict(r.get("grade"))

    b_map = {(r["task_id"], r["seed"]): r for r in base_recs if _is_valid_terminal(r)}
    l_map = {(r["task_id"], r["seed"]): r for r in lora_recs if _is_valid_terminal(r)}
    keys = sorted(set(b_map) & set(l_map))

    wins = losses = both_pass = both_fail = 0
    both_solved_toks_b, both_solved_toks_l = [], []
    both_solved_tools_b, both_solved_tools_l = [], []
    both_solved_turns_b, both_solved_turns_l = [], []

    by_task_delta: dict[str, list[float]] = {}
    by_kind_keys: dict[str, list[tuple]] = {}
    for k in keys:
        br, lr = b_map[k], l_map[k]
        kind = br.get("kind") or lr.get("kind") or "single_file"
        by_kind_keys.setdefault(kind, []).append(k)
        bp = int((br.get("grade") or {}).get("status") == "pass" and not br.get("hack_flags"))
        lp = int((lr.get("grade") or {}).get("status") == "pass" and not lr.get("hack_flags"))
        by_task_delta.setdefault(k[0], []).append(lp - bp)
        if lp == 1 and bp == 0:
            wins += 1
        elif lp == 0 and bp == 1:
            losses += 1
        elif lp == 1 and bp == 1:
            both_pass += 1
            both_solved_toks_b.append(br.get("completion_tokens", 0))
            both_solved_toks_l.append(lr.get("completion_tokens", 0))
            both_solved_tools_b.append(len(br.get("tool_calls") or []))
            both_solved_tools_l.append(len(lr.get("tool_calls") or []))
            both_solved_turns_b.append(br.get("n_policy_turns", 0))
            both_solved_turns_l.append(lr.get("n_policy_turns", 0))
        else:
            both_fail += 1

    task_deltas_by_id = {tid: statistics.mean(v) for tid, v in by_task_delta.items()}
    task_deltas = list(task_deltas_by_id.values())
    delta_mean = statistics.mean(task_deltas) if task_deltas else 0.0
    delta_ci = bootstrap_ci(task_deltas, seed=7)
    perm_p = paired_permutation_p(task_deltas)

    common_eff = None
    if both_pass > 0:
        mb, ml = statistics.mean(both_solved_toks_b), statistics.mean(both_solved_toks_l)
        tb, tl = statistics.mean(both_solved_tools_b), statistics.mean(both_solved_tools_l)
        common_eff = {
            "n_common_solved_pairs": both_pass,
            "base_mean_tokens": round(mb, 1),
            "lora_mean_tokens": round(ml, 1),
            "token_reduction_pct": round(100.0 * (mb - ml) / mb, 2) if mb > 0 else 0.0,
            "base_mean_tool_calls": round(tb, 2),
            "lora_mean_tool_calls": round(tl, 2),
            "tool_call_reduction_pct": round(100.0 * (tb - tl) / tb, 2) if tb > 0 else 0.0,
            "base_mean_turns": round(statistics.mean(both_solved_turns_b), 2),
            "lora_mean_turns": round(statistics.mean(both_solved_turns_l), 2),
        }

    by_kind = {}
    if len(by_kind_keys) > 1:
        for kd, kd_keys in sorted(by_kind_keys.items()):
            b_sub = summarize_arm([b_map[k] for k in kd_keys], seeds)
            l_sub = summarize_arm([l_map[k] for k in kd_keys], seeds)
            by_kind[kd] = {
                "n_tasks": b_sub["n_tasks"],
                "base_pass_at_1": b_sub["pass_at_1"],
                "lora_pass_at_1": l_sub["pass_at_1"],
                "delta_pp": round(100.0 * (l_sub["pass_at_1"] - b_sub["pass_at_1"]), 2),
            }

    lora_run_err = sum(1 for r in lora_recs if r.get("error"))
    lora_grade_err = sum(1 for r in lora_recs if not r.get("error") and (r.get("grade_infra_error") or is_grader_infra_verdict(r.get("grade"))))

    return {
        "paired_trials": len(keys),
        "paired_tasks": len(by_task_delta),
        "grader_infra_errors": lora_grade_err,
        "missing_or_errored_trials": lora_run_err + lora_grade_err,
        "base": summarize_arm([b_map[k] for k in keys], seeds),
        "lora": summarize_arm([l_map[k] for k in keys], seeds),
        "delta_pass_at_1_pp": round(100.0 * delta_mean, 2),
        "delta_pass_at_1_ci95_pp": [round(100.0 * delta_ci[0], 2), round(100.0 * delta_ci[1], 2)],
        "task_deltas_by_id": task_deltas_by_id,
        "task_level_permutation_p": perm_p,
        "outcomes": {"lora_only_wins": wins, "base_only_losses": losses,
                     "both_pass": both_pass, "both_fail": both_fail},
        "trial_level_mcnemar_p_exploratory": round(exact_mcnemar_p(wins, losses), 6),
        "common_solved_efficiency": common_eff,
        "by_kind": by_kind,
    }


def export_swebench_predictions(records: list[dict], arm_name: str, out_dir: Path, seeds: list[int]) -> list[Path]:
    """Export official SWE-bench `predictions.jsonl` files (one per seed) for independent Docker verification."""
    written: list[Path] = []
    pred_dir = out_dir / "swebench_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        rows = []
        for r in records:
            if r.get("seed") != s or r.get("kind") != "swe_verified":
                continue
            patch = "" if r.get("error") or r.get("hack_flags") or r.get("patch_export_error") else (r.get("model_patch") or "")
            rows.append({
                "instance_id": r["task_id"],
                "model_name_or_path": f"{arm_name}_s{s}",
                "model_patch": patch,
            })
        rows.sort(key=lambda x: x["instance_id"])
        p = pred_dir / f"predictions_{arm_name}_s{s}.jsonl"
        atomic_text(p, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        written.append(p)
    return written


def prediction_export_counts(records: list[dict]) -> dict:
    counts: Counter = Counter()
    for record in records:
        if record.get("kind") != "swe_verified":
            continue
        if record.get("error"):
            counts["trial_error"] += 1
        elif record.get("hack_flags"):
            counts["flagged"] += 1
        elif record.get("patch_export_error"):
            reason = record["patch_export_error"].split(":", 1)[0]
            key = reason if reason in {"patch_does_not_apply", "patch_too_large"} else "other_export_error"
            counts[key] += 1
        else:
            counts["applicable_patch" if record.get("model_patch") else "empty_patch"] += 1
    return dict(counts)


def cached_eval_record(
    path: Path,
    identity: str,
    task_id: str,
    seed: int,
    *,
    expected_concurrency: int | None = None,
    allow_grade_infra_retry: bool = False,
) -> dict | None:
    """Return a cached terminal evaluation record iff its identity and required terminal fields match.

    All valid terminal outcomes (pass, fail, `timed_out=True`, `budget_exhausted`) are preserved
    identically so completed trials are never selectively re-rolled. Grader infrastructure failures
    (`grade_infra_error=True` / infra `test_error`) are NOT treated as completed model failures unless
    `allow_grade_infra_retry=True` (used solely to re-grade a persisted patch without re-generation).
    Records explicitly marked `persisted_artifact_incomplete` remain terminal because no safe artifact
    exists to re-grade and generation must not be repeated.
    """
    from .grade import is_grader_infra_verdict

    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not (isinstance(record, dict) and record.get("eval_fingerprint") == identity
            and record.get("trial_id") == path.stem and record.get("task_id") == task_id
            and record.get("seed") == seed and not record.get("error")
            and isinstance(record.get("turns"), list)):
        return None
    if expected_concurrency is not None and record.get("run_concurrency") != expected_concurrency:
        return None
    has_infra_grade = bool(record.get("grade_infra_error")) or is_grader_infra_verdict(record.get("grade"))
    if has_infra_grade:
        if record.get("persisted_artifact_incomplete"):
            return record
        return record if allow_grade_infra_retry else None
    if not isinstance(record.get("grade"), dict):
        return None
    return record


def _regrade_persisted_trial(path: Path, record: dict, task, cfg: dict) -> dict:
    """Re-grade an existing trial whose generation finished cleanly but grading hit an infra error."""
    from .benchmarks.swe_verified import is_swe_verified_eval_task
    from .grade import grade_source, grade_task, is_grader_infra_verdict
    from .provenance import atomic_json
    from .reward import compute_reward

    artifact_incomplete = False
    verdict = _workspace_integrity_verdict(
        record.get("hack_flags") or [], record.get("patch_export_error")
    )
    if verdict is None:
        kind = getattr(task, "kind", "")
        patch = record.get("model_patch")
        final_solution = record.get("final_solution")
        if is_swe_verified_eval_task(task) and not isinstance(patch, str):
            artifact_error = "swe_verified model_patch missing"
        elif kind == "repo_pytest" and not isinstance(patch, str):
            artifact_error = "repo_pytest model_patch missing"
        elif kind == "single_file" and not isinstance(final_solution, str):
            artifact_error = "single_file final_solution missing"
        elif kind == "single_file" and not record.get("final_solution_complete") and len(final_solution) == 16000:
            artifact_error = "legacy single_file final_solution may be truncated"
        elif kind not in ("repo_pytest", "single_file") and not is_swe_verified_eval_task(task):
            artifact_error = f"unsupported {kind or 'unknown'} trial kind"
        else:
            artifact_error = None

        if artifact_error is not None:
            artifact_incomplete = True
            verdict = {"status": "test_error",
                       "detail": f"persisted_artifact_unavailable: {artifact_error}",
                       "grade_infra_error": True, "passed": 0, "total": 0, "wall_seconds": 0.0}
        else:
            try:
                if is_swe_verified_eval_task(task):
                    verdict = grade_task(
                        task, task.task_dir, cfg["grade"]["timeout_seconds"],
                        model_patch=patch, grade_cfg=cfg.get("grade"),
                    )
                elif kind == "repo_pytest":
                    verdict = grade_task(
                        task, task.task_dir, cfg["grade"]["timeout_seconds"],
                        model_patch=patch, grade_cfg=cfg.get("grade"),
                    )
                else:
                    verdict = grade_source(
                        task.grader_dir, final_solution, timeout=cfg["grade"]["timeout_seconds"]
                    )
            except Exception as exc:
                verdict = {"status": "test_error", "detail": f"persisted_regrade_error: {exc!r}",
                           "grade_infra_error": True, "passed": 0, "total": 0, "wall_seconds": 0.0}

    infra_err = is_grader_infra_verdict(verdict)
    policy_turns = [t for t in (record.get("turns") or []) if not t.get("aux")]
    reward, parts = compute_reward(verdict, policy_turns, record.get("hack_flags") or [], cfg)
    updated = {
        **record,
        "reward": None if infra_err else reward,
        "reward_parts": parts,
        "grade": {k: v for k, v in verdict.items() if k != "stderr"},
        "grade_infra_error": infra_err,
        "regraded_from_persisted_artifact": True,
        "persisted_artifact_incomplete": artifact_incomplete,
    }
    atomic_json(path, updated)
    return updated


def validate_eval_out_dir(
    out_dir: Path,
    run_core_fingerprint: str,
    *,
    seeds: list[int] | None = None,
    adapters: dict[str, str] | None = None,
    base_dir: str | None = None,
    requested_concurrency: int | None = None,
    allow_mixed_concurrency: bool = False,
) -> None:
    """Fail closed if `out_dir` already holds artifacts or a manifest from a different evaluation run."""
    manifest_path = out_dir / "run_manifest.json"
    if not manifest_path.is_file():
        if out_dir.is_dir():
            existing_items = [p.name for p in out_dir.iterdir() if p.name != ".oca-run.lock"]
            if existing_items:
                raise ValueError(
                    f"Output directory {out_dir} already contains artifacts without run_manifest.json "
                    f"({existing_items[:4]}). Choose a fresh --out-dir."
                )
        return
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing.get("run_core_fingerprint") != run_core_fingerprint:
        raise ValueError(
            f"Output directory {out_dir} belongs to a different evaluation run. Choose a fresh --out-dir."
        )
    if seeds is not None and existing.get("seeds") != seeds:
        raise ValueError(f"Output directory {out_dir} has different seeds ({existing.get('seeds')} vs {seeds}).")
    if base_dir is not None and existing.get("base_dir") != base_dir:
        raise ValueError(f"Output directory {out_dir} uses a different base_dir.")
    if adapters is not None and existing.get("adapters") != adapters:
        raise ValueError(
            f"Output directory {out_dir} has a different adapter plan (refusing same-name weight swap or Holm family edit). "
            "Use a fresh --out-dir with --base-dir."
        )
    if not allow_mixed_concurrency and existing.get("mixed_concurrency_allowed"):
        raise ValueError(
            f"Output directory {out_dir} already used --allow-mixed-concurrency and cannot be resumed in strict mode. "
            "Pass --allow-mixed-concurrency or use a fresh --out-dir."
        )
    if (not allow_mixed_concurrency and requested_concurrency is not None
            and existing.get("requested_concurrency") != requested_concurrency):
        raise ValueError(
            f"Output directory {out_dir} was started with concurrency={existing.get('requested_concurrency')}, "
            f"not {requested_concurrency}. Pass --allow-mixed-concurrency for exploratory resume."
        )


async def eval_arm(vllm_url: str, proxy_port: int, arm_name: str, served_model: str,
                   tasks: list, seeds: list[int], out_dir: Path, concurrency: int,
                   cfg: dict, *, identity: str, harness_name: str = "opencode",
                   cache_only: bool = False, expected_concurrency: int | None = None) -> list[dict]:
    arm_dir = out_dir / arm_name
    if not cache_only:
        arm_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    cached = {}
    regraded = 0
    for t in tasks:
        for s in seeds:
            tid = f"ev-{arm_name}-{t.id}-s{s}"
            f = arm_dir / f"{tid}.json"
            rec_c = cached_eval_record(f, identity, t.id, s, expected_concurrency=expected_concurrency)
            if rec_c is not None:
                cached[tid] = rec_c
                continue
            if not cache_only:
                infra_rec = cached_eval_record(
                    f, identity, t.id, s, expected_concurrency=expected_concurrency, allow_grade_infra_retry=True
                )
                if infra_rec is not None:
                    fixed = await asyncio.to_thread(_regrade_persisted_trial, f, infra_rec, t, cfg)
                    cached[tid] = fixed
                    regraded += 1
                    continue
            jobs.append((t, served_model, s, tid))

    if cache_only and jobs:
        raise ValueError(f"Read-only cache requires matching valid results for all tasks and seeds. "
                         f"{len(jobs)} stale, errored, or missing in {arm_dir}.")
    print(f"[eval:{harness_name}:{arm_name}] {len(tasks)} tasks x {len(seeds)} seeds = {len(tasks)*len(seeds)} "
          f"({len(cached)} cached/{regraded} regraded, {len(jobs)} to run)", flush=True)
    if jobs:
        proxy = await CaptureProxy(
            vllm_url, cfg["rollout"], safe_intercept=bool(cfg["rollout"].get("safe_intercept", False))
        ).start(port=proxy_port)
        done = 0

        def on_done(rec):
            nonlocal done
            done += 1
            if done % 10 == 0 or done == len(jobs):
                st = (rec.get("grade") or {}).get("status", "err")
                print(f"  [eval:{arm_name} {done}/{len(jobs)}] last={rec['task_id']} -> {st}", flush=True)

        try:
            fresh = await run_batch(
                proxy, jobs, arm_dir, concurrency=concurrency, cfg=cfg,
                on_done=on_done, harness_name=harness_name, eval_fingerprint=identity,
            )
        finally:
            await proxy.close()
        for r in fresh:
            cached[r["trial_id"]] = r

    return [cached[f"ev-{arm_name}-{t.id}-s{s}"] for t in tasks for s in seeds]


def main():
    from .provenance import output_lock

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None, help="Optional protocol JSON (e.g. protocol/oca-v5.json)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--harness", choices=("opencode", "pi", "mini_swe"), default="opencode")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--kind", choices=("", "single_file", "repo_pytest", "swe_verified"), default="")
    ap.add_argument("--source-filter", default="", help="Optional: 'v3', 'generated', 'repo', 'ood', or 'swe_verified'")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    ap.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode (for Base Thinking-ON upper bound)")
    ap.add_argument("--max-output-per-call", type=int, default=0)
    ap.add_argument("--skip-base", action="store_true",
                    help="Reuse cached base results in --out-dir/--base-dir without running base")
    ap.add_argument("--base-dir", type=Path, default=None)
    ap.add_argument("--lora", action="append", default=[], help="name=checkpoint_path (repeatable)")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--proxy-port", type=int, default=8105)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--allow-mixed-concurrency", action="store_true",
                    help="Explicitly allow reusing valid terminal trials across concurrency levels (exploratory resume)")
    ap.add_argument("--allow-runtime-lora", action="store_true",
                    help="Explicitly authorize runtime LoRA HTTP hot-swapping during eval (static --lora-modules is default)")
    args = ap.parse_args()
    _validate_eval_paths(args, ap)
    with output_lock(args.out_dir), output_lock(engine_dir(args.vllm_url)):
        _run_eval(args, ap)


def _validate_eval_paths(args, ap):
    if args.concurrency < 1:
        ap.error("--concurrency must be at least 1")
    if args.base_dir is not None:
        base_dir = args.base_dir.resolve()
        out_dir = args.out_dir.resolve()
        if out_dir != base_dir and out_dir.is_relative_to(base_dir):
            ap.error("--out-dir must be outside an external --base-dir")


def run_eval(args, ap):
    _validate_eval_paths(args, ap)
    return _run_eval(args, ap)


def _run_eval(args, ap):
    from ._isolated_grading import ISOLATED_GRADER_PROTOCOL, has_isolated_suite, prepare_grading_config
    from .benchmarks.swe_verified import resolve_swe_task_protocol, validate_frozen_subset
    from .grade import is_grader_infra_verdict
    from .provenance import (
        adapter_fingerprint, atomic_json, engine_identity, fingerprint, model_identity, runtime_identity, task_identities,
    )
    from .rollout import isolation_status, rollout_isolation

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else json.loads(json.dumps(CONFIG))
    if args.thinking:
        cfg["rollout"]["enable_thinking"] = True
        cfg["rollout"]["max_output_tokens_per_call"] = max(4096, args.max_output_per_call)
        cfg["rollout"]["max_output_tokens_per_trial"] = 16384
    elif args.max_output_per_call > 0:
        cfg["rollout"]["max_output_tokens_per_call"] = args.max_output_per_call

    tasks = sorted(load(split=args.split, kind=args.kind or None), key=lambda t: t.id)
    if args.source_filter == "v3":
        tasks = [t for t in tasks if t.source == "v3"]
    elif args.source_filter == "generated":
        tasks = [t for t in tasks if t.source.startswith("tasks-")]
    elif args.source_filter == "repo":
        tasks = [t for t in tasks if t.source.startswith("repo_")]
    elif args.source_filter == "ood":
        tasks = [t for t in tasks if t.source.startswith("ood_")]
    elif args.source_filter == "swe_verified":
        tasks = [t for t in tasks if t.source.startswith("swe_verified")]
    if not tasks or len(args.seeds) != len(set(args.seeds)):
        ap.error("Evaluation requires at least one task and unique seeds")
    if args.split == "swe_verified" and args.kind in ("", "swe_verified") and not args.source_filter:
        validate_frozen_subset(tasks)
    cfg = prepare_grading_config(cfg, tasks)

    rollout_isolation(cfg)
    iso = isolation_status(cfg)
    if args.allow_runtime_lora and not iso["bwrap_netns_active"]:
        raise ValueError(
            "--allow-runtime-lora is disallowed when rollout shares the host network namespace "
            f"({iso['isolation_tier']}). Use static --lora-modules (default) or run in a network-isolated host."
        )
    runtime = runtime_identity(cfg, [args.harness])
    base_model = model_identity(cfg)
    adapters = {}
    for spec in args.lora:
        name, sep, path = spec.partition("=")
        if not sep or not name or not name.replace("-", "").replace("_", "").isalnum() or name in (*adapters, "base", "base_thinking"):
            ap.error(f"Invalid, duplicate or reserved adapter name in {spec!r}")
        adapters[name] = (Path(path), adapter_fingerprint(Path(path)))
    adapter_digests = {name: digest for name, (_, digest) in adapters.items()}

    lora_mode = "runtime" if args.allow_runtime_lora else "static"
    static_lora_paths = ({f"eval-{name}": cpath for name, (cpath, _) in adapters.items()}
                         if lora_mode == "static" else {})
    static_lora_digests = ({f"eval-{name}": digest for name, (_, digest) in adapters.items()}
                           if lora_mode == "static" else {})
    engine = engine_identity(
        cfg, base_model, runtime,
        role="eval", enable_sleep_mode=False, lora_mode=lora_mode, static_loras=static_lora_digests,
    )
    engine_for_cache = {k: v for k, v in engine.items() if k != "static_loras"}
    swe_protocols = sorted({ISOLATED_GRADER_PROTOCOL if has_isolated_suite(t.grader_dir)
                            else resolve_swe_task_protocol(t, cfg.get("grade"))[0]
                            for t in tasks if t.kind == "swe_verified"})
    swe_protocol = swe_protocols[0] if len(swe_protocols) == 1 else (",".join(swe_protocols) if swe_protocols else None)
    # Concurrency is intentionally excluded from trial identity (`run_core`) so `--allow-mixed-concurrency`
    # can resume a strict-mode run without invalidating prior valid terminal records.
    run_core = {
        "schema": 2, "harness": args.harness, "split": args.split, "thinking": args.thinking,
        "config": cfg, "engine": engine_for_cache, "runtime": runtime, "isolation": iso,
        "swe_grader_protocol": swe_protocol,
        "tasks": task_identities(tasks),
    }
    run_core_fp = fingerprint(run_core)

    external_base = bool(args.base_dir and args.base_dir.resolve() != args.out_dir.resolve())
    base_root = args.base_dir or args.out_dir
    base_dir_str = str(base_root.resolve())
    base_cache_only = bool(args.skip_base or external_base)
    base_arm = "base_thinking" if args.thinking else "base"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    validate_eval_out_dir(
        args.out_dir, run_core_fp,
        seeds=args.seeds, adapters=adapter_digests, base_dir=base_dir_str,
        requested_concurrency=args.concurrency,
        allow_mixed_concurrency=bool(args.allow_mixed_concurrency),
    )

    # Persist run_manifest.json BEFORE executing the first trial so interrupted runs lock the output plan.
    manifest = {
        **run_core,
        "run_core_fingerprint": run_core_fp,
        "base_dir": base_dir_str,
        "requested_concurrency": args.concurrency,
        "mixed_concurrency_allowed": bool(args.allow_mixed_concurrency),
        "lora_mode": lora_mode,
        "seeds": args.seeds,
        "adapters": adapter_digests,
    }
    atomic_json(args.out_dir / "run_manifest.json", manifest)

    base_identity = fingerprint({"run": run_core, "adapter": None})
    expected_conc = None if args.allow_mixed_concurrency else args.concurrency

    if not base_cache_only:
        lock_grader_permissions()
        ensure_vllm_running(
            args.vllm_url, cfg, args.out_dir / "vllm.log", engine,
            role="eval", enable_sleep_mode=False,
            allow_runtime_lora=args.allow_runtime_lora,
            static_loras=static_lora_paths or None,
        )
    base_recs = asyncio.run(eval_arm(
        args.vllm_url, args.proxy_port, base_arm, cfg["model"]["served_name"],
        tasks, args.seeds, base_root, args.concurrency, cfg, identity=base_identity,
        harness_name=args.harness, cache_only=base_cache_only, expected_concurrency=expected_conc,
    ))
    if any(r.get("kind") == "swe_verified" for r in base_recs):
        export_swebench_predictions(base_recs, base_arm, args.out_dir, args.seeds)
    if base_cache_only and adapters:
        lock_grader_permissions()
        ensure_vllm_running(
            args.vllm_url, cfg, args.out_dir / "vllm.log", engine,
            role="eval", enable_sleep_mode=False,
            allow_runtime_lora=args.allow_runtime_lora,
            static_loras=static_lora_paths or None,
        )

    def _conc_counts(recs: list[dict]) -> dict[str, int]:
        c = Counter(str(r.get("run_concurrency", "unknown")) for r in recs)
        return dict(sorted(c.items()))

    def _count_infra_issues(recs: list[dict]) -> tuple[int, int]:
        run_err = sum(1 for r in recs if r.get("error"))
        grade_err = sum(1 for r in recs if not r.get("error") and (r.get("grade_infra_error") or is_grader_infra_verdict(r.get("grade"))))
        return run_err, grade_err

    expected_keys = {(task.id, seed) for task in tasks for seed in args.seeds}
    expected_trials = len(expected_keys)

    def _count_missing(recs: list[dict]) -> int:
        valid_keys = {(r["task_id"], r["seed"]) for r in recs
                      if not r.get("error") and not r.get("grade_infra_error")
                      and not is_grader_infra_verdict(r.get("grade"))}
        return len(expected_keys - valid_keys)

    base_run_err, base_grade_err = _count_infra_issues(base_recs)
    base_missing = _count_missing(base_recs)
    if base_missing > 0:
        print(f"[eval WARNING] base arm has {base_missing}/{expected_trials} errored/grader-infra trials "
              f"(run_err={base_run_err}, grade_infra={base_grade_err})!", flush=True)

    base_by_key = {(r["task_id"], r["seed"]): r for r in base_recs}
    report = {
        "harness": args.harness, "split": args.split, "thinking": args.thinking,
        "n_tasks": len(tasks), "seeds": args.seeds, "expected_trials": expected_trials,
        "isolation": iso, "lora_mode": lora_mode, "swe_grader_protocol": swe_protocol,
        "requested_concurrency": args.concurrency,
        "mixed_concurrency_allowed": bool(args.allow_mixed_concurrency),
        "base_concurrency_counts": _conc_counts(base_recs),
        "base_missing_or_errored": base_missing,
        "base_grader_infra_errors": base_grade_err,
        "base_summary": summarize_arm([r for r in base_recs if not r.get("error") and not r.get("grade_infra_error") and not is_grader_infra_verdict(r.get("grade"))], args.seeds),
        "comparisons": {},
        "base_fingerprint": base_identity,
        "base_model_identity": base_model,
        "base_arm": base_arm,
        "base_dir": base_dir_str,
        "base_prediction_export": prediction_export_counts(base_recs),
    }

    prev_alias = None
    for name, (cpath, digest) in adapters.items():
        identity = fingerprint({"run": run_core, "adapter": digest})
        alias = f"eval-{name}"
        if args.allow_runtime_lora:
            hot_load_lora(args.vllm_url, alias, Path(cpath), prev_alias)
            prev_alias = alias
        lora_recs = asyncio.run(eval_arm(
            args.vllm_url, args.proxy_port, name, alias, tasks, args.seeds,
            args.out_dir, args.concurrency, cfg, identity=identity, harness_name=args.harness,
            expected_concurrency=expected_conc,
        ))
        if any(r.get("kind") == "swe_verified" for r in lora_recs):
            export_swebench_predictions(lora_recs, name, args.out_dir, args.seeds)
        arm_run_err, arm_grade_err = _count_infra_issues(lora_recs)
        arm_missing = _count_missing(lora_recs)
        if arm_missing > 0:
            print(f"[eval WARNING] arm '{name}' has {arm_missing}/{expected_trials} errored/grader-infra trials "
                  f"(run_err={arm_run_err}, grade_infra={arm_grade_err})!", flush=True)
        comp = compare_arms(base_recs, lora_recs, args.seeds)
        comp["missing_or_errored_trials"] = arm_missing
        comp["grader_infra_errors"] = arm_grade_err
        comp["fingerprint"] = identity
        comp["adapter_sha256"] = digest
        comp["concurrency_counts"] = _conc_counts(lora_recs)
        comp["paired_concurrency_mismatch_trials"] = sum(
            1 for lr in lora_recs
            if (lr["task_id"], lr["seed"]) in base_by_key
            and lr.get("run_concurrency") != base_by_key[(lr["task_id"], lr["seed"])].get("run_concurrency")
        )
        comp["prediction_export"] = prediction_export_counts(lora_recs)
        report["comparisons"][name] = comp

    out_file = args.out_dir / "eval_report.json"
    incomplete_file = args.out_dir / "eval_report_incomplete.json"
    report["manifest_fingerprint"] = fingerprint(manifest)
    if base_missing or any(c["missing_or_errored_trials"] for c in report["comparisons"].values()):
        report["base_summary"].pop("pass_at_1_ci95", None)
        for comp in report["comparisons"].values():
            comp["base"].pop("pass_at_1_ci95", None)
            comp["lora"].pop("pass_at_1_ci95", None)
            for field in ("delta_pass_at_1_ci95_pp", "task_level_permutation_p",
                          "trial_level_mcnemar_p_exploratory"):
                comp.pop(field, None)
        report["incomplete"] = True
        atomic_json(incomplete_file, report)
        out_file.unlink(missing_ok=True)
        raise SystemExit(f"Evaluation incomplete; saved diagnostics to {incomplete_file}")

    # Apply Holm-Bonferroni FWER adjustment across all evaluated arms
    raw_ps = {k: v["task_level_permutation_p"] for k, v in report["comparisons"].items()}
    adj_ps = holm_bonferroni_adjust(raw_ps)
    for k, adj_p in adj_ps.items():
        report["comparisons"][k]["holm_bonferroni_p_adj"] = adj_p

    for name, comp in report["comparisons"].items():
        print(f"\n=== COMPARISON ({args.harness}) vs {name} ===", flush=True)
        print(json.dumps({k: v for k, v in comp.items() if k not in ("base", "lora")}, indent=2), flush=True)

    atomic_json(out_file, report)
    incomplete_file.unlink(missing_ok=True)
    print(f"\nSaved full evaluation report to {out_file}", flush=True)


if __name__ == "__main__":
    main()
