"""Estimate the equally weighted suite gain, clustering repeated tasks together."""
import argparse
import json
from pathlib import Path
import random
import statistics


def suite_mean_delta(reports: list[dict], arm: str, n_boot: int = 5000) -> dict:
    by_split: dict[str, list[dict]] = {}
    seen = set()
    models = set()
    for report in reports:
        key = (report["split"], report["harness"])
        if key in seen:
            raise ValueError(f"Duplicate suite {key}")
        seen.add(key)
        comparison = report["comparisons"][arm]
        models.add((json.dumps(report["base_model_identity"], sort_keys=True), comparison["adapter_sha256"]))
        if (report["base_missing_or_errored"] or comparison["missing_or_errored_trials"]
                or comparison["paired_trials"] != report["expected_trials"]):
            raise ValueError(f"Incomplete paired trials in {key}")
        by_split.setdefault(key[0], []).append(comparison["task_deltas_by_id"])
    groups = []
    for split, suite_deltas in sorted(by_split.items()):
        ids = sorted(suite_deltas[0])
        if not ids or any(set(deltas) != set(ids) for deltas in suite_deltas):
            raise ValueError(f"Suites in {split} must share exactly the same tasks")
        groups.append([sum(deltas[tid] for deltas in suite_deltas) for tid in ids])
    if len(models) > 1:
        raise ValueError("All suites must evaluate the same base and adapter")
    if not groups or n_boot < 2:
        raise ValueError("At least one suite and two bootstrap draws are required")

    def macro(samples) -> float:
        return 100 * sum(statistics.mean(sample) for sample in samples) / len(reports)

    rng = random.Random(7)
    draws = sorted(macro(rng.choices(group, k=len(group)) for group in groups) for _ in range(n_boot))
    return {"arm": arm, "n_suites": len(reports), "n_tasks": sum(map(len, groups)),
            "delta_pass_at_1_pp": round(macro(groups), 2),
            "delta_pass_at_1_ci95_pp": [round(draws[int(0.025 * n_boot)], 2), round(draws[int(0.975 * n_boot)], 2)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    print(json.dumps(suite_mean_delta(reports, args.arm), indent=2))


if __name__ == "__main__":
    main()
