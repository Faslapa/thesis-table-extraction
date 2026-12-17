"""Out-of-sample estimate for the threshold selection rule.

The sweep in evaluate.py picks thresholds on the same 80 tables it then reports, so the
figure it quotes for the selected setting is an in-sample one. This script measures how
much of that figure survives when selection and evaluation use different tables.

Repeated stratified k-fold over the development tables: the knee rule is applied to the
training folds only, and the thresholds it picks are scored on the fold left out. Every
table is scored exactly once per repeat, by thresholds that never saw it. No model is
called: tier outcomes are replayed from the saved records.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade.evaluate import simulate_policy
from tqcascade.routing import RoutingPolicy
from tqcascade.select_and_ablate import select_thresholds

ACCEPT_VALUES = [round(0.60 + 0.05 * i, 2) for i in range(8)]
RULE_VALUES = [round(0.45 + 0.05 * i, 2) for i in range(7)]
LOCAL_VALUES = [round(0.25 + 0.05 * i, 2) for i in range(10)]

SELECTION_RULES = {
    "knee": "rule_D_knee_point",
    "cheapest_within_1pct": "rule_B_cheapest_within_1pct_of_best",
}


def threshold_grid() -> list[tuple[float, float, float]]:
    return [
        (accept, rule, local)
        for accept in ACCEPT_VALUES
        for rule in RULE_VALUES
        if rule <= accept
        for local in LOCAL_VALUES
        if local <= rule
    ]


def per_item_outcomes(records, base: RoutingPolicy) -> dict:
    """For every threshold setting, the TEDS and cost each table ends with."""
    outcomes = {}
    for accept, rule, local in threshold_grid():
        result = simulate_policy(records, base.with_thresholds(accept=accept, rule=rule, local=local))
        outcomes[(accept, rule, local)] = [
            (item["teds_after"], item["cost"]) for item in result["per_item"]
        ]
    return outcomes


def grid_on(outcomes: dict, indexes: list[int]) -> list[dict]:
    """The sweep grid as it would look if only these tables existed."""
    grid = []
    for (accept, rule, local), items in outcomes.items():
        grid.append(
            {
                "accept": accept,
                "rule": rule,
                "local": local,
                "mean_teds": round(statistics.mean(items[i][0] for i in indexes), 4),
                "total_cost": round(sum(items[i][1] for i in indexes), 4),
            }
        )
    return grid


def stratified_folds(records, k: int, rng: random.Random) -> list[list[int]]:
    """k folds with each severity level spread evenly across them."""
    folds: list[list[int]] = [[] for _ in range(k)]
    by_severity: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_severity.setdefault(record["severity"], []).append(index)
    offset = 0
    for severity in sorted(by_severity):
        members = by_severity[severity]
        rng.shuffle(members)
        for position, index in enumerate(members):
            folds[(position + offset) % k].append(index)
        offset += len(members)
    return folds


def cross_validate(records, k: int = 5, repeats: int = 200, seed: int = 20260919) -> dict:
    base = RoutingPolicy()
    outcomes = per_item_outcomes(records, base)
    everything = list(range(len(records)))
    rng = random.Random(seed)

    report = {}
    for label, rule_key in SELECTION_RULES.items():
        in_sample = select_thresholds(grid_on(outcomes, everything))[rule_key]
        teds_runs, cost_runs, optimism = [], [], []
        chosen = Counter()
        fold_rng = random.Random(rng.random())
        for _ in range(repeats):
            folds = stratified_folds(records, k, fold_rng)
            scored = [None] * len(records)
            for fold in folds:
                held_out = set(fold)
                training = [i for i in everything if i not in held_out]
                pick = select_thresholds(grid_on(outcomes, training))[rule_key]
                key = (pick["accept"], pick["rule"], pick["local"])
                chosen[key] += 1
                for i in fold:
                    scored[i] = outcomes[key][i]
                train_teds = pick["mean_teds"]
                test_teds = statistics.mean(outcomes[key][i][0] for i in fold)
                optimism.append(train_teds - test_teds)
            teds_runs.append(statistics.mean(s[0] for s in scored))
            cost_runs.append(sum(s[1] for s in scored))

        report[label] = {
            "in_sample": {
                "thresholds": [in_sample["accept"], in_sample["rule"], in_sample["local"]],
                "mean_teds": in_sample["mean_teds"],
                "total_cost": in_sample["total_cost"],
            },
            "out_of_sample": {
                "mean_teds": round(statistics.mean(teds_runs), 4),
                "mean_teds_sd_across_repeats": round(statistics.pstdev(teds_runs), 4),
                "mean_teds_min": round(min(teds_runs), 4),
                "mean_teds_max": round(max(teds_runs), 4),
                "total_cost": round(statistics.mean(cost_runs), 3),
                "total_cost_sd_across_repeats": round(statistics.pstdev(cost_runs), 3),
            },
            "mean_train_minus_test_teds": round(statistics.mean(optimism), 4),
            "selections": [
                {"thresholds": list(key), "share": round(count / (repeats * k), 4)}
                for key, count in chosen.most_common(8)
            ],
            "distinct_selections": len(chosen),
            "share_by_threshold": {
                name: {
                    str(value): round(sum(c for key, c in chosen.items() if key[position] == value) / (repeats * k), 4)
                    for value in sorted({key[position] for key in chosen})
                }
                for position, name in enumerate(("accept", "rule", "local"))
            },
        }

    initial = base.with_thresholds(accept=0.80, rule=0.65, local=0.50)
    fixed = simulate_policy(records, initial)
    return {
        "n_tables": len(records),
        "folds": k,
        "repeats": repeats,
        "seed": seed,
        "configurations": len(outcomes),
        "fixed_in_advance": {
            "thresholds": [0.80, 0.65, 0.50],
            "mean_teds": fixed["mean_teds_after"],
            "total_cost": fixed["total_cost"],
            "note": "set before the benchmark existed, so not a selection on these tables",
        },
        "rules": report,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260919)
    args = parser.parse_args()

    base = Path(args.eval_dir)
    records = json.loads((base / "records.json").read_text())
    result = cross_validate(records, k=args.folds, repeats=args.repeats, seed=args.seed)
    (base / "threshold_cv.json").write_text(json.dumps(result, indent=2))

    print(f"{result['n_tables']} tables, {result['folds']}-fold x {result['repeats']} repeats, "
          f"{result['configurations']} settings\n")
    fixed = result["fixed_in_advance"]
    print(f"fixed in advance {fixed['thresholds']}: TEDS {fixed['mean_teds']}, cost {fixed['total_cost']}\n")
    for label, row in result["rules"].items():
        ins, out = row["in_sample"], row["out_of_sample"]
        print(f"{label}:")
        print(f"  in-sample      {ins['thresholds']}  TEDS {ins['mean_teds']}  cost {ins['total_cost']}")
        print(f"  out-of-sample  TEDS {out['mean_teds']} (sd {out['mean_teds_sd_across_repeats']}, "
              f"range {out['mean_teds_min']}-{out['mean_teds_max']})  "
              f"cost {out['total_cost']} (sd {out['total_cost_sd_across_repeats']})")
        print(f"  train minus test TEDS: {row['mean_train_minus_test_teds']}")
        print(f"  {row['distinct_selections']} distinct selections; most frequent:")
        for pick in row["selections"][:5]:
            print(f"    {pick['thresholds']}  {pick['share']:.1%}")
    print(f"\nWrote {base / 'threshold_cv.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
