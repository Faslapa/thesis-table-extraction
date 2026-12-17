"""Threshold selection and systematic component ablation.

Both run entirely over cached tier outcomes, so neither costs a model call.

Threshold selection replaces hand-picked cut-offs with an explicit operating rule.
Several rules are evaluated and reported, because "which thresholds are best" has no
answer until you say what you are optimising for — and saying so is the point.

The ablation removes one component at a time from the full framework and reports the
change in quality and cost. A component that costs nothing and changes nothing should
be dropped; one that costs nothing and helps should stay.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataclasses

from tqcascade.evaluate import simulate_policy
from tqcascade.routing import (
    FRONTIER_LLM,
    LOCAL_LLM,
    RULE_REPAIR,
    RoutingPolicy,
)


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def pareto_frontier(grid):
    frontier = []
    for point in grid:
        dominated = any(
            other["total_cost"] <= point["total_cost"]
            and other["mean_teds"] >= point["mean_teds"]
            and (
                other["total_cost"] < point["total_cost"]
                or other["mean_teds"] > point["mean_teds"]
            )
            for other in grid
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier, key=lambda p: p["total_cost"])


def select_thresholds(grid):
    """Apply several explicit selection rules and report what each one picks."""
    best_quality = max(grid, key=lambda p: p["mean_teds"])
    cheapest = min(grid, key=lambda p: (p["total_cost"], -p["mean_teds"]))

    # Rule A: best achievable quality, cost ignored.
    rule_a = best_quality

    # Rule B: cheapest configuration within 1% (relative) of the best quality.
    tolerance = best_quality["mean_teds"] * 0.99
    within = [p for p in grid if p["mean_teds"] >= tolerance]
    rule_b = min(within, key=lambda p: (p["total_cost"], -p["mean_teds"]))

    # Rule C: best quality gained per unit of spend, among configurations that spend.
    spending = [p for p in grid if p["total_cost"] > 0]
    baseline = cheapest["mean_teds"]
    rule_c = (
        max(spending, key=lambda p: (p["mean_teds"] - baseline) / p["total_cost"])
        if spending
        else cheapest
    )

    # Rule D: knee point — furthest from the chord joining the frontier's extremes.
    frontier = pareto_frontier(grid)
    rule_d = frontier[0]
    if len(frontier) > 2:
        x0, y0 = frontier[0]["total_cost"], frontier[0]["mean_teds"]
        x1, y1 = frontier[-1]["total_cost"], frontier[-1]["mean_teds"]
        span = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1.0

        def distance(point):
            x, y = point["total_cost"], point["mean_teds"]
            return abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / span

        rule_d = max(frontier, key=distance)

    def describe(point):
        return {
            "accept": point["accept"],
            "rule": point["rule"],
            "local": point["local"],
            "mean_teds": point["mean_teds"],
            "total_cost": point["total_cost"],
            "human_review": point.get("human_review"),
            "frontier_calls": point.get("frontier_calls"),
        }

    return {
        "n_configurations": len(grid),
        "pareto_frontier_size": len(frontier),
        "rule_A_max_quality": describe(rule_a),
        "rule_B_cheapest_within_1pct_of_best": describe(rule_b),
        "rule_C_best_quality_per_cost": describe(rule_c),
        "rule_D_knee_point": describe(rule_d),
        "recommended": describe(rule_d),
        "recommendation_rationale": (
            "Rule D, the knee of the Pareto frontier. For a framework whose claim is "
            "cost-awareness, the knee is the defensible operating point: it is the "
            "configuration past which additional spend buys progressively less quality. "
            "Rule B is the alternative if quality is paramount and cost is not a "
            "constraint; both are reported so the choice is explicit rather than implied."
        ),
        "alternative_if_quality_paramount": describe(rule_b),
    }


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------


def disable_tier(records, tier):
    """Simulate a tier being absent by making its output never acceptable."""
    clone = copy.deepcopy(records)
    for record in clone:
        entry = record["tiers"].get(tier)
        if entry:
            entry["validation_passed"] = False
    return clone


def trust_all_output(records):
    """Simulate validation being switched off: any produced table is kept."""
    clone = copy.deepcopy(records)
    for record in clone:
        for entry in record["tiers"].values():
            if entry.get("teds_after") is not None:
                entry["validation_passed"] = True
    return clone


def run_ablation(records, policy):
    full = simulate_policy(records, policy)

    def summarise(result):
        return {
            "mean_teds": result["mean_teds_after"],
            "mean_teds_damaged": result["mean_teds_damaged_after"],
            "total_cost": result["total_cost"],
            "human_review": result["human_review_count"],
            "frontier_calls": result["frontier_count"],
        }

    variants = {
        "full framework": full,
        "without rule tier": simulate_policy(disable_tier(records, RULE_REPAIR), policy),
        "without local LLM tier": simulate_policy(
            disable_tier(records, LOCAL_LLM), policy
        ),
        "without frontier tier": simulate_policy(
            disable_tier(records, FRONTIER_LLM), policy
        ),
        "without validation": simulate_policy(trust_all_output(records), policy),
        "without escalation": simulate_policy(
            records, dataclasses.replace(policy, escalate_on_validation_failure=False)
        ),
        "without free rules on accept": simulate_policy(
            records, dataclasses.replace(policy, rules_on_accept=False)
        ),
    }

    base = summarise(full)
    rows = []
    for name, result in variants.items():
        stats = summarise(result)
        rows.append(
            {
                "variant": name,
                **stats,
                "delta_teds": round(stats["mean_teds"] - base["mean_teds"], 4),
                "delta_cost": round(stats["total_cost"] - base["total_cost"], 3),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    args = parser.parse_args()

    base = Path(args.eval_dir)
    records = json.loads((base / "records.json").read_text())
    grid = json.loads((base / "threshold_sweep_grid.json").read_text())
    policy = RoutingPolicy()

    selection = select_thresholds(grid)
    ablation = run_ablation(records, policy)

    print("=== THRESHOLD SELECTION ===")
    print(f"{selection['n_configurations']} configurations, "
          f"{selection['pareto_frontier_size']} on the Pareto frontier\n")
    header = f"{'rule':<38}{'accept':>8}{'rule':>7}{'local':>7}{'TEDS':>9}{'cost':>8}"
    print(header)
    print("-" * len(header))
    for key in ("rule_A_max_quality", "rule_B_cheapest_within_1pct_of_best",
                "rule_C_best_quality_per_cost", "rule_D_knee_point"):
        p = selection[key]
        print(f"{key.replace('_',' '):<38}{p['accept']:>8}{p['rule']:>7}{p['local']:>7}"
              f"{p['mean_teds']:>9}{p['total_cost']:>8}")
    rec = selection["recommended"]
    print(f"\nRECOMMENDED: accept={rec['accept']} rule={rec['rule']} local={rec['local']}"
          f"  -> TEDS {rec['mean_teds']}, cost {rec['total_cost']}, "
          f"human review {rec['human_review']}")

    print("\n=== COMPONENT ABLATION ===")
    header = f"{'variant':<32}{'TEDS':>9}{'d TEDS':>9}{'cost':>8}{'d cost':>9}{'human':>7}"
    print(header)
    print("-" * len(header))
    for row in ablation:
        print(f"{row['variant']:<32}{row['mean_teds']:>9}{row['delta_teds']:>+9}"
              f"{row['total_cost']:>8}{row['delta_cost']:>+9}{row['human_review']:>7}")

    out = {"threshold_selection": selection, "ablation": ablation}
    (base / "selection_and_ablation.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {base / 'selection_and_ablation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
