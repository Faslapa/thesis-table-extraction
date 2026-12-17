"""Experimental evaluation of the TQ-Cascade claims.

Design note on cost: model calls dominate wall-clock, and the threshold sweep needs
outcomes under many policies. Because every tier in the cascade always sees the
*original* extraction (a failed tier never hands its bad output downstream), each
model only ever needs to be called once per table. So we precompute one outcome per
(table, tier) and then simulate any routing policy over those cached outcomes.

Experiments
    E1  Is Candidate Score a valid routing signal? (correlation with true TEDS)
    E2  Does the accept gate prevent overcorrection? (LLM run on accepted tables)
    E3  Rule tier vs LLM on rule-tractable faults (the page-65 claim, generalized)
    E4  Does escalation-on-validation-failure absorb human-review cases?
    E5  Threshold sweep and the cost-quality Pareto frontier
    E6  Cost against the send-everything-to-the-frontier baseline
    E7  Is extractor disagreement an informative damage signal?
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade import benchmark as bm
from tqcascade.correctors import (
    CorrectionOutcome,
    NullCorrector,
    OllamaCorrector,
    RuleCorrector,
    ollama_available,
)
from tqcascade.metrics import (
    candidate_score_extended,
    candidate_score_for,
    evaluate_against_truth,
    numeric_preservation,
    score_table,
    spearman,
    teds,
    teds_format_insensitive,
)
from tqcascade.routing import (
    ACCEPT,
    ACCEPT_KEY_VALUE,
    CASCADE_LADDER,
    FRONTIER_LLM,
    HUMAN_REVIEW,
    LOCAL_LLM,
    REJECT,
    RULE_REPAIR,
    RoutingPolicy,
    decide_tier,
)
from tqcascade.validation import DEFAULT_VALIDATION, validate_correction


# ---------------------------------------------------------------------------
# Caching wrapper
# ---------------------------------------------------------------------------


class CachedCorrector:
    """Wraps a corrector with a durable on-disk cache keyed by model + input table."""

    def __init__(self, inner, cache_path: Path, read_only: bool = False):
        self.inner = inner
        self.name = inner.name
        self.cache_path = cache_path
        self.read_only = read_only
        self.cache: dict = {}
        self.hits = 0
        self.misses = 0
        if cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except json.JSONDecodeError:
                self.cache = {}

    def _key(self, table) -> str:
        payload = json.dumps({"model": self.name, "table": table}, sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _flush(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache))

    def correct(self, table, context=None) -> CorrectionOutcome:
        key = self._key(table)
        if key in self.cache:
            self.hits += 1
            entry = self.cache[key]
            return CorrectionOutcome(
                table=entry.get("table"),
                notes=entry.get("notes", []),
                error=entry.get("error", ""),
                latency_seconds=entry.get("latency_seconds", 0.0),
                backend=self.name,
            )

        self.misses += 1
        outcome = self.inner.correct(table, context)
        # A call that produced no table (missing key, network error, truncated answer) is
        # not an answer. Storing it would make every later run replay the failure.
        if self.read_only or outcome.table is None:
            return outcome
        self.cache[key] = {
            "table": outcome.table,
            "notes": outcome.notes,
            "error": outcome.error,
            "latency_seconds": outcome.latency_seconds,
        }
        self._flush()
        return outcome


# ---------------------------------------------------------------------------
# Precomputation
# ---------------------------------------------------------------------------


def _score_tier_outcome(outcome, item, scores, tier) -> dict:
    entry = {
        "succeeded": outcome.succeeded,
        "error": outcome.error,
        "notes": outcome.notes,
        "latency_seconds": outcome.latency_seconds,
    }
    if not outcome.succeeded:
        entry.update(
            {
                "table": None,
                "validation_passed": False,
                "validation_failures": [outcome.error or "no output"],
                "teds_after": None,
                "teds_fi_after": None,
            }
        )
        return entry

    validation = validate_correction(outcome.table, item.damaged, DEFAULT_VALIDATION)
    tqi_after = score_table(outcome.table)["table_quality_index"]
    regressed = tqi_after < scores["table_quality_index"] - 0.02
    noop = tier == RULE_REPAIR and not outcome.notes
    entry.update(
        {
            "table": outcome.table,
            "validation_passed": validation.passed and not regressed and not noop,
            "validation_failures": validation.failures
            + (["TQI regressed"] if regressed else [])
            + (["no rule applied"] if noop else []),
            "noop": noop,
            "teds_after": teds(outcome.table, item.ground_truth),
            "teds_fi_after": teds_format_insensitive(outcome.table, item.ground_truth),
            # Damage measured against the *input*, which isolates what this tier did
            # from damage the extraction already carried. The ground-truth figure
            # below conflates the two and overstates the model's culpability.
            "numeric_preservation_vs_input": numeric_preservation(
                outcome.table, item.damaged
            ),
            **evaluate_against_truth(outcome.table, item.ground_truth),
        }
    )
    return entry


def precompute_tier_outcomes(items, correctors: dict, verbose: bool = True) -> list[dict]:
    """One record per benchmark item holding the outcome of every tier.

    Iteration is tier-major, not item-major. Ollama keeps one model resident at a
    time, so alternating between the 7B and 14B backends per item would evict and
    reload ~14 GB of weights on every single iteration.
    """
    records = []
    for item in items:
        scores = score_table(item.damaged)
        records.append(
            {
                "item_id": item.item_id,
                "severity": item.severity,
                "style": item.style,
                "faults": item.faults,
                "damaged": item.damaged,
                "ground_truth": item.ground_truth,
                "scores": scores,
                "candidate_score": candidate_score_for(scores, "camelot_stream"),
                "candidate_score_extended": candidate_score_extended(scores, "camelot_stream"),
                "teds_before": teds(item.damaged, item.ground_truth),
                "teds_fi_before": teds_format_insensitive(item.damaged, item.ground_truth),
                "tiers": {},
            }
        )

    for tier, corrector in correctors.items():
        backend = getattr(corrector, "name", "?")
        started = time.time()
        if verbose:
            print(f"  tier {tier} via {backend}", flush=True)
        for index, (item, record) in enumerate(zip(items, records), start=1):
            outcome = corrector.correct(item.damaged)
            entry = _score_tier_outcome(outcome, item, record["scores"], tier)
            entry["backend"] = backend
            record["tiers"][tier] = entry
            if verbose and (index % 5 == 0 or index == len(items)):
                elapsed = time.time() - started
                remaining = elapsed / index * (len(items) - index)
                print(
                    f"    [{index}/{len(items)}] {elapsed:.0f}s elapsed, ~{remaining:.0f}s left",
                    flush=True,
                )
    return records


# ---------------------------------------------------------------------------
# Policy simulation over precomputed outcomes
# ---------------------------------------------------------------------------


def simulate_policy(records, policy: RoutingPolicy, use_extended_score: bool = False) -> dict:
    """Replay the cascade under a given policy without calling any model."""
    per_item = []
    for record in records:
        score_key = "candidate_score_extended" if use_extended_score else "candidate_score"
        row = {
            **record["scores"],
            "candidate_score": record[score_key],
            "method": "camelot_stream",
        }
        tier, _ = decide_tier(row, policy)

        result = {
            "item_id": record["item_id"],
            "severity": record["severity"],
            "faults": record["faults"],
            "initial_tier": tier,
            "teds_before": record["teds_before"],
            "teds_fi_before": record["teds_fi_before"],
        }

        if tier in (ACCEPT, ACCEPT_KEY_VALUE, REJECT):
            teds_after = record["teds_before"]
            teds_fi_after = record["teds_fi_before"]
            attempts = []
            # Free deterministic repair is still offered to accepted tables.
            if tier == ACCEPT and policy.rules_on_accept:
                entry = record["tiers"].get(RULE_REPAIR)
                if entry and entry["validation_passed"] and entry.get("notes"):
                    teds_after = entry["teds_after"]
                    teds_fi_after = entry["teds_fi_after"]
                    attempts = [RULE_REPAIR]
            result.update(
                {
                    "final_tier": tier,
                    "teds_after": teds_after,
                    "teds_fi_after": teds_fi_after,
                    "cost": policy.cost_of(tier),
                    "latency": 0.0,
                    "attempts": attempts,
                }
            )
            per_item.append(result)
            continue

        start = CASCADE_LADDER.index(tier) if tier in CASCADE_LADDER else 0
        cost = 0.0
        latency = 0.0
        attempts = []
        final_tier = HUMAN_REVIEW
        final_teds = record["teds_before"]
        final_teds_fi = record["teds_fi_before"]

        for ladder_tier in CASCADE_LADDER[start:]:
            if ladder_tier == HUMAN_REVIEW:
                final_tier = HUMAN_REVIEW
                cost += policy.cost_of(HUMAN_REVIEW)
                break
            entry = record["tiers"].get(ladder_tier)
            if entry is None:
                continue
            cost += policy.cost_of(ladder_tier)
            latency += entry.get("latency_seconds", 0.0)
            attempts.append(ladder_tier)
            if entry["validation_passed"]:
                final_tier = ladder_tier
                final_teds = entry["teds_after"]
                final_teds_fi = entry["teds_fi_after"]
                break
            if not policy.escalate_on_validation_failure:
                final_tier = HUMAN_REVIEW
                cost += policy.cost_of(HUMAN_REVIEW)
                break
        else:
            final_tier = HUMAN_REVIEW
            cost += policy.cost_of(HUMAN_REVIEW)

        result.update(
            {
                "final_tier": final_tier,
                "teds_after": final_teds,
                "teds_fi_after": final_teds_fi,
                "cost": round(cost, 4),
                "latency": round(latency, 2),
                "attempts": attempts,
            }
        )
        per_item.append(result)

    total_cost = sum(r["cost"] for r in per_item)
    mean_teds = statistics.mean(r["teds_after"] for r in per_item)
    mean_teds_before = statistics.mean(r["teds_before"] for r in per_item)
    tier_counts: dict[str, int] = {}
    for r in per_item:
        tier_counts[r["final_tier"]] = tier_counts.get(r["final_tier"], 0) + 1

    # A quarter of the benchmark is undamaged and sits at TEDS 1.0 no matter what the
    # policy does, which flattens the corpus mean. The damaged-only figure is the one
    # that actually separates policies.
    damaged = [r for r in per_item if r["teds_before"] < 0.999]

    return {
        "total_cost": round(total_cost, 4),
        "cost_per_table": round(total_cost / len(per_item), 5) if per_item else 0,
        "mean_teds_before": round(mean_teds_before, 4),
        "mean_teds_after": round(mean_teds, 4),
        "mean_teds_gain": round(mean_teds - mean_teds_before, 4),
        "mean_teds_fi_after": round(
            statistics.mean(r["teds_fi_after"] for r in per_item), 4
        ),
        "damaged_n": len(damaged),
        "mean_teds_damaged_before": (
            round(statistics.mean(r["teds_before"] for r in damaged), 4) if damaged else None
        ),
        "mean_teds_damaged_after": (
            round(statistics.mean(r["teds_after"] for r in damaged), 4) if damaged else None
        ),
        "tier_counts": tier_counts,
        "human_review_count": tier_counts.get(HUMAN_REVIEW, 0),
        "frontier_count": tier_counts.get(FRONTIER_LLM, 0),
        "n": len(per_item),
        "per_item": per_item,
    }


# ---------------------------------------------------------------------------
# E1  Signal validity
# ---------------------------------------------------------------------------


def experiment_1_signal_validity(records) -> dict:
    scores = [r["candidate_score"] for r in records]
    scores_ext = [r["candidate_score_extended"] for r in records]
    truth = [r["teds_before"] for r in records]

    by_severity: dict[str, list[float]] = {}
    for r in records:
        by_severity.setdefault(r["severity"], []).append(r["candidate_score"])

    tqis = [r["scores"]["table_quality_index"] for r in records]
    components = {
        "row_width_consistency": spearman(
            [r["scores"]["row_width_consistency"] for r in records], truth
        ),
        "completeness": spearman(
            [1 - r["scores"]["empty_cell_ratio"] for r in records], truth
        ),
        "numeric_body_ratio": spearman(
            [r["scores"]["numeric_body_ratio"] for r in records], truth
        ),
    }

    return {
        "n": len(records),
        "spearman_candidate_score_vs_teds": spearman(scores, truth),
        "spearman_tqi_vs_teds": spearman(tqis, truth),
        "spearman_extended_score_vs_teds": spearman(scores_ext, truth),
        "component_correlations": components,
        "mean_score_by_severity": {
            k: round(statistics.mean(v), 4) for k, v in sorted(by_severity.items())
        },
    }


# ---------------------------------------------------------------------------
# E2  Overcorrection gate
# ---------------------------------------------------------------------------


def experiment_2_overcorrection(records, policy: RoutingPolicy) -> dict:
    """What would happen if we ignored the gate and sent accepted tables to an LLM?"""
    accepted = []
    for record in records:
        row = {**record["scores"], "candidate_score": record["candidate_score"],
               "method": "camelot_stream"}
        tier, _ = decide_tier(row, policy)
        if tier in (ACCEPT, ACCEPT_KEY_VALUE):
            accepted.append(record)

    def analyse(group, tier):
        deltas, harmed, helped, unchanged = [], 0, 0, 0
        numeric_damage = 0
        caught = 0
        for record in group:
            entry = record["tiers"].get(tier)
            if not entry or entry.get("teds_after") is None:
                continue
            delta = entry["teds_after"] - record["teds_before"]
            deltas.append(delta)
            if delta < -1e-9:
                harmed += 1
            elif delta > 1e-9:
                helped += 1
            else:
                unchanged += 1
            if entry.get("numeric_preservation", 1.0) < 1.0:
                numeric_damage += 1
            if not entry["validation_passed"]:
                caught += 1
        if not deltas:
            return None
        return {
            "evaluated": len(deltas),
            "mean_teds_delta_if_llm_applied": round(statistics.mean(deltas), 4),
            "median_teds_delta": round(statistics.median(deltas), 4),
            "harmed": harmed,
            "helped": helped,
            "unchanged": unchanged,
            "harm_rate": round(harmed / len(deltas), 4),
            "tables_with_numeric_damage": numeric_damage,
            "would_be_caught_by_validation": caught,
        }

    # Splitting accepted tables by whether they were *actually* undamaged separates
    # two different questions: does the LLM wreck good tables (the Boros overcorrection
    # claim), and does the gate wrongly hold back tables that needed help?
    truly_clean = [r for r in accepted if r["teds_before"] >= 0.999]
    false_accepts = [r for r in accepted if r["teds_before"] < 0.999]

    overall = analyse(accepted, LOCAL_LLM) or {}
    return {
        "accepted_tables": len(accepted),
        "accepted_truly_undamaged": len(truly_clean),
        "accepted_but_damaged": len(false_accepts),
        **overall,
        "on_truly_undamaged_tables": analyse(truly_clean, LOCAL_LLM),
        "on_false_accepts": analyse(false_accepts, LOCAL_LLM),
        "frontier_on_truly_undamaged": analyse(truly_clean, FRONTIER_LLM),
    }


# ---------------------------------------------------------------------------
# E3  Rule tier vs LLM on rule-tractable faults
# ---------------------------------------------------------------------------


def experiment_3_rule_vs_llm(correctors: dict, fault: str = "split_header", size: int = 30) -> dict:
    items = bm.build_single_fault_benchmark(fault, size=size, seed=1234)
    rows = [
        {"item_id": item.item_id, "teds_before": teds(item.damaged, item.ground_truth)}
        for item in items
    ]

    # Tier-major, for the same reason as precompute_tier_outcomes: alternating
    # backends would reload the model weights on every item.
    for tier, corrector in correctors.items():
        for item, row in zip(items, rows):
            outcome = corrector.correct(item.damaged)
            if outcome.succeeded:
                validation = validate_correction(outcome.table, item.damaged)
                row[tier] = {
                    "teds_after": teds(outcome.table, item.ground_truth),
                    "teds_fi_after": teds_format_insensitive(outcome.table, item.ground_truth),
                    "numeric_preservation": evaluate_against_truth(
                        outcome.table, item.ground_truth
                    )["numeric_preservation"],
                    "validation_passed": validation.passed,
                    "latency": outcome.latency_seconds,
                }
            else:
                row[tier] = {
                    "teds_after": row["teds_before"],
                    "teds_fi_after": row["teds_before"],
                    "numeric_preservation": None,
                    "validation_passed": False,
                    "latency": outcome.latency_seconds,
                }

    summary = {"fault": fault, "n": len(rows),
               "mean_teds_before": round(statistics.mean(r["teds_before"] for r in rows), 4)}
    for tier in correctors:
        after = [r[tier]["teds_after"] for r in rows]
        gains = [r[tier]["teds_after"] - r["teds_before"] for r in rows]
        numeric = [
            r[tier]["numeric_preservation"] for r in rows
            if r[tier]["numeric_preservation"] is not None
        ]
        summary[tier] = {
            "mean_teds_after": round(statistics.mean(after), 4),
            "mean_teds_gain": round(statistics.mean(gains), 4),
            "solved_exactly": sum(1 for a in after if a >= 0.999),
            "made_worse": sum(1 for g in gains if g < -1e-9),
            "mean_numeric_preservation": round(statistics.mean(numeric), 4) if numeric else None,
            "validation_pass_rate": round(
                sum(1 for r in rows if r[tier]["validation_passed"]) / len(rows), 4
            ),
            "mean_latency_seconds": round(
                statistics.mean(r[tier]["latency"] for r in rows), 3
            ),
        }
    return summary


# ---------------------------------------------------------------------------
# E4  Escalation absorption
# ---------------------------------------------------------------------------


def experiment_4_escalation(records, policy: RoutingPolicy) -> dict:
    with_escalation = simulate_policy(records, policy)
    without = simulate_policy(
        records, dataclasses.replace(policy, escalate_on_validation_failure=False)
    )

    absorbed = without["human_review_count"] - with_escalation["human_review_count"]
    return {
        "with_escalation": {
            k: v for k, v in with_escalation.items() if k != "per_item"
        },
        "without_escalation": {k: v for k, v in without.items() if k != "per_item"},
        "human_review_absorbed": absorbed,
        "human_review_absorbed_pct": (
            round(absorbed / without["human_review_count"] * 100, 2)
            if without["human_review_count"]
            else None
        ),
        "extra_monetary_cost": round(
            with_escalation["total_cost"] - without["total_cost"], 4
        ),
        "teds_gain_from_escalation": round(
            with_escalation["mean_teds_after"] - without["mean_teds_after"], 4
        ),
    }


# ---------------------------------------------------------------------------
# E5  Threshold sweep / Pareto frontier
# ---------------------------------------------------------------------------


def experiment_5_threshold_sweep(records, base: RoutingPolicy) -> dict:
    grid = []
    accept_values = [round(0.60 + 0.05 * i, 2) for i in range(8)]      # 0.60 .. 0.95
    rule_values = [round(0.45 + 0.05 * i, 2) for i in range(7)]        # 0.45 .. 0.75
    local_values = [round(0.25 + 0.05 * i, 2) for i in range(10)]      # 0.25 .. 0.70

    for accept in accept_values:
        for rule in rule_values:
            if rule > accept:
                continue
            for local in local_values:
                if local > rule:
                    continue
                policy = base.with_thresholds(accept=accept, rule=rule, local=local)
                result = simulate_policy(records, policy)
                grid.append(
                    {
                        "accept": accept,
                        "rule": rule,
                        "local": local,
                        "cost_per_table": result["cost_per_table"],
                        "total_cost": result["total_cost"],
                        "mean_teds": result["mean_teds_after"],
                        "mean_teds_damaged": result["mean_teds_damaged_after"],
                        "human_review": result["human_review_count"],
                        "frontier_calls": result["frontier_count"],
                    }
                )

    # Pareto frontier: no other configuration is both cheaper and better.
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
    frontier.sort(key=lambda p: p["total_cost"])

    default = simulate_policy(records, base)
    default_point = {
        "accept": base.accept_threshold,
        "rule": base.rule_threshold,
        "local": base.local_threshold,
        "cost_per_table": default["cost_per_table"],
        "total_cost": default["total_cost"],
        "mean_teds": default["mean_teds_after"],
        "mean_teds_damaged": default["mean_teds_damaged_after"],
        "human_review": default["human_review_count"],
        "frontier_calls": default["frontier_count"],
    }

    on_frontier = any(
        abs(p["total_cost"] - default_point["total_cost"]) < 1e-9
        and abs(p["mean_teds"] - default_point["mean_teds"]) < 1e-9
        for p in frontier
    )
    dominators = [
        p
        for p in grid
        if p["total_cost"] <= default_point["total_cost"]
        and p["mean_teds"] >= default_point["mean_teds"]
        and (
            p["total_cost"] < default_point["total_cost"]
            or p["mean_teds"] > default_point["mean_teds"]
        )
    ]
    dominators.sort(key=lambda p: (p["total_cost"], -p["mean_teds"]))

    return {
        "configurations_evaluated": len(grid),
        "default": default_point,
        "default_on_pareto_frontier": on_frontier,
        "dominating_configurations": dominators[:10],
        "dominating_count": len(dominators),
        "pareto_frontier": frontier,
        "grid": grid,
    }


# ---------------------------------------------------------------------------
# E6  Cost against baselines
# ---------------------------------------------------------------------------


def experiment_6_baselines(records, policy: RoutingPolicy) -> dict:
    cascade = simulate_policy(records, policy)

    def all_one_tier(tier: str, validated: bool) -> dict:
        """Apply one tier to every table.

        `validated=False` is the naive baseline people actually build: run the model,
        keep whatever it says. `validated=True` adds this framework's checks, so a
        rejected correction falls back to the extraction and costs an analyst's time.
        A rule tier that simply found nothing to do is not a failure in either case —
        it leaves a usable table behind.
        """
        cost = 0.0
        teds_values = []
        failures = 0
        numeric = []
        for record in records:
            entry = record["tiers"].get(tier)
            cost += policy.cost_of(tier)

            if not entry or entry.get("teds_after") is None:
                failures += 1
                teds_values.append(record["teds_before"])
                numeric.append(1.0)
                if validated:
                    cost += policy.cost_of(HUMAN_REVIEW)
                continue

            if not validated:
                teds_values.append(entry["teds_after"])
                numeric.append(entry.get("numeric_preservation_vs_input", 1.0))
                continue

            if entry["validation_passed"] or entry.get("noop"):
                teds_values.append(entry["teds_after"])
                numeric.append(entry.get("numeric_preservation_vs_input", 1.0))
            else:
                failures += 1
                teds_values.append(record["teds_before"])
                numeric.append(1.0)
                cost += policy.cost_of(HUMAN_REVIEW)

        return {
            "total_cost": round(cost, 4),
            "cost_per_table": round(cost / len(records), 5),
            "mean_teds": round(statistics.mean(teds_values), 4),
            "mean_numeric_preservation_vs_input": round(statistics.mean(numeric), 4),
            "validation_failures": failures,
        }

    no_processing = {
        "total_cost": 0.0,
        "cost_per_table": 0.0,
        "mean_teds": round(statistics.mean(r["teds_before"] for r in records), 4),
        "validation_failures": 0,
    }

    baselines = {
        "no_post_processing": no_processing,
        "all_rule_naive": all_one_tier(RULE_REPAIR, validated=False),
        "all_local_llm_naive": all_one_tier(LOCAL_LLM, validated=False),
        "all_frontier_llm_naive": all_one_tier(FRONTIER_LLM, validated=False),
        "all_rule_validated": all_one_tier(RULE_REPAIR, validated=True),
        "all_local_llm_validated": all_one_tier(LOCAL_LLM, validated=True),
        "all_frontier_llm_validated": all_one_tier(FRONTIER_LLM, validated=True),
        "tq_cascade": {
            "total_cost": cascade["total_cost"],
            "cost_per_table": cascade["cost_per_table"],
            "mean_teds": cascade["mean_teds_after"],
            "validation_failures": cascade["human_review_count"],
        },
    }

    cascade_cost = baselines["tq_cascade"]["total_cost"]
    comparisons = {}
    for name in ("all_frontier_llm_naive", "all_frontier_llm_validated", "all_local_llm_naive"):
        other = baselines[name]["total_cost"]
        comparisons[name] = {
            "cost_saving": round(other - cascade_cost, 4),
            "cost_saving_pct": round((other - cascade_cost) / other * 100, 2) if other else None,
            "teds_difference": round(
                baselines["tq_cascade"]["mean_teds"] - baselines[name]["mean_teds"], 4
            ),
        }

    return {"baselines": baselines, "cascade_vs": comparisons}


# ---------------------------------------------------------------------------
# E7  Disagreement signal
# ---------------------------------------------------------------------------


def experiment_7_disagreement(size: int = 150, seed: int = 4242) -> dict:
    """Two simulated extractors see the same page and may break it differently.

    `lattice_like` faults are those a ruling-line extractor makes (dropped cells,
    spurious blank column); `stream_like` faults are whitespace-driven (collapsed
    rows, merged columns). The question is whether a shape disagreement between the
    two predicts that the *selected* candidate is worse than usual.
    """
    rng = random.Random(seed)
    lattice_faults = [bm.fault_dropped_cells, bm.fault_blank_column, bm.fault_ocr_noise]
    stream_faults = [bm.fault_collapsed_rows, bm.fault_merged_columns, bm.fault_column_shift]

    rows = []
    styles = list(bm.TABLE_STYLES)
    for index in range(size):
        style = styles[index % len(styles)]
        truth = bm.TABLE_STYLES[style](rng)

        a, faults_a = bm.apply_faults(truth, rng, rng.choice([0, 1]), pool=lattice_faults)
        b, faults_b = bm.apply_faults(truth, rng, rng.choice([0, 1, 2]), pool=stream_faults)

        candidates = []
        for table, method in ((a, "camelot_lattice"), (b, "camelot_stream")):
            scores = score_table(table)
            candidates.append(
                {
                    **scores,
                    "method": method,
                    "candidate_score": candidate_score_for(scores, method),
                    "table": table,
                }
            )
        for candidate in candidates:
            tier, _ = decide_tier(candidate, RoutingPolicy())
            candidate["tier"] = tier

        from tqcascade.routing import detect_extractor_disagreement

        disagrees, _ = detect_extractor_disagreement(candidates, RoutingPolicy())
        selected = max(candidates, key=lambda c: c["candidate_score"])
        rows.append(
            {
                "disagrees": disagrees,
                "selected_teds": teds(selected["table"], truth),
                "selected_score": selected["candidate_score"],
                "selected_tier": selected["tier"],
                "faults": faults_a + faults_b,
            }
        )

    flagged = [r for r in rows if r["disagrees"]]
    clear = [r for r in rows if not r["disagrees"]]

    def stats(group):
        if not group:
            return None
        return {
            "n": len(group),
            "mean_selected_teds": round(statistics.mean(r["selected_teds"] for r in group), 4),
            "mean_candidate_score": round(
                statistics.mean(r["selected_score"] for r in group), 4
            ),
            "pct_perfect": round(
                sum(1 for r in group if r["selected_teds"] >= 0.999) / len(group) * 100, 2
            ),
        }

    # Would escalating flagged pages catch damage the score alone missed?
    missed_by_score = [
        r for r in rows if r["selected_tier"] == ACCEPT and r["selected_teds"] < 0.999
    ]
    missed_and_flagged = [r for r in missed_by_score if r["disagrees"]]
    accepted = [r for r in rows if r["selected_tier"] == ACCEPT]
    accepted_and_flagged = [r for r in accepted if r["disagrees"]]

    return {
        "n": len(rows),
        "disagreement_rate": round(len(flagged) / len(rows), 4),
        "flagged": stats(flagged),
        "not_flagged": stats(clear),
        "teds_gap": (
            round(
                stats(clear)["mean_selected_teds"] - stats(flagged)["mean_selected_teds"], 4
            )
            if flagged and clear
            else None
        ),
        "accepted_but_damaged": len(missed_by_score),
        "accepted_but_damaged_caught_by_disagreement": len(missed_and_flagged),
        "recall_on_accepted_damage": (
            round(len(missed_and_flagged) / len(missed_by_score), 4)
            if missed_by_score
            else None
        ),
        "accepted_flagged_total": len(accepted_and_flagged),
        "precision_on_accepted_flags": (
            round(len(missed_and_flagged) / len(accepted_and_flagged), 4)
            if accepted_and_flagged
            else None
        ),
    }


# ---------------------------------------------------------------------------
# E8  Is the validation gate doing any work?
# ---------------------------------------------------------------------------


def experiment_8_validation_ablation(records, policy: RoutingPolicy) -> dict:
    """Compare the framework against a version that trusts the model blindly.

    Same routing, same models, same spend — the only difference is whether a
    correction has to pass the faithfulness checks before it is kept.
    """
    gated = simulate_policy(records, policy)

    trusting_teds = []
    trusting_numeric = []
    damaged_numbers = 0
    worse_than_input = 0
    considered = 0

    for record in records:
        row = {
            **record["scores"],
            "candidate_score": record["candidate_score"],
            "method": "camelot_stream",
        }
        tier, _ = decide_tier(row, policy)
        if tier in (ACCEPT, ACCEPT_KEY_VALUE, REJECT):
            trusting_teds.append(record["teds_before"])
            trusting_numeric.append(1.0)
            continue

        entry = record["tiers"].get(tier)
        if not entry or entry.get("teds_after") is None:
            trusting_teds.append(record["teds_before"])
            trusting_numeric.append(1.0)
            continue

        considered += 1
        trusting_teds.append(entry["teds_after"])
        preservation = entry.get("numeric_preservation", 1.0)
        trusting_numeric.append(preservation)
        if preservation < 1.0:
            damaged_numbers += 1
        if entry["teds_after"] < record["teds_before"] - 1e-9:
            worse_than_input += 1

    gated_numeric = []
    gated_damaged = 0
    for item, record in zip(gated["per_item"], records):
        tier = item["final_tier"]
        entry = record["tiers"].get(tier)
        if entry and entry.get("numeric_preservation") is not None:
            gated_numeric.append(entry["numeric_preservation"])
            if entry["numeric_preservation"] < 1.0:
                gated_damaged += 1
        else:
            gated_numeric.append(1.0)

    return {
        "tables_where_a_model_ran": considered,
        "with_validation": {
            "mean_teds": gated["mean_teds_after"],
            "mean_teds_damaged_only": gated["mean_teds_damaged_after"],
            "mean_numeric_preservation": round(statistics.mean(gated_numeric), 4),
            "tables_with_damaged_numbers": gated_damaged,
        },
        "without_validation": {
            "mean_teds": round(statistics.mean(trusting_teds), 4),
            "mean_numeric_preservation": round(statistics.mean(trusting_numeric), 4),
            "tables_with_damaged_numbers": damaged_numbers,
            "tables_made_worse_than_input": worse_than_input,
        },
        "teds_protected_by_validation": round(
            gated["mean_teds_after"] - statistics.mean(trusting_teds), 4
        ),
        "numeric_damage_prevented": damaged_numbers - gated_damaged,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the TQ-Cascade evaluation.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--local-model", default="qwen2.5:7b")
    parser.add_argument("--frontier-model", default="qwen2.5:14b")
    parser.add_argument(
        "--frontier-backend",
        choices=["ollama", "openai"],
        default="ollama",
        help="openai uses the OpenAI API for the frontier tier (needs OPENAI_API_KEY).",
    )
    parser.add_argument("--rule-vs-llm-size", type=int, default=30)
    parser.add_argument("--ocr-experiment-size", type=int, default=20)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only saved model answers from the cache; never call Ollama or OpenAI.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    print("Building benchmark...", flush=True)
    items = bm.build_benchmark(size=args.size, seed=args.seed)
    print(f"  {len(items)} items", flush=True)

    have_ollama = ollama_available()
    print(f"Ollama reachable: {have_ollama}", flush=True)

    correctors: dict = {RULE_REPAIR: RuleCorrector()}
    frontier_name = (
        f"openai:{args.frontier_model}"
        if args.frontier_backend == "openai"
        else f"ollama:{args.frontier_model}"
    )
    if args.skip_llm:
        correctors[LOCAL_LLM] = NullCorrector("local_llm")
        correctors[FRONTIER_LLM] = NullCorrector("frontier_llm")
    elif args.offline:
        # Replay saved answers only. Without this, a machine with no model server runs
        # the local tier as "unavailable" and silently reports different numbers.
        from tqcascade.correctors import OfflineCorrector

        correctors[LOCAL_LLM] = CachedCorrector(
            OfflineCorrector(f"ollama:{args.local_model}"), cache_dir / "local.json",
            read_only=True,
        )
        correctors[FRONTIER_LLM] = CachedCorrector(
            OfflineCorrector(frontier_name), cache_dir / "frontier.json", read_only=True
        )
    else:
        if have_ollama:
            correctors[LOCAL_LLM] = CachedCorrector(
                OllamaCorrector(args.local_model), cache_dir / "local.json"
            )
        else:
            correctors[LOCAL_LLM] = NullCorrector("local_llm")
        if args.frontier_backend == "openai":
            from tqcascade.correctors import OpenAICorrector

            correctors[FRONTIER_LLM] = CachedCorrector(
                OpenAICorrector(args.frontier_model, name=frontier_name),
                cache_dir / "frontier.json",
            )
        elif have_ollama:
            correctors[FRONTIER_LLM] = CachedCorrector(
                OllamaCorrector(args.frontier_model, timeout=600), cache_dir / "frontier.json"
            )
        else:
            correctors[FRONTIER_LLM] = NullCorrector("frontier_llm")

    print("Precomputing tier outcomes (this is the slow part)...", flush=True)
    records = precompute_tier_outcomes(items, correctors)
    (out_dir / "records.json").write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k not in ("damaged", "ground_truth")} for r in records],
            indent=2,
        )
    )

    policy = RoutingPolicy()
    results = {
        "config": {
            "benchmark_size": len(items),
            "seed": args.seed,
            "local_model": args.local_model,
            "frontier_model": args.frontier_model,
            "policy": {
                "accept": policy.accept_threshold,
                "rule": policy.rule_threshold,
                "local": policy.local_threshold,
            },
            "llm_enabled": (have_ollama or args.offline) and not args.skip_llm,
        }
    }

    print("E1 signal validity...", flush=True)
    results["e1_signal_validity"] = experiment_1_signal_validity(records)

    print("E2 overcorrection gate...", flush=True)
    results["e2_overcorrection"] = experiment_2_overcorrection(records, policy)

    print("E3 rule vs LLM...", flush=True)
    e3_correctors = {
        RULE_REPAIR: correctors[RULE_REPAIR],
        LOCAL_LLM: correctors[LOCAL_LLM],
        FRONTIER_LLM: correctors[FRONTIER_LLM],
    }
    results["e3_rule_vs_llm"] = experiment_3_rule_vs_llm(
        e3_correctors, "split_header", size=args.rule_vs_llm_size
    )

    # The decisive comparison. `split_header` is structural and a regular expression
    # handles it, so a model can only match or lose. `ocr_noise` is character-level
    # damage that no deterministic rule can repair — if the LLM tiers are worth their
    # cost anywhere, it is here.
    print("E3b rule vs LLM on OCR character damage...", flush=True)
    results["e3b_rule_vs_llm_ocr"] = experiment_3_rule_vs_llm(
        e3_correctors, "ocr_noise", size=args.ocr_experiment_size
    )

    print("E4 escalation absorption...", flush=True)
    results["e4_escalation"] = experiment_4_escalation(records, policy)

    print("E5 threshold sweep...", flush=True)
    sweep = experiment_5_threshold_sweep(records, policy)
    (out_dir / "threshold_sweep_grid.json").write_text(json.dumps(sweep["grid"], indent=2))
    sweep_summary = {k: v for k, v in sweep.items() if k != "grid"}
    results["e5_threshold_sweep"] = sweep_summary

    print("E6 baselines...", flush=True)
    results["e6_baselines"] = experiment_6_baselines(records, policy)

    print("E7 disagreement...", flush=True)
    results["e7_disagreement"] = experiment_7_disagreement()

    print("E8 validation-gate ablation...", flush=True)
    results["e8_validation_ablation"] = experiment_8_validation_ablation(records, policy)

    print("E9 free-rules-on-accept ablation...", flush=True)
    with_rules = simulate_policy(records, policy)
    without_rules = simulate_policy(
        records, dataclasses.replace(policy, rules_on_accept=False)
    )
    accepted_repaired = sum(
        1
        for item in with_rules["per_item"]
        if item["final_tier"] == ACCEPT and item["attempts"]
    )
    results["e9_free_rules_on_accept"] = {
        "accepted_tables": with_rules["tier_counts"].get(ACCEPT, 0),
        "accepted_tables_repaired_for_free": accepted_repaired,
        "mean_teds_with_free_rules": with_rules["mean_teds_after"],
        "mean_teds_without": without_rules["mean_teds_after"],
        "teds_gain": round(
            with_rules["mean_teds_after"] - without_rules["mean_teds_after"], 4
        ),
        "extra_cost": round(with_rules["total_cost"] - without_rules["total_cost"], 4),
    }

    results["routing_distribution"] = {
        k: v for k, v in simulate_policy(records, policy).items() if k != "per_item"
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_dir / 'results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
