"""Final evaluation on a held-out synthetic test set.

The 80-table benchmark built with seed 20260804 was used to choose thresholds, to
re-specify the validation rule and to debug the rule tier, so it is development data.
This script builds a second benchmark from the same generator with a different seed and
scores it once, with every setting frozen beforehand:

    - the thresholds fixed before any benchmark existed (0.80 / 0.65 / 0.50), and
    - the thresholds the knee rule selected on the development set (0.80 / 0.70 / 0.65).

Nothing measured here feeds back into a threshold, a rule or the validation settings.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade import benchmark as bm
from tqcascade.correctors import (
    NullCorrector,
    OfflineCorrector,
    OllamaCorrector,
    OpenAICorrector,
    RuleCorrector,
    ollama_available,
)
from tqcascade.evaluate import (
    CachedCorrector,
    _score_tier_outcome,
    experiment_1_signal_validity,
    experiment_6_baselines,
    simulate_policy,
)
from tqcascade.metrics import (
    candidate_score_extended,
    candidate_score_for,
    score_table,
    teds,
    teds_format_insensitive,
)
from tqcascade.routing import FRONTIER_LLM, LOCAL_LLM, RULE_REPAIR, RoutingPolicy

DEV_SEED = 20260804
DEV_SIZE = 80
FROZEN_POLICIES = {
    "fixed_in_advance": {"accept": 0.80, "rule": 0.65, "local": 0.50},
    "selected_on_dev_set": {"accept": 0.80, "rule": 0.70, "local": 0.65},
}


def tables_shared_with_development_set(items) -> int:
    """How many held-out tables (ground truth or damaged form) also occur in the dev set."""
    dev = bm.build_benchmark(DEV_SIZE, DEV_SEED)
    seen = {json.dumps(i.ground_truth) for i in dev} | {json.dumps(i.damaged) for i in dev}
    return sum(
        1 for i in items
        if json.dumps(i.ground_truth) in seen or json.dumps(i.damaged) in seen
    )


def build_records(items) -> list[dict]:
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
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--local-model", default="qwen2.5:7b")
    parser.add_argument("--frontier-model", default="gpt-5")
    parser.add_argument("--max-output-tokens", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--offline", action="store_true",
                        help="Replay saved answers only; never call Ollama or OpenAI.")
    parser.add_argument("--skip-frontier", action="store_true",
                        help="Run everything except the paid tier; its cache is not written.")
    args = parser.parse_args()

    if args.seed == DEV_SEED:
        raise SystemExit("The held-out set must not share the development seed.")

    if not (args.offline or args.skip_frontier) and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Export it for this shell, or pass --skip-frontier "
            "to run everything except the paid tier."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    items = bm.build_benchmark(args.size, args.seed)
    overlap = tables_shared_with_development_set(items)
    print(f"Held-out set: {len(items)} tables, seed {args.seed}; "
          f"{overlap} tables shared with the development set.")
    if overlap:
        raise SystemExit("The held-out set overlaps the development set; choose another seed.")
    records = build_records(items)

    correctors = {RULE_REPAIR: RuleCorrector()}
    local_name, frontier_name = f"ollama:{args.local_model}", f"openai:{args.frontier_model}"
    if args.offline:
        correctors[LOCAL_LLM] = CachedCorrector(
            OfflineCorrector(local_name), cache_dir / "local.json", read_only=True)
    else:
        correctors[LOCAL_LLM] = (
            CachedCorrector(OllamaCorrector(args.local_model), cache_dir / "local.json")
            if ollama_available() else NullCorrector("local_llm")
        )
    if args.offline or args.skip_frontier:
        # The paid tier is never attempted here, and a read-only cache cannot be written,
        # so the real run starts from a clean cache.
        correctors[FRONTIER_LLM] = CachedCorrector(
            OfflineCorrector(frontier_name), cache_dir / "frontier.json", read_only=True)
    else:
        correctors[FRONTIER_LLM] = CachedCorrector(
            OpenAICorrector(args.frontier_model, max_output_tokens=args.max_output_tokens,
                            name=frontier_name),
            cache_dir / "frontier.json",
        )

    lock = threading.Lock()
    for tier, corrector in correctors.items():
        print(f"  tier {tier} via {getattr(corrector, 'name', '?')}", flush=True)
        done = [0]

        def run(pair, tier=tier, corrector=corrector, done=done):
            item, record = pair
            outcome = corrector.correct(item.damaged)
            entry = _score_tier_outcome(outcome, item, record["scores"], tier)
            entry["backend"] = getattr(corrector, "name", "?")
            with lock:
                record["tiers"][tier] = entry
                done[0] += 1
                if done[0] % 10 == 0 or done[0] == len(records):
                    print(f"    [{done[0]}/{len(records)}]", flush=True)

        workers = 1 if tier == RULE_REPAIR else args.workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, zip(items, records)))

    frontier_answers = sum(
        1 for r in records if (r["tiers"].get(FRONTIER_LLM) or {}).get("teds_after") is not None)
    base = RoutingPolicy()
    summary = {
        "config": {
            "size": args.size, "seed": args.seed, "development_seed": DEV_SEED,
            "local_model": args.local_model, "frontier_model": args.frontier_model,
            "tables_shared_with_development_set": overlap,
        },
        "frontier_answers_available": frontier_answers,
        "complete": frontier_answers == len(records),
        "signal_validity": experiment_1_signal_validity(records),
        "policies": {},
    }
    for name, thresholds in FROZEN_POLICIES.items():
        policy = base.with_thresholds(**thresholds)
        cascade = simulate_policy(records, policy)
        by_severity = {}
        for record, item in zip(records, cascade["per_item"]):
            by_severity.setdefault(record["severity"], []).append((record, item))
        summary["policies"][name] = {
            "thresholds": thresholds,
            "baselines_and_cascade": experiment_6_baselines(records, policy),
            "tier_counts": cascade["tier_counts"],
            "mean_teds_damaged_after": cascade["mean_teds_damaged_after"],
            "by_severity": {
                sev: {
                    "n": len(rows),
                    "teds_before": round(statistics.mean(r["teds_before"] for r, _ in rows), 4),
                    "teds_cascade": round(statistics.mean(i["teds_after"] for _, i in rows), 4),
                }
                for sev, rows in sorted(by_severity.items())
            },
        }

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "records.json").write_text(json.dumps(records, indent=2))

    print("\n=== HELD-OUT TEST SET ===")
    if not summary["complete"]:
        print(f"WARNING: only {frontier_answers}/{len(records)} frontier answers are available. "
              "Every figure that involves the frontier tier or the cascade is provisional.")
    for name, block in summary["policies"].items():
        t = block["thresholds"]
        print(f"\n{name} ({t['accept']} / {t['rule']} / {t['local']}): tiers {block['tier_counts']}")
        for key, row in block["baselines_and_cascade"]["baselines"].items():
            print(f"  {key:<30}{row['mean_teds']:>9}{row['total_cost']:>9}")
    print(f"\nSpearman (score vs TEDS before): "
          f"{summary['signal_validity']['spearman_candidate_score_vs_teds']}")
    print(f"Wrote {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
