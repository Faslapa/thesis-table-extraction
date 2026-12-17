"""Evaluate every approach on the scanned benchmark.

Mirrors evaluate.py, but the damaged tables come from a real OCR pipeline rather than
from injected faults. Tier outcomes are cached on disk exactly as in evaluate.py, so
re-analysis is free after the first run.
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

from tqcascade.evaluate import CachedCorrector, _score_tier_outcome, simulate_policy
from tqcascade.correctors import (
    NullCorrector,
    OfflineCorrector,
    OllamaCorrector,
    OpenAICorrector,
    RuleCorrector,
    ollama_available,
)
from tqcascade.metrics import (
    candidate_score_extended,
    score_table,
    spearman,
    teds,
    teds_format_insensitive,
)
from tqcascade.routing import (
    FRONTIER_LLM,
    LOCAL_LLM,
    RULE_REPAIR,
    RoutingPolicy,
)
from tqcascade.scanned import build_scanned_benchmark, rebuild_scanned_benchmark

#: Thresholds chosen on the synthetic development set (knee of its Pareto frontier).
#: They are frozen here: nothing on the scanned corpus is used to tune them.
DEV_SELECTED_THRESHOLDS = {"accept": 0.80, "rule": 0.70, "local": 0.65}


class _Item:
    """Adapter so _score_tier_outcome can treat a scanned item like a benchmark item."""

    def __init__(self, damaged, ground_truth):
        self.damaged = damaged
        self.ground_truth = ground_truth


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--local-model", default="qwen2.5:7b")
    parser.add_argument("--frontier-model", default="gpt-5")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only saved model answers from the cache; never call Ollama or OpenAI.",
    )
    # GPT-5 is a reasoning model: reasoning tokens count against this cap, so a
    # budget sized for the visible answer alone silently truncates the JSON.
    parser.add_argument("--max-output-tokens", type=int, default=16000)
    parser.add_argument(
        "--reuse-tables-from",
        help="scanned_items.json of an earlier corpus: re-render exactly those tables.",
    )
    parser.add_argument("--dpi", type=int, default=260, help="Scan resolution of the render.")
    parser.add_argument("--fontsize", type=float, default=13, help="Print size of the render, in points.")
    parser.add_argument(
        "--skip-frontier",
        action="store_true",
        help="Run everything except the paid tier. Saved frontier answers are replayed if "
        "present; nothing is written to the frontier cache, so a later full run is clean.",
    )
    args = parser.parse_args()

    if not (args.offline or args.skip_frontier) and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Export it for this shell, or pass --skip-frontier "
            "to run everything except the paid tier."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    scans_dir = out_dir / "scans"

    bench_path = out_dir / "scanned_items.json"
    if bench_path.exists():
        print("Reusing cached scanned benchmark.")
        items = json.loads(bench_path.read_text())
    elif args.reuse_tables_from:
        source = json.loads(Path(args.reuse_tables_from).read_text())
        print(f"Re-rendering the {len(source)} tables of {args.reuse_tables_from}...")
        items = rebuild_scanned_benchmark(
            source, seed=args.seed, work_dir=scans_dir, dpi=args.dpi, fontsize=args.fontsize
        )
        bench_path.write_text(json.dumps(items, indent=2))
    else:
        print(f"Building scanned benchmark ({args.size} tables)...")
        items = build_scanned_benchmark(args.size, seed=args.seed, work_dir=scans_dir)
        bench_path.write_text(json.dumps(items, indent=2))

    usable = [i for i in items if i["candidates"]]
    print(f"{len(usable)}/{len(items)} scans produced at least one candidate.")

    # Selection: the Candidate Score picks between the two OCR readers.
    records = []
    for item in usable:
        best = max(item["candidates"], key=lambda c: c["candidate_score"])
        scores = score_table(best["table"])
        records.append(
            {
                "item_id": item["item_id"],
                "severity": item["severity"],
                "style": item.get("style", ""),
                "ruled": item["ruled"],
                "faults": ["ocr_pipeline"],
                "selected_method": best["method"],
                "damaged": best["table"],
                "ground_truth": item["ground_truth"],
                "candidates": item["candidates"],
                "scores": scores,
                "candidate_score": best["candidate_score"],
                "candidate_score_extended": candidate_score_extended(scores, "ocr_tesseract"),
                "teds_before": teds(best["table"], item["ground_truth"]),
                "teds_fi_before": teds_format_insensitive(best["table"], item["ground_truth"]),
                "tiers": {},
            }
        )

    correctors = {RULE_REPAIR: RuleCorrector()}
    if args.offline:
        # Replay saved answers only; never contact Ollama or OpenAI.
        correctors[LOCAL_LLM] = CachedCorrector(
            OfflineCorrector(f"ollama:{args.local_model}"), cache_dir / "local.json",
            read_only=True,
        )
        correctors[FRONTIER_LLM] = CachedCorrector(
            OfflineCorrector(f"openai:{args.frontier_model}"), cache_dir / "frontier.json",
            read_only=True,
        )
    else:
        correctors[LOCAL_LLM] = (
            CachedCorrector(OllamaCorrector(args.local_model), cache_dir / "local.json")
            if ollama_available()
            else NullCorrector("local_llm")
        )
        if args.skip_frontier:
            # The paid tier is never attempted here, and a read-only cache cannot be
            # written, so the real run starts from a clean cache.
            correctors[FRONTIER_LLM] = CachedCorrector(
                OfflineCorrector(f"openai:{args.frontier_model}"), cache_dir / "frontier.json",
                read_only=True,
            )
        else:
            correctors[FRONTIER_LLM] = CachedCorrector(
                OpenAICorrector(
                    args.frontier_model,
                    max_output_tokens=args.max_output_tokens,
                    name=f"openai:{args.frontier_model}",
                ),
                cache_dir / "frontier.json",
            )

    lock = threading.Lock()
    for tier, corrector in correctors.items():
        print(f"  tier {tier} via {getattr(corrector, 'name', '?')}", flush=True)
        # Rule repair is instant; model tiers are network-bound, so fan them out.
        workers = 1 if tier == RULE_REPAIR else args.workers

        def run(record, tier=tier, corrector=corrector):
            outcome = corrector.correct(record["damaged"])
            entry = _score_tier_outcome(
                outcome, _Item(record["damaged"], record["ground_truth"]),
                record["scores"], tier,
            )
            entry["backend"] = getattr(corrector, "name", "?")
            with lock:
                record["tiers"][tier] = entry

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, records))

    policy = RoutingPolicy()
    cascade = simulate_policy(records, policy)
    cascade_dev = simulate_policy(records, policy.with_thresholds(**DEV_SELECTED_THRESHOLDS))
    frontier_answers = sum(
        1 for r in records if (r["tiers"].get(FRONTIER_LLM) or {}).get("teds_after") is not None
    )

    def approach(tier):
        values, cost = [], 0.0
        for record in records:
            entry = record["tiers"].get(tier) or {}
            cost += policy.cost_of(tier)
            value = entry.get("teds_after")
            values.append(record["teds_before"] if value is None else value)
        return {
            "mean_teds": round(statistics.mean(values), 4),
            "total_cost": round(cost, 3),
        }

    summary = {
        "n_scans": len(items),
        "n_with_candidates": len(usable),
        "mean_candidates_per_scan": round(
            statistics.mean(len(i["candidates"]) for i in usable), 2
        ),
        "selected_method_counts": {
            m: sum(1 for r in records if r["selected_method"] == m)
            for m in {r["selected_method"] for r in records}
        },
        "signal_validity_spearman": spearman(
            [r["candidate_score"] for r in records],
            [r["teds_before"] for r in records],
        ),
        "approaches": {
            "no_repair": {
                "mean_teds": round(
                    statistics.mean(r["teds_before"] for r in records), 4
                ),
                "total_cost": 0.0,
            },
            "rules_only": approach(RULE_REPAIR),
            "local_llm_only": approach(LOCAL_LLM),
            "frontier_only": approach(FRONTIER_LLM),
            "cascade": {
                "mean_teds": cascade["mean_teds_after"],
                "total_cost": cascade["total_cost"],
            },
            "cascade_dev_selected": {
                "thresholds": DEV_SELECTED_THRESHOLDS,
                "mean_teds": cascade_dev["mean_teds_after"],
                "total_cost": cascade_dev["total_cost"],
            },
        },
        "cascade_tiers": cascade["tier_counts"],
        "cascade_dev_selected_tiers": cascade_dev["tier_counts"],
        "overflowing_cells_in_render": sum(i.get("overflowing_cells", 0) for i in items),
        "scan_dpi": items[0].get("dpi", 260),
        "scan_fontsize": items[0].get("fontsize", 13),
        "frontier_answers_available": frontier_answers,
        "complete": frontier_answers == len(records),
        "by_severity": {},
        "by_ruled": {},
    }
    if not summary["complete"]:
        print(
            f"\nWARNING: only {frontier_answers}/{len(records)} frontier answers are available. "
            "Every figure that involves the frontier tier or the cascade is provisional.",
            flush=True,
        )

    for key, group_fn in (("by_severity", lambda r: r["severity"]),
                          ("by_ruled", lambda r: "ruled" if r["ruled"] else "borderless")):
        groups: dict = {}
        for record, item in zip(records, cascade["per_item"]):
            groups.setdefault(group_fn(record), []).append((record, item))
        summary[key] = {
            name: {
                "n": len(rows),
                "teds_before": round(statistics.mean(r["teds_before"] for r, _ in rows), 4),
                "teds_cascade": round(statistics.mean(i["teds_after"] for _, i in rows), 4),
                "teds_frontier": round(
                    statistics.mean(
                        (r["tiers"].get(FRONTIER_LLM) or {}).get("teds_after")
                        or r["teds_before"]
                        for r, _ in rows
                    ),
                    4,
                ),
            }
            for name, rows in sorted(groups.items())
        }

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "records.json").write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k not in ("candidates",)} for r in records],
            indent=2,
        )
    )

    print("\n=== SCANNED BENCHMARK RESULTS ===")
    print(f"scans: {summary['n_scans']}, usable: {summary['n_with_candidates']}")
    print(f"selected reader: {summary['selected_method_counts']}")
    print(f"signal validity (Spearman): {summary['signal_validity_spearman']}")
    print(f"\n{'approach':<18}{'mean TEDS':>12}{'cost':>10}")
    for name, value in summary["approaches"].items():
        print(f"{name:<18}{value['mean_teds']:>12}{value['total_cost']:>10}")
    print(f"\ncascade tiers: {summary['cascade_tiers']}")
    print(f"by scan quality: {json.dumps(summary['by_severity'])}")
    print(f"by style: {json.dumps(summary['by_ruled'])}")
    print(f"\nWrote {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
