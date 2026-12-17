"""A narrated walkthrough of one table through the cascade.

Prints, for a handful of representative damaged tables, exactly what the router saw,
which tier it chose and why, what each attempted tier did, and whether validation
accepted the result. Intended for demonstrating the mechanism rather than measuring it.

    .venv/bin/python work/tqcascade/demo.py            # rule tier only, instant
    .venv/bin/python work/tqcascade/demo.py --llm      # with the local model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade import benchmark as bm
from tqcascade.cascade import Cascade, CascadeConfig, score_candidate_row
from tqcascade.correctors import (
    NullCorrector,
    OllamaCorrector,
    RuleCorrector,
    ollama_available,
)
from tqcascade.metrics import teds
from tqcascade.routing import TIER_LABELS, RoutingPolicy

RULE = "─" * 78


def show_table(table, limit: int = 5, indent: str = "    ") -> None:
    if not table:
        print(f"{indent}(empty)")
        return
    widths = []
    for column in range(max(len(r) for r in table)):
        widths.append(
            min(24, max((len(str(row[column])) for row in table if column < len(row)), default=0))
        )
    for row in table[:limit]:
        cells = []
        for index, width in enumerate(widths):
            text = str(row[index]) if index < len(row) else ""
            if len(text) > width:
                text = text[: width - 1] + "…"
            cells.append(text.ljust(width))
        print(indent + " | ".join(cells))
    if len(table) > limit:
        print(f"{indent}... {len(table) - limit} more row(s)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="Enable the local model tier.")
    parser.add_argument("--local-model", default="qwen2.5:7b")
    parser.add_argument("--frontier-model", default="qwen2.5:14b")
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()

    if args.llm and ollama_available():
        local = OllamaCorrector(args.local_model)
        frontier = OllamaCorrector(args.frontier_model, timeout=600)
    else:
        if args.llm:
            print("Ollama is not reachable; falling back to the rule tier only.\n")
        local = NullCorrector("local_llm (off)")
        frontier = NullCorrector("frontier_llm (off)")

    cascade = Cascade(
        rule_corrector=RuleCorrector(),
        local_corrector=local,
        frontier_corrector=frontier,
        config=CascadeConfig(policy=RoutingPolicy()),
    )

    picks = ["clean", "light", "moderate", "severe"][: args.count]
    pool = bm.build_benchmark(size=60, seed=7)
    chosen = []
    for severity in picks:
        match = next((i for i in pool if i.severity == severity), None)
        if match:
            chosen.append(match)

    for item in chosen:
        candidate = score_candidate_row(item.damaged, "camelot_stream")
        result = cascade.run([candidate])

        print(RULE)
        print(f"{item.item_id}   faults: {', '.join(item.faults) or 'none'}")
        print(RULE)
        print("  What the router measured (no ground truth involved):")
        print(
            f"    row consistency {candidate['row_width_consistency']:.2f}   "
            f"empty {candidate['empty_cell_ratio']:.2f}   "
            f"numeric body {candidate['numeric_body_ratio']:.2f}"
        )
        print(
            f"    TQI {candidate['table_quality_index']:.3f}  ->  "
            f"Candidate Score {candidate['candidate_score']:.3f}"
        )
        print(f"\n  Decision: {TIER_LABELS.get(result.initial_tier, result.initial_tier)}")
        print(f"    {result.routing_reason}")
        if result.disagreement_reason:
            print(f"    {result.disagreement_reason}")

        print("\n  Extracted table as it arrived:")
        show_table(item.damaged)

        for attempt in result.attempts:
            verdict = "accepted" if attempt.validation_passed else "rejected"
            print(
                f"\n  Tier {TIER_LABELS.get(attempt.tier, attempt.tier)} "
                f"via {attempt.backend} -> {verdict} ({attempt.latency_seconds:.1f}s)"
            )
            for note in attempt.notes[:4]:
                print(f"      did: {note}")
            for failure in attempt.failures[:3]:
                print(f"      rejected because: {failure}")

        print(f"\n  Final tier: {TIER_LABELS.get(result.final_tier, result.final_tier)}")
        print("  Table kept:")
        show_table(result.table)

        before = teds(item.damaged, item.ground_truth)
        after = teds(result.table, item.ground_truth)
        print(
            f"\n  Ground-truth check (never visible to the system): "
            f"TEDS {before:.3f} -> {after:.3f}  ({after - before:+.3f})"
        )
        print(f"  Monetary cost: {result.monetary_cost:.3f}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
