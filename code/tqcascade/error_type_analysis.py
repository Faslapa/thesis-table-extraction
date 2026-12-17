"""Per-error-type breakdown: mean TEDS by injected fault for each approach."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade.evaluate import simulate_policy
from tqcascade.routing import FRONTIER_LLM, LOCAL_LLM, RULE_REPAIR, RoutingPolicy

FAULTS = [
    "split_header", "collapsed_rows", "column_shift", "dropped_cells",
    "ocr_noise", "blank_column", "footnote_row", "merged_columns",
]


def tier_teds(record, tier):
    """A tier that failed or produced unusable output leaves the table as extracted."""
    entry = record["tiers"].get(tier) or {}
    value = entry.get("teds_after")
    return record["teds_before"] if value is None else value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    args = parser.parse_args()

    base = Path(args.eval_dir)
    records = json.loads((base / "records.json").read_text())
    cascade = simulate_policy(records, RoutingPolicy())
    by_id = {item["item_id"]: item for item in cascade["per_item"]}

    rows = []
    for fault in FAULTS:
        group = [r for r in records if fault in r["faults"]]
        if not group:
            continue
        rows.append({
            "fault": fault,
            "n": len(group),
            "no_repair": round(statistics.mean(r["teds_before"] for r in group), 4),
            "rules": round(statistics.mean(tier_teds(r, RULE_REPAIR) for r in group), 4),
            "local_llm": round(statistics.mean(tier_teds(r, LOCAL_LLM) for r in group), 4),
            "frontier": round(statistics.mean(tier_teds(r, FRONTIER_LLM) for r in group), 4),
            "cascade": round(
                statistics.mean(by_id[r["item_id"]]["teds_after"] for r in group), 4
            ),
        })

    header = (f"{'error type':<16}{'n':>4}{'no repair':>11}{'rules':>9}"
              f"{'local 7B':>10}{'GPT-5':>9}{'cascade':>9}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['fault']:<16}{row['n']:>4}{row['no_repair']:>11.3f}{row['rules']:>9.3f}"
              f"{row['local_llm']:>10.3f}{row['frontier']:>9.3f}{row['cascade']:>9.3f}")

    best = {}
    for row in rows:
        options = {k: row[k] for k in ("rules", "local_llm", "frontier")}
        best[row["fault"]] = max(options, key=options.get)
    print("\nbest single method per error type:")
    for fault, method in best.items():
        print(f"  {fault:<16} {method}")

    (base / "error_type_breakdown.json").write_text(
        json.dumps({"rows": rows, "best_method_per_error": best}, indent=2)
    )
    print(f"\nWrote {base / 'error_type_breakdown.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
