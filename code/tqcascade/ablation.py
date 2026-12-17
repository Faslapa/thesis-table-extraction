"""Extractor ablation on a real PDF run.

Answers a question the framework's design implicitly claims: is running several
extractors and picking by Candidate Score actually better than committing to the
single best one?

Reads the `all_candidates.csv` produced by run_pdf.py and, for every subset of
extractors, reports the mean best Candidate Score and how many pages would land in
each routing tier.

Usage:
    .venv/bin/python work/tqcascade/ablation.py \
        --run outputs/tqcascade_runs/annual_report_rules_only/Annual-statistical-report-2023-2024
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade.routing import ACCEPT, RoutingPolicy, decide_tier


def load_candidates(run_dir: Path) -> dict[int, list[dict]]:
    path = run_dir / "all_candidates.csv"
    by_page: dict[int, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = {
                "page": int(row["page"]),
                "method": row["method"],
                "candidate_score": float(row["candidate_score"]),
                "rows": int(float(row["rows"])),
                "columns": int(float(row["columns"])),
                "table_quality_index": float(row["table_quality_index"]),
                "empty_cell_ratio": float(row["empty_cell_ratio"]),
                "row_width_consistency": float(row["row_width_consistency"]),
                "numeric_body_ratio": float(row["numeric_body_ratio"]),
                "key_value_ratio": float(row["key_value_ratio"]),
            }
            by_page[record["page"]].append(record)
    return by_page


def evaluate_subset(by_page, methods: set[str], policy: RoutingPolicy) -> dict:
    scores = []
    tiers: dict[str, int] = {}
    covered = 0

    for page in sorted(by_page):
        pool = [c for c in by_page[page] if c["method"] in methods]
        if not pool:
            scores.append(0.0)
            tiers["no_candidate"] = tiers.get("no_candidate", 0) + 1
            continue
        covered += 1
        best = max(pool, key=lambda c: c["candidate_score"])
        scores.append(best["candidate_score"])
        tier, _ = decide_tier(best, policy)
        tiers[tier] = tiers.get(tier, 0) + 1

    return {
        "methods": sorted(methods),
        "pages_with_a_candidate": covered,
        "mean_best_score": round(statistics.mean(scores), 4) if scores else 0.0,
        "median_best_score": round(statistics.median(scores), 4) if scores else 0.0,
        "accepted_pages": tiers.get(ACCEPT, 0),
        "tier_counts": tiers,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="A per-PDF output directory from run_pdf.py")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run)
    by_page = load_candidates(run_dir)
    all_methods = sorted({c["method"] for page in by_page.values() for c in page})
    policy = RoutingPolicy()

    full = evaluate_subset(by_page, set(all_methods), policy)

    singles = [evaluate_subset(by_page, {m}, policy) for m in all_methods]
    singles.sort(key=lambda r: -r["mean_best_score"])

    pairs = [evaluate_subset(by_page, set(p), policy) for p in combinations(all_methods, 2)]
    pairs.sort(key=lambda r: -r["mean_best_score"])

    pages = len(by_page)
    print(f"Pages analysed: {pages}   candidates: "
          f"{sum(len(v) for v in by_page.values())}")
    print()
    print(f"{'extractor set':<52}{'mean score':>12}{'accepted':>10}")
    print("-" * 74)
    print(f"{'ALL (' + str(len(all_methods)) + ' extractors, the framework)':<52}"
          f"{full['mean_best_score']:>12.3f}{full['accepted_pages']:>10}")
    for row in pairs[:3]:
        label = " + ".join(m.replace("pdfplumber_", "pp_").replace("camelot_", "cm_")
                           for m in row["methods"])
        print(f"{'  best pairs: ' + label:<52}{row['mean_best_score']:>12.3f}"
              f"{row['accepted_pages']:>10}")
    for row in singles:
        print(f"{'  only ' + row['methods'][0]:<52}{row['mean_best_score']:>12.3f}"
              f"{row['accepted_pages']:>10}")

    best_single = singles[0]
    print()
    print(
        f"Multi-extractor selection beats the best single extractor "
        f"({best_single['methods'][0]}) by "
        f"{full['mean_best_score'] - best_single['mean_best_score']:+.3f} mean Candidate "
        f"Score and {full['accepted_pages'] - best_single['accepted_pages']:+d} accepted pages."
    )

    result = {
        "pages": pages,
        "all_extractors": full,
        "single_extractors": singles,
        "best_pairs": pairs[:5],
        "gain_over_best_single": {
            "best_single": best_single["methods"][0],
            "mean_score_gain": round(
                full["mean_best_score"] - best_single["mean_best_score"], 4
            ),
            "accepted_page_gain": full["accepted_pages"] - best_single["accepted_pages"],
        },
    }
    out_path = Path(args.out) if args.out else run_dir / "extractor_ablation.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
