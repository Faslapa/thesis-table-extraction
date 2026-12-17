"""OCR quality before any repair, across scan conditions.

The scanned benchmark uses favourable conditions (260 dpi, 13 pt print). This script
renders the same source tables at lower resolutions and smaller print, runs the same
degradation and the same two OCR readers, and records the quality of the selected
candidate against ground truth. No repair tier is run and no model is called, so the
table it produces describes the input the framework would face, nothing more.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade.metrics import numeric_preservation, spearman, teds
from tqcascade.scanned import rebuild_scanned_benchmark

CONDITIONS = [(260, 13), (200, 10), (150, 10), (150, 8), (120, 9), (100, 9)]
ACCEPT_THRESHOLD = 0.80


def describe(items) -> dict:
    rows = []
    for item in items:
        if not item["candidates"]:
            rows.append({"teds": 0.0, "score": 0.0, "numeric": 0.0, "severity": item["severity"]})
            continue
        best = max(item["candidates"], key=lambda c: c["candidate_score"])
        rows.append(
            {
                "teds": teds(best["table"], item["ground_truth"]),
                "score": best["candidate_score"],
                "numeric": numeric_preservation(best["table"], item["ground_truth"]),
                "severity": item["severity"],
            }
        )
    quality = [r["teds"] for r in rows]
    scores = [r["score"] for r in rows]
    return {
        "n": len(rows),
        "mean_teds_before_repair": round(statistics.mean(quality), 4),
        "tables_read_exactly": sum(1 for q in quality if q >= 0.999),
        "tables_below_0_90": sum(1 for q in quality if q < 0.90),
        "mean_numeric_preservation": round(statistics.mean(r["numeric"] for r in rows), 4),
        "accepted_at_0_80": sum(1 for s in scores if s >= ACCEPT_THRESHOLD),
        "candidate_score_min": min(scores),
        "candidate_score_max": max(scores),
        "spearman_score_vs_teds": round(spearman(scores, quality), 4),
        "by_severity": {
            sev: round(statistics.mean(r["teds"] for r in rows if r["severity"] == sev), 4)
            for sev in ("light", "moderate", "heavy")
        },
        "overflowing_cells_in_render": sum(i.get("overflowing_cells", 0) for i in items),
        "scans_without_candidate": sum(1 for i in items if not i["candidates"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-from", required=True, help="scanned_items.json with the source tables")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=909)
    args = parser.parse_args()

    source = json.loads(Path(args.tables_from).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for dpi, fontsize in CONDITIONS:
        print(f"== {dpi} dpi, {fontsize} pt", flush=True)
        items = rebuild_scanned_benchmark(
            source, seed=args.seed, work_dir=out_dir / f"scans_{dpi}dpi_{fontsize}pt",
            dpi=dpi, fontsize=fontsize,
        )
        row = {"dpi": dpi, "fontsize": fontsize, **describe(items)}
        results.append(row)
        print(f"   mean TEDS {row['mean_teds_before_repair']}, read exactly {row['tables_read_exactly']}/"
              f"{row['n']}, accepted {row['accepted_at_0_80']}, Spearman {row['spearman_score_vs_teds']}",
              flush=True)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
