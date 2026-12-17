"""Run the TQ-Cascade over a real PDF (or a folder of PDFs).

Usage:
    .venv/bin/python work/tqcascade/run_pdf.py \
        --input inputs/pdfs/Annual-statistical-report-2023-2024.pdf \
        --out outputs/tqcascade_runs/annual_report \
        --local-model qwen2.5:7b --frontier-model qwen2.5:14b

Add --no-llm to route with the rule tier only, which is fast and needs no model server.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade.cascade import Cascade, CascadeConfig
from tqcascade.correctors import (
    NullCorrector,
    OllamaCorrector,
    RuleCorrector,
    ollama_available,
)
from tqcascade.extract import extract_candidates, profile_pages
from tqcascade.routing import TIER_LABELS, RoutingPolicy


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_table(path: Path, table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(table)


def process_pdf(pdf_path: Path, out_dir: Path, cascade: Cascade, args) -> dict:
    pdf_out = out_dir / pdf_path.stem
    pdf_out.mkdir(parents=True, exist_ok=True)

    print(f"Profiling {pdf_path.name}")
    profile = profile_pages(pdf_path, max_pages=args.max_pages)
    write_csv(pdf_out / "page_profile.csv", profile)

    candidate_pages = [p["page"] for p in profile if p["candidate_page"]]
    print(f"  {len(candidate_pages)} candidate page(s) of {len(profile)}")

    summary_rows = []
    candidate_rows = []
    started = time.time()

    for page in candidate_pages:
        candidates = extract_candidates(pdf_path, page, use_camelot=not args.no_camelot)
        if not candidates:
            continue
        for candidate in candidates:
            candidate_rows.append(
                {k: v for k, v in candidate.items() if k != "table"}
            )

        result = cascade.run(candidates)
        selected = max(candidates, key=lambda c: c["candidate_score"])

        final_path = pdf_out / "final_tables" / f"page_{page:03d}_final.csv"
        write_table(final_path, result.table)

        summary_rows.append(
            {
                "page": page,
                "selected_method": selected["method"],
                "candidates": len(candidates),
                "rows": selected["rows"],
                "columns": selected["columns"],
                "table_quality_index": selected["table_quality_index"],
                "candidate_score": selected["candidate_score"],
                **result.as_dict(),
                "final_table_csv": str(final_path),
            }
        )
        print(
            f"  page {page:>3}: {selected['method']:<18} "
            f"score={selected['candidate_score']:.3f} "
            f"{result.initial_tier} -> {result.final_tier}"
            + (f"  [{result.disagreement_reason}]" if result.disagreement_reason else "")
        )

    write_csv(pdf_out / "page_summary.csv", summary_rows)
    write_csv(pdf_out / "all_candidates.csv", candidate_rows)

    tier_counts: dict[str, int] = {}
    for row in summary_rows:
        tier_counts[row["final_tier"]] = tier_counts.get(row["final_tier"], 0) + 1

    policy = cascade.config.policy
    human_count = tier_counts.get("human_review_required", 0)
    total_cost = sum(row["monetary_cost"] for row in summary_rows)
    # Separate the two currencies. Model spend is what the routing policy controls;
    # analyst time is a consequence, and mixing them hides which one moved.
    model_spend = round(total_cost - human_count * policy.human_review_cost, 4)
    baseline_model_spend = round(
        len(summary_rows) * policy.cost_of("frontier_llm_escalation"), 4
    )

    report = {
        "pdf": str(pdf_path),
        "pages_total": len(profile),
        "candidate_pages": len(candidate_pages),
        "tables_processed": len(summary_rows),
        "tier_counts": tier_counts,
        "tier_counts_labelled": {
            TIER_LABELS.get(k, k): v for k, v in tier_counts.items()
        },
        "escalated_tables": sum(1 for r in summary_rows if r["escalated"]),
        "disagreement_flags": sum(1 for r in summary_rows if r["disagreement_reason"]),
        "model_spend": model_spend,
        "all_frontier_model_spend": baseline_model_spend,
        "model_spend_saving": round(baseline_model_spend - model_spend, 4),
        "model_spend_saving_pct": (
            round((baseline_model_spend - model_spend) / baseline_model_spend * 100, 2)
            if baseline_model_spend
            else None
        ),
        "human_review_tables": human_count,
        "human_review_cost": round(human_count * policy.human_review_cost, 4),
        "total_cost_including_human_time": round(total_cost, 4),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (pdf_out / "run_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TQ-Cascade over real PDFs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--max-pdfs", type=int, default=None)
    parser.add_argument("--local-model", default="qwen2.5:7b")
    parser.add_argument("--frontier-model", default="qwen2.5:14b")
    parser.add_argument("--no-llm", action="store_true", help="Rule tier only.")
    parser.add_argument("--no-camelot", action="store_true")
    parser.add_argument("--accept", type=float, default=0.80)
    parser.add_argument("--rule", type=float, default=0.65)
    parser.add_argument("--local", type=float, default=0.50)
    parser.add_argument(
        "--escalate-on-disagreement",
        action="store_true",
        help="Escalate a tier when extractors disagree. Off by default: the flag is "
        "always reported, but the controlled experiment found escalating on it costs "
        "money without improving quality.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    pdfs = [input_path] if input_path.is_file() else sorted(input_path.glob("*.pdf"))
    if args.max_pdfs:
        pdfs = pdfs[: args.max_pdfs]
    if not pdfs:
        raise SystemExit(f"No PDFs found at {input_path}")

    policy = RoutingPolicy(
        accept_threshold=args.accept,
        rule_threshold=args.rule,
        local_threshold=args.local,
        disagreement_enabled=args.escalate_on_disagreement,
    )

    if args.no_llm or not ollama_available():
        if not args.no_llm:
            print("Ollama not reachable; running with the rule tier only.")
        local = NullCorrector("local_llm (disabled)")
        frontier = NullCorrector("frontier_llm (disabled)")
    else:
        local = OllamaCorrector(args.local_model)
        frontier = OllamaCorrector(args.frontier_model, timeout=600)

    cascade = Cascade(
        rule_corrector=RuleCorrector(),
        local_corrector=local,
        frontier_corrector=frontier,
        config=CascadeConfig(policy=policy),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for pdf_path in pdfs:
        print("=" * 70)
        reports.append(process_pdf(pdf_path, out_dir, cascade, args))

    write_csv(
        out_dir / "batch_summary.csv",
        [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in reports],
    )
    (out_dir / "batch_report.json").write_text(json.dumps(reports, indent=2))

    print("=" * 70)
    for report in reports:
        print(f"{Path(report['pdf']).name}: {report['tables_processed']} tables")
        for tier, count in sorted(report["tier_counts_labelled"].items(), key=lambda x: -x[1]):
            print(f"    {tier:<28} {count}")
        print(
            f"    model spend {report['model_spend']} vs all-frontier "
            f"{report['all_frontier_model_spend']} "
            f"(saving {report['model_spend_saving_pct']}%)"
        )
        print(
            f"    human review: {report['human_review_tables']} table(s); "
            f"disagreement flags: {report['disagreement_flags']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
