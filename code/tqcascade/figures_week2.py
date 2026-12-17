"""Figures for the week-2 results: baselines, error types, scanned, ablation, thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY, BLUE, GREEN, AMBER, RED = "#8a8a8a", "#3f7fa8", "#2f7d4f", "#c98b2e", "#b8503f"


def fig_baselines(results, out):
    baselines = results["e6_baselines"]["baselines"]
    order = [
        ("no_post_processing", "No post-processing", GREY),
        ("all_rule_naive", "Rules on everything", GREEN),
        ("all_local_llm_naive", "Local 7B on everything", AMBER),
        ("all_frontier_llm_naive", "GPT-5 on everything", RED),
        ("tq_cascade", "TQ-Cascade", BLUE),
    ]
    order = [o for o in order if o[0] in baselines]
    costs = [baselines[k]["total_cost"] for k, _, _ in order]
    quality = [baselines[k]["mean_teds"] for k, _, _ in order]
    labels = [lab for _, lab, _ in order]
    colors = [c for _, _, c in order]

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ax.scatter(costs, quality, s=210, c=colors, zorder=5, edgecolors="white", linewidths=1.6)
    # Rules-only and the cascade sit close together, so their labels are pushed apart.
    offsets = {"Rules on everything": (10, -24), "TQ-Cascade": (10, 6)}
    for x, y, label in zip(costs, quality, labels):
        ax.annotate(
            f"{label}\n({x:.2f}, {y:.3f})", (x, y),
            textcoords="offset points", xytext=offsets.get(label, (10, -6)), fontsize=9,
        )
    ax.set_xlabel("Total cost for the 80-table benchmark")
    ax.set_ylabel("Mean TEDS against ground truth")
    ax.set_title("Quality against cost: the cascade versus single-strategy baselines")
    ax.grid(alpha=0.25)
    ax.set_xlim(-0.6, max(costs) * 1.35)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_error_types(breakdown, out):
    rows = breakdown["rows"]
    faults = [r["fault"].replace("_", " ") for r in rows]
    series = [
        ("no_repair", "No repair", GREY),
        ("rules", "Rules", GREEN),
        ("local_llm", "Local 7B", AMBER),
        ("frontier", "GPT-5", RED),
        ("cascade", "Cascade", BLUE),
    ]
    x = range(len(rows))
    width = 0.16

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    for index, (key, label, color) in enumerate(series):
        offset = (index - 2) * width
        ax.bar([i + offset for i in x], [r[key] for r in rows], width,
               label=label, color=color)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{f}\n(n={r['n']})" for f, r in zip(faults, rows)], fontsize=8.5)
    ax.set_ylabel("Mean TEDS")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Repair quality by error type")
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_scanned(scanned, out):
    approaches = scanned["approaches"]
    order = [
        ("no_repair", "No repair", GREY),
        ("rules_only", "Rules", GREEN),
        ("local_llm_only", "Local 7B", AMBER),
        ("cascade", "Cascade", BLUE),
        ("frontier_only", "GPT-5", RED),
    ]
    order = [o for o in order if o[0] in approaches]
    labels = [lab for _, lab, _ in order]
    values = [approaches[k]["mean_teds"] for k, _, _ in order]
    costs = [approaches[k]["total_cost"] for k, _, _ in order]
    colors = [c for _, _, c in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    bars = ax1.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylabel("Mean TEDS")
    ax1.set_ylim(0.6, 1.02)
    ax1.set_title("Scanned tables: quality (n=30, real Tesseract OCR damage)")
    ax1.tick_params(axis="x", labelrotation=12)

    bars = ax2.bar(labels, costs, color=colors)
    for bar, value in zip(bars, costs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Total cost")
    ax2.set_title("Scanned tables: cost")
    ax2.tick_params(axis="x", labelrotation=12)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_ablation(ablation, out):
    rows = [r for r in ablation if r["variant"] != "full framework"]
    labels = [r["variant"].replace("without ", "− ") for r in rows]
    deltas = [r["delta_teds"] for r in rows]
    colors = [RED if d < 0 else GREEN for d in deltas]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bars = ax.barh(labels, deltas, color=colors)
    ax.axvline(0, color="#444", linewidth=1)
    ax.invert_yaxis()
    for bar, row in zip(bars, rows):
        offset = 0.0006 if row["delta_teds"] >= 0 else -0.0006
        ax.text(
            bar.get_width() + offset, bar.get_y() + bar.get_height() / 2,
            f"{row['delta_teds']:+.4f}   (cost {row['delta_cost']:+.2f})",
            va="center", ha="left" if row["delta_teds"] >= 0 else "right", fontsize=9,
        )
    ax.set_xlabel("Change in mean TEDS when the component is removed")
    ax.set_title("Component ablation: what each part of the framework contributes")
    span = max(abs(min(deltas)), abs(max(deltas))) or 0.01
    ax.set_xlim(-span * 2.6, span * 2.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_thresholds(grid, selection, out):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.scatter([p["total_cost"] for p in grid], [p["mean_teds"] for p in grid],
               s=14, alpha=0.28, color="#9bb7c9", label=f"All {len(grid)} settings")

    frontier = sorted(
        [p for p in grid if not any(
            q["total_cost"] <= p["total_cost"] and q["mean_teds"] >= p["mean_teds"]
            and (q["total_cost"] < p["total_cost"] or q["mean_teds"] > p["mean_teds"])
            for q in grid)],
        key=lambda p: p["total_cost"])
    ax.plot([p["total_cost"] for p in frontier], [p["mean_teds"] for p in frontier],
            "-o", color=BLUE, markersize=4, linewidth=1.6, label="Pareto frontier")

    marks = [
        ("rule_A_max_quality", "A: max quality", RED, "^"),
        ("rule_B_cheapest_within_1pct_of_best", "B: within 1% of best", AMBER, "s"),
        ("rule_C_best_quality_per_cost", "C: best per unit cost", GREY, "v"),
        ("rule_D_knee_point", "D: knee (recommended)", GREEN, "*"),
    ]
    for key, label, color, marker in marks:
        p = selection[key]
        ax.scatter([p["total_cost"]], [p["mean_teds"]], s=260 if marker == "*" else 130,
                   marker=marker, color=color, zorder=6, edgecolors="white",
                   linewidths=1.2, label=label)

    ax.set_xlabel("Total cost for the benchmark")
    ax.set_ylabel("Mean TEDS")
    ax.set_title("Threshold selection: four explicit rules on the cost-quality frontier")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--scanned-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base = Path(args.eval_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads((base / "results.json").read_text())
    selection_ablation = json.loads((base / "selection_and_ablation.json").read_text())
    breakdown = json.loads((base / "error_type_breakdown.json").read_text())
    grid = json.loads((base / "threshold_sweep_grid.json").read_text())
    scanned = json.loads((Path(args.scanned_dir) / "results.json").read_text())

    fig_baselines(results, out_dir / "w2_baselines.png")
    fig_error_types(breakdown, out_dir / "w2_error_types.png")
    fig_scanned(scanned, out_dir / "w2_scanned.png")
    fig_ablation(selection_ablation["ablation"], out_dir / "w2_ablation.png")
    fig_thresholds(grid, selection_ablation["threshold_selection"], out_dir / "w2_thresholds.png")

    print(f"Figures written to {out_dir}")
    for path in sorted(out_dir.glob("w2_*.png")):
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
