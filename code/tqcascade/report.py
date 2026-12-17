"""Turn evaluation results into figures and a claim-by-claim assessment.

Usage:
    .venv/bin/python work/tqcascade/report.py --results outputs/tqcascade_eval/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqcascade.routing import TIER_LABELS

TIER_ORDER = [
    "accept_without_llm",
    "accept_key_value_table",
    "rule_based_repair",
    "local_llm_review",
    "frontier_llm_escalation",
    "human_review_required",
    "reject_non_table",
]

TIER_COLORS = {
    "accept_without_llm": "#2f7d4f",
    "accept_key_value_table": "#4a9b6e",
    "rule_based_repair": "#3f7fa8",
    "local_llm_review": "#c98b2e",
    "frontier_llm_escalation": "#b8503f",
    "human_review_required": "#7a5195",
    "reject_non_table": "#8a8a8a",
}


def figure_routing_distribution(results: dict, out_path: Path) -> None:
    counts = results["routing_distribution"]["tier_counts"]
    total = sum(counts.values())
    tiers = [t for t in TIER_ORDER if counts.get(t)]
    values = [counts[t] for t in tiers]
    labels = [TIER_LABELS.get(t, t) for t in tiers]
    colors = [TIER_COLORS.get(t, "#666666") for t in tiers]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(labels, values, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Tables")
    ax.set_title(
        f"Where the {total} benchmark tables ended up\n"
        "(the cascade's headline result: paid-tier use is the exception)"
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + total * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value}  ({value / total * 100:.0f}%)",
            va="center",
            fontsize=10,
        )
    ax.set_xlim(0, max(values) * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_pareto(results: dict, grid: list[dict], out_path: Path) -> None:
    sweep = results["e5_threshold_sweep"]
    default = sweep["default"]
    frontier = sweep["pareto_frontier"]

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.scatter(
        [p["total_cost"] for p in grid],
        [p["mean_teds"] for p in grid],
        s=14,
        alpha=0.30,
        color="#9bb7c9",
        label=f"All {len(grid)} threshold settings",
    )
    ax.plot(
        [p["total_cost"] for p in frontier],
        [p["mean_teds"] for p in frontier],
        "-o",
        color="#1f5f8b",
        markersize=4.5,
        linewidth=1.8,
        label="Pareto frontier",
    )
    ax.scatter(
        [default["total_cost"]],
        [default["mean_teds"]],
        s=190,
        marker="*",
        color="#c0392b",
        zorder=5,
        label=(
            f"Thesis defaults "
            f"({default['accept']}/{default['rule']}/{default['local']})"
        ),
    )
    ax.set_xlabel("Total monetary cost for the benchmark (arbitrary currency units)")
    ax.set_ylabel("Mean TEDS against ground truth")
    ax.set_title("Cost-quality trade-off across routing thresholds")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_baselines(results: dict, out_path: Path) -> None:
    baselines = results["e6_baselines"]["baselines"]
    order = [
        "no_post_processing",
        "all_rule_naive",
        "all_local_llm_naive",
        "all_frontier_llm_naive",
        "all_frontier_llm_validated",
        "tq_cascade",
    ]
    names = {
        "no_post_processing": "No post-processing",
        "all_rule_naive": "Rules on everything",
        "all_local_llm_naive": "Local LLM on everything",
        "all_frontier_llm_naive": "Frontier LLM on everything",
        "all_frontier_llm_validated": "Frontier LLM + validation",
        "tq_cascade": "TQ-Cascade (this work)",
    }
    order = [o for o in order if o in baselines]

    costs = [baselines[o]["total_cost"] for o in order]
    quality = [baselines[o]["mean_teds"] for o in order]
    labels = [names[o] for o in order]
    colors = ["#8a8a8a", "#2f7d4f", "#c98b2e", "#b8503f", "#a0522d", "#3f7fa8"][: len(order)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    bars = ax1.bar(range(len(order)), costs, color=colors)
    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax1.set_ylabel("Total cost")
    ax1.set_title("Cost")
    for bar, value in zip(bars, costs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    bars = ax2.bar(range(len(order)), quality, color=colors)
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax2.set_ylabel("Mean TEDS")
    ax2.set_title("Quality")
    lowest = min(quality)
    ax2.set_ylim(max(0, lowest - 0.05), 1.0)
    for bar, value in zip(bars, quality):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("TQ-Cascade against single-strategy baselines", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_signal_validity(results: dict, records: list[dict], out_path: Path) -> None:
    e1 = results["e1_signal_validity"]
    severities = ["clean", "light", "moderate", "severe"]
    groups = {s: [] for s in severities}
    for record in records:
        if record["severity"] in groups:
            groups[record["severity"]].append(
                (record["candidate_score"], record["teds_before"])
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"clean": "#2f7d4f", "light": "#3f7fa8", "moderate": "#c98b2e", "severe": "#b8503f"}
    for severity in severities:
        points = groups[severity]
        if not points:
            continue
        ax1.scatter(
            [p[0] for p in points], [p[1] for p in points],
            s=30, alpha=0.75, color=colors[severity], label=severity,
        )
    ax1.set_xlabel("Candidate Score (what the router sees)")
    ax1.set_ylabel("TEDS against ground truth (what it cannot see)")
    ax1.set_title(
        f"Routing signal vs true quality\nSpearman "
        f"rho = {e1['spearman_candidate_score_vs_teds']}"
    )
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.25)

    means = e1["mean_score_by_severity"]
    present = [s for s in severities if s in means]
    bars = ax2.bar(present, [means[s] for s in present],
                   color=[colors[s] for s in present])
    ax2.set_ylabel("Mean Candidate Score")
    ax2.set_title("Candidate Score falls monotonically with damage")
    for bar, s in zip(bars, present):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{means[s]:.3f}", ha="center", va="bottom", fontsize=9)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_rule_vs_llm(results: dict, out_path: Path, key: str = "e3_rule_vs_llm") -> None:
    e3 = results[key]
    tiers = [t for t in ("rule_based_repair", "local_llm_review", "frontier_llm_escalation")
             if t in e3]
    labels = [TIER_LABELS.get(t, t) for t in tiers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#3f7fa8", "#c98b2e", "#b8503f"][: len(tiers)]

    before = e3["mean_teds_before"]
    after = [e3[t]["mean_teds_after"] for t in tiers]
    bars = ax1.bar(labels, after, color=colors)
    ax1.axhline(before, color="#555", linestyle="--", linewidth=1.2,
                label=f"Before repair ({before:.3f})")
    ax1.set_ylabel("Mean TEDS after repair")
    ax1.set_title(f"Repairing the '{e3['fault']}' fault (n={e3['n']})")
    ax1.legend(fontsize=9)
    for bar, value in zip(bars, after):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(axis="x", labelrotation=12)

    solved = [e3[t]["solved_exactly"] for t in tiers]
    worse = [e3[t]["made_worse"] for t in tiers]
    x = range(len(tiers))
    ax2.bar([i - 0.2 for i in x], solved, width=0.4, color="#2f7d4f", label="Solved exactly")
    ax2.bar([i + 0.2 for i in x], worse, width=0.4, color="#b8503f", label="Made worse")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=12)
    ax2.set_ylabel(f"Tables (of {e3['n']})")
    ax2.set_title("Outcomes per tier")
    ax2.legend(fontsize=9)

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def figure_overcorrection(results: dict, out_path: Path) -> None:
    e2 = results["e2_overcorrection"]
    if not e2.get("evaluated"):
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    categories = ["Made worse", "Unchanged", "Improved"]
    values = [e2["harmed"], e2["unchanged"], e2["helped"]]
    colors = ["#b8503f", "#8a8a8a", "#2f7d4f"]
    bars = ax.bar(categories, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(value), ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Tables")
    ax.set_title(
        "What happens if the accept gate is ignored\n"
        f"and the local LLM rewrites already-good tables (n={e2['evaluated']}, "
        f"mean TEDS change {e2['mean_teds_delta_if_llm_applied']:+.3f})"
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--figures", default=None)
    args = parser.parse_args()

    results_path = Path(args.results)
    results = json.loads(results_path.read_text())
    base = results_path.parent
    figures = Path(args.figures) if args.figures else base / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    records = json.loads((base / "records.json").read_text())
    grid_path = base / "threshold_sweep_grid.json"
    grid = json.loads(grid_path.read_text()) if grid_path.exists() else []

    figure_routing_distribution(results, figures / "routing_distribution.png")
    figure_signal_validity(results, records, figures / "signal_validity.png")
    figure_baselines(results, figures / "baselines.png")
    figure_rule_vs_llm(results, figures / "rule_vs_llm_split_header.png")
    if "e3b_rule_vs_llm_ocr" in results:
        figure_rule_vs_llm(
            results, figures / "rule_vs_llm_ocr_noise.png", key="e3b_rule_vs_llm_ocr"
        )
    figure_overcorrection(results, figures / "overcorrection.png")
    if grid:
        figure_pareto(results, grid, figures / "pareto.png")

    print(f"Figures written to {figures}")
    for path in sorted(figures.glob("*.png")):
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
