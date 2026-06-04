import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

os.makedirs("results/charts", exist_ok=True)

def chart_experiment_2():
    """Generic vs Specific Prompt comparison"""
    with open("results/experiment_2.json") as f:
        data = json.load(f)

    metrics = ["empty_cell_reduction", "structural_improvement", "header_improvement"]
    labels = ["Empty Cell\nReduction", "Structural\nImprovement", "Header\nImprovement"]

    generic = [data["structural_table"]["generic"][m] for m in metrics]
    specific = [data["structural_table"]["specific"][m] for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, generic, width, label="Generic Prompt", color="#e74c3c", alpha=0.85)
    bars2 = ax.bar(x + width/2, specific, width, label="Specific Prompt", color="#2ecc71", alpha=0.85)

    ax.set_title("Experiment 2 — Generic vs Error-Specific Prompts\n(Structural Error Tables)", 
                 fontsize=13, fontweight='bold')
    ax.set_ylabel("Score (0 to 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig("results/charts/experiment_2.png", dpi=150)
    plt.close()
    print("[Chart] Saved: experiment_2.png")

def chart_experiment_3():
    """Selective routing vs always LLM"""
    categories = ["Selective\nRouting\n(Your System)", "Always\nLLM\n(Baseline)"]
    llm_calls = [497, 613]
    colors = ["#2ecc71", "#e74c3c"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    bars = ax1.bar(categories, llm_calls, color=colors, alpha=0.85, width=0.5)
    ax1.set_title("LLM Calls Made", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Number of LLM Calls")
    ax1.set_ylim(0, 700)
    ax1.grid(axis='y', alpha=0.3)
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(int(bar.get_height())), ha='center', fontsize=11, fontweight='bold')

    quality = [0.842, 0.842]
    bars2 = ax2.bar(categories, quality, color=colors, alpha=0.85, width=0.5)
    ax2.set_title("Average Correction Quality", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Quality Score (0 to 1)")
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.3f}', ha='center', fontsize=11, fontweight='bold')

    fig.suptitle("Experiment 3 — Selective Routing vs Always-LLM\n116 LLM calls saved with identical quality",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig("results/charts/experiment_3.png", dpi=150)
    plt.close()
    print("[Chart] Saved: experiment_3.png")

def chart_overall_results():
    """Overall pipeline results across 80 PDFs"""
    with open("results/all_metrics.json") as f:
        metrics = json.load(f)

    df = pd.DataFrame(metrics)

    # Error type distribution
    error_counts = {"clean": 0, "structural": 0, "completeness": 0, "semantic": 0}
    for m in metrics:
        route = m.get("route", "")
        if route in error_counts:
            error_counts[route] += 1
        elif not m.get("llm_used", False):
            error_counts["clean"] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    labels = list(error_counts.keys())
    sizes = list(error_counts.values())
    colors = ["#2ecc71", "#e74c3c", "#f39c12", "#3498db"]
    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90
    )
    ax1.set_title("Table Distribution by Type\n(618 total tables)", 
                  fontsize=12, fontweight='bold')

    # Quality metrics bar chart
    llm_df = df[df.get("llm_used", pd.Series([False]*len(df))) == True] if "llm_used" in df.columns else df
    
    quality_metrics = {
        "Empty Cell\nReduction": df["empty_cell_reduction"].mean(),
        "Structural\nImprovement": df["structural_improvement"].mean(),
        "Header\nImprovement": df["header_improvement"].mean()
    }

    bars = ax2.bar(quality_metrics.keys(), quality_metrics.values(), 
                   color=["#3498db", "#e67e22", "#9b59b6"], alpha=0.85)
    ax2.set_title("Average Correction Quality\nAcross All 80 PDFs", 
                  fontsize=12, fontweight='bold')
    ax2.set_ylabel("Score (0 to 1)")
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{bar.get_height():.3f}', ha='center', fontsize=11, fontweight='bold')

    fig.suptitle("Overall Pipeline Results — 80 PDFs, 618 Tables",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("results/charts/overall_results.png", dpi=150)
    plt.close()
    print("[Chart] Saved: overall_results.png")

if __name__ == "__main__":
    print("="*50)
    print("GENERATING THESIS CHARTS")
    print("="*50)
    chart_experiment_2()
    chart_experiment_3()
    chart_overall_results()
    print("\nAll charts saved to results/charts/")
    print("="*50)
