import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

def cell_accuracy(original_df, fixed_df, ground_truth_df):
    """
    Measures what percentage of cells are correct after correction.
    Compares fixed table against ground truth.
    """
    if ground_truth_df is None:
        return None
    
    try:
        # Align shapes
        rows = min(len(fixed_df), len(ground_truth_df))
        cols = min(len(fixed_df.columns), len(ground_truth_df.columns))
        
        fixed = fixed_df.iloc[:rows, :cols].astype(str)
        truth = ground_truth_df.iloc[:rows, :cols].astype(str)
        
        correct = (fixed.values == truth.values).sum()
        total = rows * cols
        
        return round(correct / total, 4) if total > 0 else 0
    except:
        return 0

def empty_cell_reduction(original_df, fixed_df):
    """
    Measures how many empty cells were filled by correction.
    This works WITHOUT ground truth — purely structural measure.
    """
    original_empty = (original_df.isnull().sum().sum() + 
                     (original_df == '').sum().sum())
    fixed_empty = (fixed_df.isnull().sum().sum() + 
                  (fixed_df == '').sum().sum())
    
    if original_empty == 0:
        return 1.0  # already clean
    
    reduction = (original_empty - fixed_empty) / original_empty
    return round(max(0, reduction), 4)

def structural_improvement(original_df, fixed_df):
    """
    Measures if row/column consistency improved after correction.
    """
    def consistency_score(df):
        row_lengths = df.apply(lambda row: row.notna().sum(), axis=1)
        if row_lengths.max() == 0:
            return 0
        return row_lengths.min() / row_lengths.max()
    
    original_score = consistency_score(original_df)
    fixed_score = consistency_score(fixed_df)
    
    improvement = fixed_score - original_score
    return round(improvement, 4)

def header_quality_score(df):
    """
    Scores header quality from 0 to 1.
    1.0 = all headers are meaningful strings
    0.0 = all headers are numbers or empty
    """
    headers = df.columns.tolist()
    good_headers = 0
    
    for h in headers:
        h_str = str(h).strip()
        if (not h_str.isdigit() and 
            h_str != '' and 
            h_str != 'nan' and
            len(h_str) > 1):
            good_headers += 1
    
    return round(good_headers / len(headers), 4) if headers else 0

def evaluate_correction(original_df, fixed_df, error_type, table_name):
    """
    Main evaluation function.
    Evaluates one table correction and returns all metrics.
    """
    metrics = {
        "table_name": table_name,
        "error_type": error_type,
        "timestamp": datetime.now().isoformat(),
        "original_shape": str(original_df.shape),
        "fixed_shape": str(fixed_df.shape),
        "empty_cell_reduction": empty_cell_reduction(original_df, fixed_df),
        "structural_improvement": structural_improvement(original_df, fixed_df),
        "original_header_quality": header_quality_score(original_df),
        "fixed_header_quality": header_quality_score(fixed_df),
        "header_improvement": round(
            header_quality_score(fixed_df) - header_quality_score(original_df), 4
        )
    }
    
    return metrics

def evaluate_pipeline_run(results_log):
    """
    Summarizes metrics across all tables in a pipeline run.
    Input: list of metric dictionaries from evaluate_correction()
    """
    if not results_log:
        return {}
    
    df = pd.DataFrame(results_log)
    
    summary = {
        "total_tables": len(df),
        "avg_empty_cell_reduction": round(df["empty_cell_reduction"].mean(), 4),
        "avg_structural_improvement": round(df["structural_improvement"].mean(), 4),
        "avg_header_improvement": round(df["header_improvement"].mean(), 4),
        "by_error_type": {}
    }
    
    for error_type in df["error_type"].unique():
        subset = df[df["error_type"] == error_type]
        summary["by_error_type"][error_type] = {
            "count": len(subset),
            "avg_empty_reduction": round(subset["empty_cell_reduction"].mean(), 4),
            "avg_structural_improvement": round(subset["structural_improvement"].mean(), 4)
        }
    
    return summary

def save_metrics(metrics_list, output_path="results/evaluation_metrics.json"):
    """Save all metrics to a JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics_list, f, indent=2)
    print(f"[Eval] Metrics saved to {output_path}")

if __name__ == "__main__":
    print("="*50)
    print("EVALUATION FRAMEWORK - TEST RUN")
    print("="*50)

    # Simulate original broken table
    original = pd.DataFrame([
        ['Cycle Name', 'KI', None, None],
        [None, None, 'Eliminate Stops', 'Decreased Idle'],
        ['2012_2', '3.30', '29.2%', '17.4%'],
        ['2145_1', '0.68', '9.5%', '2.7%']
    ])

    # Simulate fixed table
    fixed = pd.DataFrame({
        'Cycle Name': ['2012_2', '2145_1'],
        'KI': ['3.30', '0.68'],
        'Eliminate Stops': ['29.2%', '9.5%'],
        'Decreased Idle': ['17.4%', '2.7%']
    })

    metrics = evaluate_correction(original, fixed, 'structural', 'test_table')
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    print("\n" + "="*50)
    print("EVALUATION FRAMEWORK READY")
    print("="*50)
