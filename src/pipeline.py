import os
import sys
import pandas as pd
import camelot
import pdfplumber
from dotenv import load_dotenv
from datetime import datetime
import json

load_dotenv()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from classifier.error_classifier import classify_error
from routing.router import route_table
from prompts.llm_corrector import correct_table_with_llm
from evaluation.evaluator import evaluate_correction, save_metrics

def extract_tables(pdf_path):
    all_tables = {}

    try:
        camelot_tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
        for i, table in enumerate(camelot_tables):
            if table.df.shape[0] > 1 and table.df.shape[1] > 1:
                name = f"camelot_table_{i+1}"
                all_tables[name] = table.df
                print(f"[Extraction] Camelot: {name} - Shape: {table.df.shape}")
    except Exception as e:
        print(f"[Extraction] Camelot error: {e}")

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_tables = page.extract_tables()
                for i, table in enumerate(page_tables):
                    df = pd.DataFrame(table)
                    if df.shape[0] > 1 and df.shape[1] > 1:
                        name = f"pdfplumber_page{page_num}_table{i+1}"
                        all_tables[name] = df
                        print(f"[Extraction] pdfplumber: {name} - Shape: {df.shape}")
    except Exception as e:
        print(f"[Extraction] pdfplumber error: {e}")

    return all_tables

def save_table(df, name, output_dir, subfolder="clean"):
    folder = os.path.join(output_dir, subfolder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.csv")
    df.to_csv(path, index=False)
    return path

def run_pipeline(pdf_path, output_dir="data/extracted_tables"):
    print("="*50)
    print(f"PIPELINE: {os.path.basename(pdf_path)}")
    print("="*50)

    stats = {
        "pdf": os.path.basename(pdf_path),
        "timestamp": datetime.now().isoformat(),
        "total_tables": 0,
        "clean_tables": 0,
        "corrected_tables": 0,
        "failed": 0,
        "llm_calls": 0
    }

    metrics_log = []

    # Step 1 — Extract
    tables = extract_tables(pdf_path)
    stats["total_tables"] = len(tables)

    if len(tables) == 0:
        print("No tables found.")
        return stats, []

    # Step 2-4 — Classify, Route, Correct, Evaluate
    for name, df in tables.items():
        print(f"\n--- {name} ---")
        route = route_table(df, name)

        if route["route"] == "clean":
            save_table(df, name, output_dir, subfolder="clean")
            stats["clean_tables"] += 1
            metrics_log.append({
                "table_name": name,
                "pdf": os.path.basename(pdf_path),
                "route": "clean",
                "llm_used": False,
                "empty_cell_reduction": 1.0,
                "structural_improvement": 0.0,
                "header_improvement": 0.0
            })

        else:
            error_type = route["route"]
            stats["llm_calls"] += 1
            fixed_df, notes = correct_table_with_llm(df, error_type)

            if fixed_df is not None:
                save_table(fixed_df, f"{name}_corrected", output_dir, subfolder="corrected")
                stats["corrected_tables"] += 1

                # Evaluate the correction
                eval_metrics = evaluate_correction(df, fixed_df, error_type, name)
                eval_metrics["pdf"] = os.path.basename(pdf_path)
                eval_metrics["llm_used"] = True
                eval_metrics["correction_notes"] = notes
                metrics_log.append(eval_metrics)
            else:
                save_table(df, f"{name}_failed", output_dir, subfolder="failed")
                stats["failed"] += 1

    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Total tables   : {stats['total_tables']}")
    print(f"Clean          : {stats['clean_tables']}")
    print(f"Corrected      : {stats['corrected_tables']}")
    print(f"LLM calls      : {stats['llm_calls']}")
    print(f"Failed         : {stats['failed']}")
    print("="*50)

    return stats, metrics_log

def run_on_all_pdfs(pdf_root="data/raw_pdfs", output_dir="data/extracted_tables"):
    """Run pipeline on all 80 PDFs and collect metrics"""
    all_stats = []
    all_metrics = []

    pdf_files = []
    for root, dirs, files in os.walk(pdf_root):
        for f in files:
            if f.endswith(".pdf"):
                pdf_files.append(os.path.join(root, f))

    print(f"Found {len(pdf_files)} PDFs to process\n")

    for i, pdf_path in enumerate(pdf_files, 1):
        print(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_path}")
        try:
            stats, metrics = run_pipeline(pdf_path, output_dir)
            all_stats.append(stats)
            all_metrics.extend(metrics)
        except Exception as e:
            print(f"Failed on {pdf_path}: {e}")

    # Save all metrics
    save_metrics(all_metrics, "results/all_metrics.json")

    # Save summary stats
    os.makedirs("results", exist_ok=True)
    with open("results/pipeline_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    print("\n" + "="*50)
    print("ALL PDFS PROCESSED")
    print(f"Total metrics saved: {len(all_metrics)}")
    print("="*50)

    return all_stats, all_metrics

if __name__ == "__main__":
    # Test on single PDF first
    run_pipeline("data/raw_pdfs/test_table.pdf")
