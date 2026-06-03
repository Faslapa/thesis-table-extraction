import os
import sys
import pandas as pd
import camelot
import pdfplumber
from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from classifier.error_classifier import classify_error
from routing.router import route_table
from prompts.llm_corrector import correct_table_with_llm

def extract_tables(pdf_path):
    """Extract tables from PDF using both tools"""
    all_tables = {}

    # Camelot extraction
    try:
        camelot_tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
        for i, table in enumerate(camelot_tables):
            name = f"camelot_table_{i+1}"
            all_tables[name] = table.df
            print(f"[Extraction] Camelot found: {name} - Shape: {table.df.shape}")
    except Exception as e:
        print(f"[Extraction] Camelot error: {e}")

    # pdfplumber extraction
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_tables = page.extract_tables()
                for i, table in enumerate(page_tables):
                    df = pd.DataFrame(table)
                    name = f"pdfplumber_page{page_num}_table{i+1}"
                    all_tables[name] = df
                    print(f"[Extraction] pdfplumber found: {name} - Shape: {df.shape}")
    except Exception as e:
        print(f"[Extraction] pdfplumber error: {e}")

    return all_tables

def save_table(df, name, output_dir, subfolder="clean"):
    """Save a DataFrame to CSV"""
    folder = os.path.join(output_dir, subfolder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"[Save] Saved: {path}")
    return path

def run_pipeline(pdf_path, output_dir="data/extracted_tables"):
    """
    Full pipeline: extract → classify → route → correct → save
    """
    print("="*50)
    print("FULL PIPELINE STARTING")
    print(f"Input: {pdf_path}")
    print("="*50)

    stats = {
        "total_tables": 0,
        "clean_tables": 0,
        "corrected_tables": 0,
        "llm_calls": 0,
        "failed": 0
    }

    # Step 1 — Extract
    print("\n[Step 1] Extracting tables...")
    tables = extract_tables(pdf_path)
    stats["total_tables"] = len(tables)
    print(f"[Step 1] Total tables extracted: {len(tables)}")

    if len(tables) == 0:
        print("No tables found. Exiting.")
        return stats

    # Step 2-4 — Classify, Route, Correct
    print("\n[Step 2-4] Classifying, routing and correcting...")
    for name, df in tables.items():
        print(f"\n--- Processing: {name} ---")

        # Classify
        classification = classify_error(df)
        route = route_table(df, name)

        if route["route"] == "clean":
            # Save directly, no LLM needed
            save_table(df, name, output_dir, subfolder="clean")
            stats["clean_tables"] += 1

        else:
            # Send to GPT-4 with correct prompt
            error_type = route["route"]
            stats["llm_calls"] += 1

            fixed_df, notes = correct_table_with_llm(df, error_type)

            if fixed_df is not None:
                save_table(fixed_df, f"{name}_corrected", output_dir, subfolder="corrected")
                stats["corrected_tables"] += 1
            else:
                save_table(df, f"{name}_failed", output_dir, subfolder="failed")
                stats["failed"] += 1

    # Summary
    print("\n" + "="*50)
    print("PIPELINE COMPLETE - SUMMARY")
    print("="*50)
    print(f"Total tables processed : {stats['total_tables']}")
    print(f"Clean tables saved     : {stats['clean_tables']}")
    print(f"Tables corrected by LLM: {stats['corrected_tables']}")
    print(f"LLM calls made         : {stats['llm_calls']}")
    print(f"Failed corrections     : {stats['failed']}")
    if stats['total_tables'] > 0:
        saved_pct = (stats['clean_tables'] / stats['total_tables']) * 100
        print(f"LLM calls saved        : {saved_pct:.0f}%")
    print("="*50)

    return stats

if __name__ == "__main__":
    run_pipeline("data/raw_pdfs/test_table.pdf")
