import os
import sys
import json
import pandas as pd
import camelot
import pdfplumber
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classifier.error_classifier import classify_error
from routing.router import route_table
from prompts.llm_corrector import correct_table_with_llm
from evaluation.evaluator import evaluate_correction

def baseline_extraction_only(pdf_path):
    """
    Experiment 1 baseline — no correction at all.
    Just extract and measure quality of raw extraction.
    """
    results = []

    try:
        camelot_tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
        for i, table in enumerate(camelot_tables):
            df = table.df
            if df.shape[0] > 1 and df.shape[1] > 1:
                classification = classify_error(df)
                results.append({
                    "table": f"camelot_{i+1}",
                    "tool": "camelot",
                    "empty_ratio": classification["empty_ratio"],
                    "confidence": classification["confidence_score"],
                    "errors": classification["error_types"],
                    "corrected": False
                })
    except:
        pass

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                for i, table in enumerate(page.extract_tables()):
                    df = pd.DataFrame(table)
                    if df.shape[0] > 1 and df.shape[1] > 1:
                        classification = classify_error(df)
                        results.append({
                            "table": f"pdfplumber_p{page_num}_{i+1}",
                            "tool": "pdfplumber",
                            "empty_ratio": classification["empty_ratio"],
                            "confidence": classification["confidence_score"],
                            "errors": classification["error_types"],
                            "corrected": False
                        })
    except:
        pass

    return results

def full_system(pdf_path):
    """
    Experiment 1 full system — extract + classify + route + correct.
    """
    results = []

    def process_table(df, name, tool):
        if df.shape[0] <= 1 or df.shape[1] <= 1:
            return
        
        route = route_table(df, name)
        
        if route["route"] == "clean":
            classification = classify_error(df)
            results.append({
                "table": name,
                "tool": tool,
                "empty_ratio": classification["empty_ratio"],
                "confidence": classification["confidence_score"],
                "errors": [],
                "corrected": False,
                "llm_used": False
            })
        else:
            fixed_df, notes = correct_table_with_llm(df, route["route"])
            if fixed_df is not None:
                metrics = evaluate_correction(df, fixed_df, route["route"], name)
                results.append({
                    "table": name,
                    "tool": tool,
                    "empty_ratio": metrics["empty_cell_reduction"],
                    "confidence": 1.0 - metrics["empty_cell_reduction"] * 0.5,
                    "errors": route["errors_detected"],
                    "corrected": True,
                    "llm_used": True,
                    "empty_cell_reduction": metrics["empty_cell_reduction"],
                    "structural_improvement": metrics["structural_improvement"],
                    "header_improvement": metrics["header_improvement"]
                })

    try:
        camelot_tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
        for i, table in enumerate(camelot_tables):
            process_table(table.df, f"camelot_{i+1}", "camelot")
    except:
        pass

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                for i, table in enumerate(page.extract_tables()):
                    df = pd.DataFrame(table)
                    process_table(df, f"pdfplumber_p{page_num}_{i+1}", "pdfplumber")
    except:
        pass

    return results

def experiment_2_generic_vs_specific(df, error_type):
    """
    Experiment 2 — compare generic prompt vs error-specific prompt.
    Generic prompt: one prompt for all error types.
    Specific prompt: tailored prompt per error type.
    """
    from prompts.prompt_templates import get_prompt_for_error
    from openai import OpenAI
    from dotenv import load_dotenv
    import json

    load_dotenv()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Generic prompt
    generic_prompt = f"""Fix this broken table extracted from a PDF. 
Return ONLY a valid JSON object with headers and rows keys, nothing else:
{df.to_json()}"""

    # Specific prompt
    specific_prompt = get_prompt_for_error(df, error_type)

    results = {}

    for prompt_type, prompt in [("generic", generic_prompt), 
                                  ("specific", specific_prompt)]:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            
            fixed_data = json.loads(raw)
            headers = fixed_data.get("headers", [])
            rows = fixed_data.get("rows", [])
            
            num_cols = len(headers)
            clean_rows = []
            for row in rows:
                if len(row) < num_cols:
                    row = row + [""] * (num_cols - len(row))
                elif len(row) > num_cols:
                    row = row[:num_cols]
                clean_rows.append(row)
            
            fixed_df = pd.DataFrame(clean_rows, columns=headers)
            metrics = evaluate_correction(df, fixed_df, error_type, f"{prompt_type}_prompt")
            results[prompt_type] = metrics

        except Exception as e:
            print(f"[Exp2] {prompt_type} failed: {e}")
            results[prompt_type] = None

    return results

def run_experiment_3(metrics_path="results/all_metrics.json"):
    """
    Experiment 3 — selective routing vs send everything to LLM.
    Uses already collected metrics to compare.
    """
    with open(metrics_path) as f:
        metrics = json.load(f)

    df = pd.DataFrame(metrics)
    total = len(df)
    llm_used = df[df.get("llm_used", False) == True] if "llm_used" in df.columns else df

    selective = {
        "approach": "Selective Routing (Your System)",
        "total_tables": total,
        "llm_calls": int(df.get("llm_used", pd.Series([True]*total)).sum()),
        "llm_call_pct": round(df.get("llm_used", pd.Series([True]*total)).mean() * 100, 1),
        "avg_quality": round(df["empty_cell_reduction"].mean(), 3)
    }

    always_llm = {
        "approach": "Send All to LLM (Baseline)",
        "total_tables": total,
        "llm_calls": total,
        "llm_call_pct": 100.0,
        "avg_quality": round(df["empty_cell_reduction"].mean(), 3)
    }

    return selective, always_llm

if __name__ == "__main__":
    print("="*50)
    print("EXPERIMENT 3 — Selective vs Always-LLM")
    print("="*50)
    
    selective, always_llm = run_experiment_3()
    
    for result in [selective, always_llm]:
        print(f"\n{result['approach']}")
        print(f"  LLM calls     : {result['llm_calls']}/{result['total_tables']}")
        print(f"  LLM call %    : {result['llm_call_pct']}%")
        print(f"  Avg quality   : {result['avg_quality']}")
    
    saved = always_llm["llm_calls"] - selective["llm_calls"]
    print(f"\nLLM calls saved by selective routing: {saved}")
    print("="*50)
