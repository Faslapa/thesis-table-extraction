import sys
sys.path.append('src')
import pandas as pd
import json
import os

# Load metrics to find best candidates for manual review
with open('results/all_metrics.json') as f:
    metrics = json.load(f)

# Pick 30 tables that were corrected by LLM
llm_tables = [m for m in metrics if m.get('llm_used') == True]

# Sample across different error types
structural = [m for m in llm_tables if m.get('error_type') == 'structural'][:10]
completeness = [m for m in llm_tables if m.get('error_type') == 'completeness'][:10]
semantic = [m for m in llm_tables if m.get('error_type') == 'semantic'][:10]

sample = structural + completeness + semantic
print(f"Selected {len(sample)} tables for manual evaluation")
print("="*60)

results = []
for i, m in enumerate(sample, 1):
    table_name = m['table_name']
    pdf_name = m['pdf']
    error_type = m['error_type']
    
    # Find corrected CSV
    corrected_path = f"data/extracted_tables/corrected/{table_name}_corrected.csv"
    
    if not os.path.exists(corrected_path):
        continue
    
    try:
        corrected_df = pd.read_csv(corrected_path)
    except:
        continue
    
    print(f"\n[{i}/{len(sample)}] Table: {table_name}")
    print(f"PDF: {pdf_name} | Error type: {error_type}")
    print(f"\nCORRECTED TABLE:")
    print(corrected_df.to_string())
    print()
    
    # Ask for manual rating
    while True:
        rating = input("Is this correction correct? (y=yes, n=no, p=partial, s=skip): ").strip().lower()
        if rating in ['y', 'n', 'p', 's']:
            break
    
    if rating != 's':
        results.append({
            'table_name': table_name,
            'pdf': pdf_name,
            'error_type': error_type,
            'correct': rating == 'y',
            'partial': rating == 'p',
            'incorrect': rating == 'n'
        })
    
    print("-"*60)

# Summary
if results:
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    partial = sum(1 for r in results if r['partial'])
    incorrect = sum(1 for r in results if r['incorrect'])
    
    print("\n" + "="*60)
    print("MANUAL EVALUATION SUMMARY")
    print("="*60)
    print(f"Total evaluated : {total}")
    print(f"Correct         : {correct} ({correct/total*100:.1f}%)")
    print(f"Partial         : {partial} ({partial/total*100:.1f}%)")
    print(f"Incorrect       : {incorrect} ({incorrect/total*100:.1f}%)")
    print("="*60)
    
    # Save results
    with open('results/manual_evaluation.json', 'w') as f:
        json.dump({
            'results': results,
            'summary': {
                'total': total,
                'correct': correct,
                'partial': partial,
                'incorrect': incorrect,
                'accuracy': round(correct/total, 3)
            }
        }, f, indent=2)
    print("Saved to results/manual_evaluation.json")
