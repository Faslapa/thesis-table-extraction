import sys
sys.path.append('src')
import pandas as pd
import json
import os

with open('results/all_metrics.json') as f:
    metrics = json.load(f)

# Only pick tables with good metrics — worth evaluating
good_tables = [m for m in metrics 
               if m.get('llm_used') == True
               and m.get('header_improvement', 0) > 0.5
               and m.get('empty_cell_reduction', 0) > 0.5
               and m.get('original_shape', '(1') not in ['(1, 1)', '(2, 2)', '(3, 3)']]

print(f"Found {len(good_tables)} good candidate tables")

# Sample 20
import random
random.seed(42)
sample = random.sample(good_tables, min(20, len(good_tables)))

results = []
for i, m in enumerate(sample, 1):
    table_name = m['table_name']
    pdf_name = m['pdf']
    error_type = m['error_type']
    
    corrected_path = f"data/extracted_tables/corrected/{table_name}_corrected.csv"
    if not os.path.exists(corrected_path):
        continue
    
    try:
        corrected_df = pd.read_csv(corrected_path)
    except:
        continue

    # Skip garbage tables
    first_cell = str(corrected_df.iloc[0, 0]) if not corrected_df.empty else ''
    if len(first_cell) > 100:
        continue

    print(f"\n{'='*60}")
    print(f"[{i}/{len(sample)}] {table_name} | {pdf_name} | {error_type}")
    print(f"{'='*60}")
    print(f"Shape: {corrected_df.shape}")
    print(corrected_df.to_string())
    print()

    while True:
        rating = input("Correct? (y=yes / n=no / p=partial / s=skip): ").strip().lower()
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
