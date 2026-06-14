import sys
sys.path.append('src')
import pandas as pd
import json
import os
import random

with open('results/all_metrics.json') as f:
    metrics = json.load(f)

good_tables = [m for m in metrics 
               if m.get('llm_used') == True
               and m.get('header_improvement', 0) > 0.5
               and m.get('empty_cell_reduction', 0) > 0.5]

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

    first_cell = str(corrected_df.iloc[0, 0]) if not corrected_df.empty else ''
    if len(first_cell) > 100:
        continue

    os.system('clear')
    print(f"TABLE {i}/20")
    print(f"File: {pdf_name} | Error: {error_type}")
    print(f"Shape: {corrected_df.shape}")
    print("-"*60)
    print(corrected_df.to_string())
    print("-"*60)
    print("y = correct | n = incorrect | p = partial | s = skip")

    while True:
        rating = input("Your rating: ").strip().lower()
        if rating in ['y', 'n', 'p', 's']:
            break

    if rating != 's':
        results.append({
            'No': i,
            'Table': table_name,
            'PDF': pdf_name,
            'Error Type': error_type,
            'Rating': 'Correct' if rating=='y' else 'Partial' if rating=='p' else 'Incorrect'
        })

# Show results as table
if results:
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("MANUAL EVALUATION RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    
    total = len(results)
    correct = (df['Rating'] == 'Correct').sum()
    partial = (df['Rating'] == 'Partial').sum()
    incorrect = (df['Rating'] == 'Incorrect').sum()
    
    print("\nSUMMARY:")
    print(f"Correct   : {correct}/{total} ({correct/total*100:.1f}%)")
    print(f"Partial   : {partial}/{total} ({partial/total*100:.1f}%)")
    print(f"Incorrect : {incorrect}/{total} ({incorrect/total*100:.1f}%)")

    with open('results/manual_evaluation.json', 'w') as f:
        json.dump({'results': results, 'summary': {
            'total': total, 'correct': int(correct),
            'partial': int(partial), 'incorrect': int(incorrect),
            'accuracy': round(correct/total, 3)
        }}, f, indent=2)
    print("\nSaved to results/manual_evaluation.json")
