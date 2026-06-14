import json
import pandas as pd

with open('results/pipeline_stats.json') as f:
    gpt4_stats = json.load(f)

with open('results/pipeline_stats_ollama.json') as f:
    llama_stats = json.load(f)

with open('results/all_metrics.json') as f:
    gpt4_metrics = json.load(f)

with open('results/all_metrics_ollama.json') as f:
    llama_metrics = json.load(f)

g_total = sum(s['total_tables'] for s in gpt4_stats)
g_clean = sum(s['clean_tables'] for s in gpt4_stats)
g_corrected = sum(s['corrected_tables'] for s in gpt4_stats)
g_failed = sum(s['failed'] for s in gpt4_stats)
g_llm = sum(s['llm_calls'] for s in gpt4_stats)

l_total = sum(s['total_tables'] for s in llama_stats)
l_clean = sum(s['clean_tables'] for s in llama_stats)
l_corrected = sum(s['corrected_tables'] for s in llama_stats)
l_failed = sum(s['failed'] for s in llama_stats)
l_llm = sum(s['llm_calls'] for s in llama_stats)

gdf = pd.DataFrame(gpt4_metrics)
ldf = pd.DataFrame(llama_metrics)

print('='*60)
print('GPT-4 vs LLAMA 3 COMPARISON')
print('='*60)
print(f"{'Metric':<30} {'GPT-4':>12} {'Llama 3':>12}")
print('-'*60)
print(f"{'Total tables':<30} {g_total:>12} {l_total:>12}")
print(f"{'Clean tables':<30} {g_clean:>12} {l_clean:>12}")
print(f"{'Corrected tables':<30} {g_corrected:>12} {l_corrected:>12}")
print(f"{'Failed tables':<30} {g_failed:>12} {l_failed:>12}")
print(f"{'LLM calls made':<30} {g_llm:>12} {l_llm:>12}")
print(f"{'Cost':<30} {'Paid API':>12} {'Free':>12}")
print('-'*60)
print(f"{'Avg empty cell reduction':<30} {gdf['empty_cell_reduction'].mean():>12.3f} {ldf['empty_cell_reduction'].mean():>12.3f}")
print(f"{'Avg structural improvement':<30} {gdf['structural_improvement'].mean():>12.3f} {ldf['structural_improvement'].mean():>12.3f}")
print(f"{'Avg header improvement':<30} {gdf['header_improvement'].mean():>12.3f} {ldf['header_improvement'].mean():>12.3f}")
print('='*60)
