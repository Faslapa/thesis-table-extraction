import sys
sys.path.append('src')
import pdfplumber
import pandas as pd
from prompts.llm_corrector import correct_table_with_llm

with pdfplumber.open('data/raw_pdfs/government/gov_contracts.pdf') as pdf:
    page = pdf.pages[3]
    tables = page.extract_tables()
    original = pd.DataFrame(tables[0])

print('ORIGINAL TABLE:')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print(original.to_string())
print()

fixed, notes = correct_table_with_llm(original, 'structural')
print('CORRECTED TABLE:')
print(fixed.to_string())

original.to_csv('results/gov_correction_original.csv', index=False)
fixed.to_csv('results/gov_correction_example.csv', index=False)
print()
print('Saved.')
