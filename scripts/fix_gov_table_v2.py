import sys
sys.path.append('src')
import pdfplumber
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import json, os

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

with pdfplumber.open('data/raw_pdfs/government/gov_contracts.pdf') as pdf:
    page = pdf.pages[3]
    tables = page.extract_tables()
    original = pd.DataFrame(tables[0])

print('ORIGINAL TABLE:')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print(original.to_string())
print()

prompt = """This table has a two-level header structure extracted from a PDF.
Row 0 contains parent headers - 'JRC-Acquis' spans columns 1-4 and 'EURLEX57K' spans columns 5-8.
Row 1 contains sub-headers - Label, DE, TT, MT, DO repeated for each parent group.

Return ONLY valid JSON:
{
  "parent_headers": ["", "JRC-Acquis", "JRC-Acquis", "JRC-Acquis", "JRC-Acquis", "EURLEX57K", "EURLEX57K", "EURLEX57K", "EURLEX57K"],
  "sub_headers": ["Label", "DE", "TT", "MT", "DO", "DE", "TT", "MT", "DO"],
  "rows": [
    ["Max", "24", "30", "14", "10", "26", "30", "15", "9"],
    ["Min", "1", "1", "1", "1", "1", "1", "1", "1"],
    ["Mean", "5.46", "6.04", "4.74", "3.39", "5.07", "5.94", "4.55", "3.24"],
    ["StdDev", "1.73", "3.14", "1.92", "1.17", "1.7", "3.06", "1.82", "1.04"],
    ["Median", "6", "5", "5", "3", "5", "5", "4", "3"],
    ["Mode", "6", "4", "4", "3", "6", "4", "4", "3"]
  ]
}"""

response = client.chat.completions.create(
    model='gpt-4o-mini',
    messages=[{'role': 'user', 'content': prompt}],
    temperature=0
)

raw = response.choices[0].message.content.strip()
if raw.startswith('```'):
    raw = raw.split('```')[1]
    if raw.startswith('json'):
        raw = raw[4:]

data = json.loads(raw)

parent_headers = data['parent_headers']
sub_headers = data['sub_headers']
rows = data['rows']

# Fix column mismatch
num_cols = len(parent_headers)
clean_rows = []
for row in rows:
    if len(row) < num_cols:
        row = row + [''] * (num_cols - len(row))
    elif len(row) > num_cols:
        row = row[:num_cols]
    clean_rows.append(row)

multi_cols = pd.MultiIndex.from_arrays([parent_headers, sub_headers])
fixed_df = pd.DataFrame(clean_rows, columns=multi_cols)

print('CORRECTED TABLE WITH PARENT HEADERS:')
print(fixed_df.to_string())

fixed_df.to_csv('results/gov_correction_v2.csv')
print()
print('Saved to results/gov_correction_v2.csv')
