import sys
sys.path.append('src')
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import json, os

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

prompt = """This table was extracted from a PDF and has a two-level header structure.

Top level headers:
- Columns 1-3: no parent header (Cycle Name, KI, Distance)
- Columns 4-7: parent header is 'Percent Fuel Savings'

Sub-headers row: Cycle Name, KI (1/km), Distance (mi), Improved Speed, Decreased Accel, Eliminate Stops, Decreased Idle

Data rows:
2012_2, 3.30, 1.3, 5.9%, 9.5%, 29.2%, 17.4%
2145_1, 0.68, 11.2, 2.4%, 0.1%, 9.5%, 2.7%
4234_1, 0.59, 58.7, 8.5%, 1.3%, 8.5%, 3.3%
2032_2, 0.17, 57.8, 21.7%, 0.3%, 2.7%, 1.2%
4171_1, 0.07, 173.9, 58.1%, 1.6%, 2.1%, 0.5%

Return ONLY valid JSON:
{
  "parent_headers": ["", "", "", "Percent Fuel Savings", "Percent Fuel Savings", "Percent Fuel Savings", "Percent Fuel Savings"],
  "sub_headers": ["Cycle Name", "KI (1/km)", "Distance (mi)", "Improved Speed", "Decreased Accel", "Eliminate Stops", "Decreased Idle"],
  "rows": [
    ["2012_2", "3.30", "1.3", "5.9%", "9.5%", "29.2%", "17.4%"],
    ["2145_1", "0.68", "11.2", "2.4%", "0.1%", "9.5%", "2.7%"],
    ["4234_1", "0.59", "58.7", "8.5%", "1.3%", "8.5%", "3.3%"],
    ["2032_2", "0.17", "57.8", "21.7%", "0.3%", "2.7%", "1.2%"],
    ["4171_1", "0.07", "173.9", "58.1%", "1.6%", "2.1%", "0.5%"]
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

fixed_df.to_csv('results/test_correction_v2.csv', index=False)
print()
print('Saved.')
