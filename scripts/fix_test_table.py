import sys
sys.path.append('src')
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
import json, os

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

original = pd.DataFrame([
    ['Cycle\nName', 'KI\n(1/km)', 'Distance\n(mi)', 'Percent Fuel Savings', None, None, None],
    [None, None, None, 'Improved\nSpeed', 'Decreased\nAccel', 'Eliminate\nStops', 'Decreased\nIdle'],
    ['2012_2', '3.30', '1.3', '5.9%', '9.5%', '29.2%', '17.4%'],
    ['2145_1', '0.68', '11.2', '2.4%', '0.1%', '9.5%', '2.7%'],
    ['4234_1', '0.59', '58.7', '8.5%', '1.3%', '8.5%', '3.3%'],
    ['2032_2', '0.17', '57.8', '21.7%', '0.3%', '2.7%', '1.2%'],
    ['4171_1', '0.07', '173.9', '58.1%', '1.6%', '2.1%', '0.5%']
])

prompt = """This table has a two-level header structure extracted from a PDF.
Row 0 contains top-level headers. Row 1 contains sub-headers.
'Percent Fuel Savings' in row 0 is a parent header spanning columns 4 to 7.
The sub-headers in row 1 (Improved Speed, Decreased Accel, Eliminate Stops, Decreased Idle) belong under it.

Merge both header rows into one row using the most specific header name for each column.
Keep all 7 columns. Keep all data rows exactly as they are.

BROKEN TABLE:
""" + original.to_json() + """

Return ONLY valid JSON:
{
  "headers": ["header1","header2"],
  "rows": [["val1","val2"]]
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
fixed = pd.DataFrame(data['rows'], columns=data['headers'])
print('ORIGINAL TABLE:')
print(original.to_string())
print()
print('CORRECTED TABLE:')
print(fixed.to_string())
fixed.to_csv('results/good_correction_example.csv', index=False)
original.to_csv('results/good_correction_original.csv', index=False)
print('Saved.')
