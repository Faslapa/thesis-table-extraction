import sys
sys.path.append('src')
import pytesseract
from pdf2image import convert_from_path
import pandas as pd

images = convert_from_path('data/raw_pdfs/test_scanned_real.pdf', dpi=300)
img = images[0]

text = pytesseract.image_to_string(img)

# Parse newline-separated OCR text into table
lines = [line.strip() for line in text.split('\n') if line.strip()]
print("Lines found:", lines)

# Group into rows of 5 columns (we know this table has 5 columns)
num_cols = 5
rows = []
for i in range(0, len(lines), num_cols):
    row = lines[i:i+num_cols]
    while len(row) < num_cols:
        row.append('')
    rows.append(row)

df = pd.DataFrame(rows[1:], columns=rows[0])
print("\nPARSED TABLE:")
print(df)

df.to_csv('results/ocr_test_result.csv', index=False)
print("\nSaved to results/ocr_test_result.csv")
