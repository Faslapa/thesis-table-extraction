import pytesseract
from PIL import Image, ImageEnhance
import pandas as pd

img = Image.open('data/raw_pdfs/scanned_tables/10.1.1.1.2013_63.jpg')
img_gray = img.convert('L')
img_contrast = ImageEnhance.Contrast(img_gray).enhance(2.0)
img_sharp = ImageEnhance.Sharpness(img_contrast).enhance(2.0)

text = pytesseract.image_to_string(img_sharp, config='--psm 6')
lines = [line.strip() for line in text.split('\n') if line.strip()]

# Find table start - line with years
table_lines = []
in_table = False
for line in lines:
    if '1990' in line and '1991' in line:
        in_table = True
    if in_table:
        table_lines.append(line)
    if in_table and 'Notes:' in line:
        break

print("TABLE LINES FOUND:")
for l in table_lines[:20]:
    print(repr(l))

# Parse into rows
rows = []
for line in table_lines[1:]:  # skip header line
    if 'Notes:' in line or 'Wome' in line:
        break
    parts = line.split()
    if len(parts) >= 4:
        rows.append(parts)

# Build DataFrame
headers = ['Category', 'Subcategory', '1990', '1991', '1992', '1993', '1994', '1995']

clean_rows = []
for row in rows:
    while len(row) < 8:
        row.append('')
    clean_rows.append(row[:8])

df = pd.DataFrame(clean_rows, columns=headers)
print("\nEXTRACTED TABLE:")
print(df.to_string())

df.to_csv('results/ocr_examples/activity_employment_table.csv', index=False)
print("\nSaved to results/ocr_examples/activity_employment_table.csv")
