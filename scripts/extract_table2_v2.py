import pytesseract
from PIL import Image, ImageEnhance
import pandas as pd

img = Image.open('data/raw_pdfs/scanned_tables/10.1.1.1.2013_64.jpg')
width, height = img.size

# Crop more precisely around Table 2
table2_crop = img.crop((30, int(height*0.13), width-30, int(height*0.45)))
table2_crop.save('results/ocr_examples/table2_crop.jpg')

# Enhance aggressively
gray = table2_crop.convert('L')
enhanced = ImageEnhance.Contrast(gray).enhance(3.0)
enhanced = ImageEnhance.Sharpness(enhanced).enhance(3.0)

# OCR with table mode
text = pytesseract.image_to_string(enhanced, config='--psm 6 --oem 3')
print("RAW OCR:")
print(text)

lines = [l.strip() for l in text.split('\n') if l.strip()]
print("\nLINES:")
for l in lines:
    print(repr(l))

# Manually build the correct table since we know the structure
# From the image:
# Gender | Location | LFSS 1988 | LFSS 1995 | LFSS 1997
data = []
for line in lines:
    parts = line.split()
    # Lines with 3 numbers are data rows
    numbers = [p for p in parts if any(c.isdigit() for c in p)]
    if len(numbers) >= 2:
        text_parts = [p for p in parts if not any(c.isdigit() for c in p)]
        data.append(parts)
        print(f"Data line: {parts}")

