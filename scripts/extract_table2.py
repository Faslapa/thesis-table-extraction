import pytesseract
from PIL import Image, ImageEnhance
import pandas as pd

img = Image.open('data/raw_pdfs/scanned_tables/10.1.1.1.2013_64.jpg')

# Crop just Table 2 region (top portion of image)
width, height = img.size
table2_crop = img.crop((0, int(height*0.1), width, int(height*0.42)))

# Enhance
gray = table2_crop.convert('L')
enhanced = ImageEnhance.Contrast(gray).enhance(2.0)

# OCR
text = pytesseract.image_to_string(enhanced, config='--psm 6')
print("RAW OCR:")
print(text)

# Parse manually - we know the structure
lines = [l.strip() for l in text.split('\n') if l.strip()]
print("\nLINES:")
for l in lines:
    print(repr(l))
