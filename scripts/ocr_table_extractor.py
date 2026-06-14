import sys
sys.path.append('src')
import pytesseract
from PIL import Image
import pandas as pd
import os

def extract_table_from_image(image_path):
    img = Image.open(image_path)
    
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    
    words = []
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        conf = int(data['conf'][i])
        if text and conf > 30:
            words.append({
                'text': text,
                'left': data['left'][i],
                'top': data['top'][i],
            })
    
    if not words:
        return None
    
    rows = {}
    for word in words:
        row_key = round(word['top'] / 15) * 15
        if row_key not in rows:
            rows[row_key] = []
        rows[row_key].append(word)
    
    sorted_rows = sorted(rows.items())
    
    table_rows = []
    for top, row_words in sorted_rows:
        row_words_sorted = sorted(row_words, key=lambda w: w['left'])
        if len(row_words_sorted) >= 3:
            table_rows.append([w['text'] for w in row_words_sorted])
    
    if len(table_rows) < 2:
        return None
    
    max_cols = max(len(r) for r in table_rows)
    normalized = []
    for row in table_rows:
        while len(row) < max_cols:
            row.append('')
        normalized.append(row[:max_cols])
    
    df = pd.DataFrame(normalized[1:], columns=normalized[0])
    return df

image_dir = 'data/raw_pdfs/scanned_tables'
images = sorted(os.listdir(image_dir))[:5]

results = []
for img_file in images:
    if not img_file.endswith('.jpg'):
        continue
    path = os.path.join(image_dir, img_file)
    print(f"\nProcessing: {img_file}")
    df = extract_table_from_image(path)
    if df is not None:
        print(f"Extracted table: {df.shape}")
        print(df.head(4))
        results.append({'image': img_file, 'shape': str(df.shape)})
    else:
        print("No table found")

print(f"\nExtracted tables from {len(results)}/{len(images)} images")
