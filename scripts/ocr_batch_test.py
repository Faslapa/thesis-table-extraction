import sys
sys.path.append('src')
import pytesseract
from PIL import Image
import pandas as pd
import os
import json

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
    
    table_rows = []
    for top, row_words in sorted(rows.items()):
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
    
    return pd.DataFrame(normalized[1:], columns=normalized[0])

image_dir = 'data/raw_pdfs/scanned_tables'
images = [f for f in sorted(os.listdir(image_dir)) if f.endswith('.jpg')]

print(f"Processing {len(images)} images...")

success = 0
failed = 0
results = []

for i, img_file in enumerate(images, 1):
    path = os.path.join(image_dir, img_file)
    try:
        df = extract_table_from_image(path)
        if df is not None and df.shape[0] > 2 and df.shape[1] > 2:
            success += 1
            results.append({
                'image': img_file,
                'rows': df.shape[0],
                'cols': df.shape[1],
                'status': 'success'
            })
            # Save extracted table
            out_path = f"data/extracted_tables/ocr_scanned/{img_file.replace('.jpg', '.csv')}"
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            df.to_csv(out_path, index=False)
        else:
            failed += 1
            results.append({'image': img_file, 'status': 'failed'})
    except Exception as e:
        failed += 1
        results.append({'image': img_file, 'status': 'error', 'error': str(e)})
    
    if i % 50 == 0:
        print(f"Progress: {i}/{len(images)} - Success: {success}, Failed: {failed}")

print("\n" + "="*50)
print("OCR BATCH RESULTS")
print("="*50)
print(f"Total images    : {len(images)}")
print(f"Tables extracted: {success} ({success/len(images)*100:.1f}%)")
print(f"Failed          : {failed} ({failed/len(images)*100:.1f}%)")
print("="*50)

with open('results/ocr_batch_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Saved to results/ocr_batch_results.json")
