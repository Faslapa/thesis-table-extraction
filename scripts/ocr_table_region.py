import sys
sys.path.append('src')
import pytesseract
from PIL import Image, ImageDraw
import pandas as pd
import numpy as np
import os

def detect_table_region(image_path):
    """
    Detect table region in image using line detection.
    Tables have horizontal and vertical lines forming a grid.
    """
    img = Image.open(image_path).convert('L')  # grayscale
    img_array = np.array(img)
    
    height, width = img_array.shape
    
    # Find dark horizontal lines (table borders)
    h_lines = []
    for y in range(height):
        row = img_array[y, :]
        dark_pixels = np.sum(row < 100)
        if dark_pixels > width * 0.3:  # line spans 30% of width
            h_lines.append(y)
    
    # Find dark vertical lines (table borders)
    v_lines = []
    for x in range(width):
        col = img_array[:, x]
        dark_pixels = np.sum(col < 100)
        if dark_pixels > height * 0.1:  # line spans 10% of height
            v_lines.append(x)
    
    if len(h_lines) < 2 or len(v_lines) < 2:
        return None
    
    # Table region = bounding box of detected lines
    top = min(h_lines) - 10
    bottom = max(h_lines) + 10
    left = min(v_lines) - 10
    right = max(v_lines) + 10
    
    # Clamp to image bounds
    top = max(0, top)
    bottom = min(height, bottom)
    left = max(0, left)
    right = min(width, right)
    
    return (left, top, right, bottom)

def extract_table_only(image_path):
    """
    Detect table region and run OCR only on that region.
    """
    img = Image.open(image_path)
    
    # Step 1 - detect table region
    region = detect_table_region(image_path)
    
    if region is None:
        print(f"  No table region detected")
        return None
    
    left, top, right, bottom = region
    print(f"  Table region: {region}")
    
    # Step 2 - crop to table region only
    table_img = img.crop((left, top, right, bottom))
    
    # Step 3 - run OCR on cropped region only
    text = pytesseract.image_to_string(table_img, config='--psm 6')
    
    # Step 4 - parse into DataFrame
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    if len(lines) < 2:
        return None
    
    # Split each line into cells
    rows = []
    for line in lines:
        cells = line.split()
        if len(cells) >= 2:
            rows.append(cells)
    
    if len(rows) < 2:
        return None
    
    # Normalize column count
    max_cols = max(len(r) for r in rows)
    normalized = []
    for row in rows:
        while len(row) < max_cols:
            row.append('')
        normalized.append(row[:max_cols])
    
    df = pd.DataFrame(normalized[1:], columns=normalized[0])
    return df, table_img

# Test on our best examples
test_images = [
    'data/raw_pdfs/scanned_tables/10.1.1.7.2186_33.jpg',
    'data/raw_pdfs/scanned_tables/10.1.1.7.2186_34.jpg',
    'data/raw_pdfs/scanned_tables/10.1.1.160.552_18.jpg',
    'data/raw_pdfs/scanned_tables/10.1.1.1.2013_63.jpg',
    'data/raw_pdfs/scanned_tables/10.1.1.1.2013_64.jpg',
]

os.makedirs('results/ocr_examples', exist_ok=True)

for img_path in test_images:
    name = os.path.basename(img_path).replace('.jpg', '')
    print(f"\nProcessing: {name}")
    
    result = extract_table_only(img_path)
    
    if result is not None:
        df, table_img = result
        print(f"  Extracted: {df.shape}")
        print(df.head(5).to_string())
        
        # Save cropped table image
        table_img.save(f'results/ocr_examples/{name}_table_region.jpg')
        df.to_csv(f'results/ocr_examples/{name}_extracted.csv', index=False)
    else:
        print("  Failed to extract table")
