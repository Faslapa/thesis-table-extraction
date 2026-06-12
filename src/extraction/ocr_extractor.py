import pytesseract
import pdfplumber
import camelot
import pandas as pd
import numpy as np
from pdf2image import convert_from_path
from PIL import Image
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def is_image_based_pdf(pdf_path):
    """
    Check if a PDF is image-based or text-based.
    Returns True if image-based (needs OCR), False if text-based.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages[:3]:
                text = page.extract_text()
                if text and len(text.strip()) > 50:
                    return False
        return True
    except:
        return True

def extract_tables_with_ocr(pdf_path, output_dir=None):
    """
    Extract tables from image-based PDFs using OCR.
    
    Steps:
    1. Convert PDF pages to images
    2. Run Tesseract OCR on each image
    3. Parse OCR text into table structure
    4. Return list of DataFrames
    
    Input: pdf_path - path to PDF file
    Output: list of DataFrames
    """
    print(f"\n[OCR] Processing: {os.path.basename(pdf_path)}")
    tables = []
    
    try:
        # Step 1 - Convert PDF to images
        print("[OCR] Converting PDF pages to images...")
        images = convert_from_path(pdf_path, dpi=300)
        print(f"[OCR] Converted {len(images)} pages")
        
        for page_num, image in enumerate(images, 1):
            print(f"[OCR] Processing page {page_num}...")
            
            # Step 2 - Run OCR
            ocr_text = pytesseract.image_to_string(image, config='--psm 6')
            
            # Step 3 - Try to detect table structure
            table_df = parse_ocr_text_to_table(ocr_text, page_num)
            
            if table_df is not None and not table_df.empty:
                tables.append({
                    'page': page_num,
                    'dataframe': table_df,
                    'source': 'ocr'
                })
                print(f"[OCR] Found table on page {page_num} - Shape: {table_df.shape}")
            
            # Step 4 - Try Tesseract's built-in table detection
            tsv_data = pytesseract.image_to_data(
                image, 
                output_type=pytesseract.Output.DATAFRAME,
                config='--psm 6'
            )
            
            grid_df = parse_tsv_to_table(tsv_data, page_num)
            if grid_df is not None and not grid_df.empty:
                tables.append({
                    'page': page_num,
                    'dataframe': grid_df,
                    'source': 'ocr_grid'
                })
    
    except Exception as e:
        print(f"[OCR] Error: {e}")
    
    return tables

def parse_ocr_text_to_table(text, page_num):
    """
    Parse raw OCR text into a table structure.
    Looks for lines with consistent spacing that suggest table rows.
    """
    if not text:
        return None
    
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    if len(lines) < 2:
        return None
    
    # Find lines that look like table rows (contain multiple words/numbers)
    table_lines = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            table_lines.append(parts)
    
    if len(table_lines) < 2:
        return None
    
    # Normalize row lengths
    max_cols = max(len(row) for row in table_lines)
    normalized = []
    for row in table_lines:
        while len(row) < max_cols:
            row.append('')
        normalized.append(row[:max_cols])
    
    df = pd.DataFrame(normalized)
    return df

def parse_tsv_to_table(tsv_df, page_num):
    """
    Parse Tesseract TSV output into a grid-based table.
    Uses word positions to reconstruct table structure.
    """
    try:
        # Filter confident words only
        words = tsv_df[
            (tsv_df['conf'] > 30) & 
            (tsv_df['text'].str.strip() != '')
        ].copy()
        
        if words.empty:
            return None
        
        # Cluster words into rows based on vertical position
        words['row_group'] = (words['top'] / 20).astype(int)
        words['col_group'] = (words['left'] / 50).astype(int)
        
        # Build grid
        grid = {}
        for _, word in words.iterrows():
            r = word['row_group']
            c = word['col_group']
            if r not in grid:
                grid[r] = {}
            if c not in grid[r]:
                grid[r][c] = []
            grid[r][c].append(str(word['text']))
        
        if not grid:
            return None
        
        # Convert to DataFrame
        rows = sorted(grid.keys())
        all_cols = sorted(set(c for row in grid.values() for c in row.keys()))
        
        table_data = []
        for r in rows:
            row_data = []
            for c in all_cols:
                cell = ' '.join(grid[r].get(c, ['']))
                row_data.append(cell)
            table_data.append(row_data)
        
        df = pd.DataFrame(table_data)
        
        # Filter out rows that are mostly empty
        df = df[df.apply(lambda row: row.str.strip().ne('').sum() > 1, axis=1)]
        
        return df if not df.empty else None
    
    except Exception as e:
        return None

def extract_tables_smart(pdf_path):
    """
    Smart extraction that chooses the right method:
    - Text-based PDF: use Camelot + pdfplumber (existing method)
    - Image-based PDF: use OCR
    
    This is the main function to call.
    """
    print(f"\n[Smart Extract] Analyzing: {os.path.basename(pdf_path)}")
    
    if is_image_based_pdf(pdf_path):
        print("[Smart Extract] Image-based PDF detected - using OCR")
        ocr_tables = extract_tables_with_ocr(pdf_path)
        return {f"ocr_page{t['page']}_table{i+1}": t['dataframe'] 
                for i, t in enumerate(ocr_tables)}
    else:
        print("[Smart Extract] Text-based PDF detected - using Camelot + pdfplumber")
        tables = {}
        
        try:
            camelot_tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
            for i, table in enumerate(camelot_tables):
                if table.df.shape[0] > 1 and table.df.shape[1] > 1:
                    tables[f"camelot_table_{i+1}"] = table.df
        except:
            pass
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    for i, table in enumerate(page.extract_tables()):
                        df = pd.DataFrame(table)
                        if df.shape[0] > 1 and df.shape[1] > 1:
                            tables[f"pdfplumber_page{page_num}_table{i+1}"] = df
        except:
            pass
        
        return tables

if __name__ == "__main__":
    print("="*50)
    print("OCR EXTRACTOR - TEST RUN")
    print("="*50)
    
    # Test on text-based PDF
    print("\n--- Testing text-based PDF ---")
    tables = extract_tables_smart("data/raw_pdfs/test_table.pdf")
    print(f"Found {len(tables)} tables")
    for name, df in tables.items():
        print(f"  {name}: {df.shape}")
    
    # Test on pubtables (image-based)
    print("\n--- Testing image-based PDF ---")
    tables = extract_tables_smart("data/raw_pdfs/pubtables_paper.pdf")
    print(f"Found {len(tables)} tables")
    for name, df in tables.items():
        print(f"  {name}: {df.shape}")
    
    print("\n" + "="*50)
    print("OCR EXTRACTOR TEST COMPLETE")
    print("="*50)

def extract_table_from_ocr_text(text, expected_cols=None):
    """
    Improved parser for OCR text.
    Uses newline separation instead of space separation.
    """
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    if len(lines) < 2:
        return None
    
    # Auto-detect number of columns from first few lines
    if expected_cols is None:
        expected_cols = min(len(lines), 6)
    
    rows = []
    for i in range(0, len(lines), expected_cols):
        row = lines[i:i+expected_cols]
        while len(row) < expected_cols:
            row.append('')
        rows.append(row)
    
    if len(rows) < 2:
        return None
    
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df
