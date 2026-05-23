import camelot
import pdfplumber
import pandas as pd
import os

def extract_with_camelot(pdf_path):
    """Extract tables from PDF using Camelot"""
    print(f"\n[Camelot] Extracting from: {pdf_path}")
    try:
        tables = camelot.read_pdf(pdf_path, pages='1-3', flavor='lattice')
        print(f"[Camelot] Found {len(tables)} tables")
        return tables
    except Exception as e:
        print(f"[Camelot] Error: {e}")
        return []

def extract_with_pdfplumber(pdf_path):
    """Extract tables from PDF using pdfplumber"""
    print(f"\n[pdfplumber] Extracting from: {pdf_path}")
    tables = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages[:3], 1):
                page_tables = page.extract_tables()
                if page_tables:
                    for i, table in enumerate(page_tables):
                        df = pd.DataFrame(table)
                        tables.append({
                            'page': page_num,
                            'table_index': i,
                            'dataframe': df
                        })
                        print(f"[pdfplumber] Found table on page {page_num}, index {i} - Shape: {df.shape}")
    except Exception as e:
        print(f"[pdfplumber] Error: {e}")
    return tables

def save_results(camelot_tables, pdfplumber_tables, output_dir):
    """Save extracted tables to CSV"""
    os.makedirs(output_dir, exist_ok=True)

    # Save Camelot results
    for i, table in enumerate(camelot_tables):
        path = os.path.join(output_dir, f"camelot_table_{i+1}.csv")
        table.df.to_csv(path, index=False)
        print(f"[Camelot] Saved table {i+1} to {path}")

    # Save pdfplumber results
    for table in pdfplumber_tables:
        path = os.path.join(output_dir, 
               f"pdfplumber_page{table['page']}_table{table['table_index']+1}.csv")
        table['dataframe'].to_csv(path, index=False)
        print(f"[pdfplumber] Saved page {table['page']} table {table['table_index']+1} to {path}")

if __name__ == "__main__":
    PDF_PATH = "data/raw_pdfs/pubtables_paper.pdf"
    OUTPUT_DIR = "data/extracted_tables"

    print("="*50)
    print("TABLE EXTRACTION PIPELINE - BASELINE")
    print("="*50)

    # Extract with both tools
    camelot_tables = extract_with_camelot(PDF_PATH)
    pdfplumber_tables = extract_with_pdfplumber(PDF_PATH)

    # Save results
    save_results(camelot_tables, pdfplumber_tables, OUTPUT_DIR)

    print("\n" + "="*50)
    print(f"DONE - Camelot: {len(camelot_tables)} tables, pdfplumber: {len(pdfplumber_tables)} tables")
    print("="*50)
