import sys
sys.path.append('src')
import pdfplumber
import os

def check_pdf_type(pdf_path):
    """More accurate check for image vs text based PDF"""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            text_pages = 0
            table_pages = 0
            
            for page in pdf.pages[:5]:
                text = page.extract_text()
                tables = page.extract_tables()
                
                if text and len(text.strip()) > 100:
                    text_pages += 1
                if tables:
                    table_pages += 1
            
            print(f"PDF: {os.path.basename(pdf_path)}")
            print(f"  Total pages: {total_pages}")
            print(f"  Pages with text: {text_pages}/5")
            print(f"  Pages with tables: {table_pages}/5")
            
            if table_pages > 0:
                print(f"  Type: TEXT-BASED (has extractable tables)")
            elif text_pages > 0:
                print(f"  Type: TEXT-BASED (has text but no tables)")
            else:
                print(f"  Type: IMAGE-BASED (needs OCR)")
            print()
    except Exception as e:
        print(f"Error: {e}")

# Check several PDFs
pdfs = [
    "data/raw_pdfs/test_table.pdf",
    "data/raw_pdfs/pubtables_paper.pdf",
    "data/raw_pdfs/government/gov_contracts.pdf",
    "data/raw_pdfs/medical/med_clinical_nlp.pdf",
]

for pdf in pdfs:
    check_pdf_type(pdf)
