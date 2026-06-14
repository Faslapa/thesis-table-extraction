import urllib.request
import os
import time

os.makedirs("data/raw_pdfs/corporate", exist_ok=True)
os.makedirs("data/raw_pdfs/general", exist_ok=True)

corporate = [
    ("https://arxiv.org/pdf/2105.07623", "corp_business_doc.pdf"),
    ("https://arxiv.org/pdf/2110.03215", "corp_annual_report.pdf"),
    ("https://arxiv.org/pdf/2203.02378", "corp_table_mining.pdf"),
    ("https://arxiv.org/pdf/2109.02492", "corp_form_extract.pdf"),
    ("https://arxiv.org/pdf/2111.07543", "corp_invoice.pdf"),
    ("https://arxiv.org/pdf/2206.08358", "corp_document_table.pdf"),
    ("https://arxiv.org/pdf/2204.01691", "corp_financial_doc.pdf"),
    ("https://arxiv.org/pdf/2112.08871", "corp_report_parse.pdf"),
    ("https://arxiv.org/pdf/2010.16027", "corp_doc_layout.pdf"),
    ("https://arxiv.org/pdf/2201.05966", "corp_table_extract.pdf"),
]

general = [
    ("https://arxiv.org/pdf/2104.01291", "gen_table_survey.pdf"),
    ("https://arxiv.org/pdf/2110.07919", "gen_doc_parse.pdf"),
    ("https://arxiv.org/pdf/2203.09912", "gen_mixed_tables.pdf"),
    ("https://arxiv.org/pdf/2111.02358", "gen_structure_rec.pdf"),
    ("https://arxiv.org/pdf/2106.11539", "gen_table_detect.pdf"),
    ("https://arxiv.org/pdf/2009.07962", "gen_pdf_extract.pdf"),
    ("https://arxiv.org/pdf/2010.01558", "gen_document_ia.pdf"),
    ("https://arxiv.org/pdf/2204.08408", "gen_layout_parse.pdf"),
    ("https://arxiv.org/pdf/2112.04139", "gen_table_bench.pdf"),
    ("https://arxiv.org/pdf/2205.01351", "gen_ocr_tables.pdf"),
]

for url, filename in corporate:
    path = f"data/raw_pdfs/corporate/{filename}"
    if not os.path.exists(path):
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Done: {filename}")
            time.sleep(3)
        except Exception as e:
            print(f"Failed {filename}: {e}")
    else:
        print(f"Already exists: {filename}")

for url, filename in general:
    path = f"data/raw_pdfs/general/{filename}"
    if not os.path.exists(path):
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Done: {filename}")
            time.sleep(3)
        except Exception as e:
            print(f"Failed {filename}: {e}")
    else:
        print(f"Already exists: {filename}")

print("\nFinished. Dataset collection complete.")
