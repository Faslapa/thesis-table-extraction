import urllib.request
import os
import time

os.makedirs("data/raw_pdfs/financial", exist_ok=True)

financial = [
    ("https://arxiv.org/pdf/2006.08097", "fin_finbert.pdf"),
    ("https://arxiv.org/pdf/2110.15659", "fin_earnings.pdf"),
    ("https://arxiv.org/pdf/2009.04202", "fin_numeval.pdf"),
    ("https://arxiv.org/pdf/2004.13639", "fin_tablefact.pdf"),
    ("https://arxiv.org/pdf/2105.01601", "fin_financial_qa.pdf"),
    ("https://arxiv.org/pdf/2207.03051", "fin_table_nlp.pdf"),
    ("https://arxiv.org/pdf/2201.02573", "fin_numeric.pdf"),
    ("https://arxiv.org/pdf/2111.02358", "fin_structure.pdf"),
    ("https://arxiv.org/pdf/2203.07506", "fin_reports.pdf"),
    ("https://arxiv.org/pdf/2204.00498", "fin_extraction.pdf"),
]

for url, filename in financial:
    path = f"data/raw_pdfs/financial/{filename}"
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

print("\nFinished. Files in data/raw_pdfs/financial/")
