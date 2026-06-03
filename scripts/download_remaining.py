import urllib.request
import os
import time

remaining = [
    ("https://arxiv.org/pdf/2105.07623", "data/raw_pdfs/corporate/corp_business_doc.pdf"),
    ("https://arxiv.org/pdf/2206.01062", "data/raw_pdfs/scientific/sci_doc_analysis.pdf"),
    ("https://arxiv.org/pdf/2009.13589", "data/raw_pdfs/scientific/sci_docparser.pdf"),
    ("https://arxiv.org/pdf/2108.02497", "data/raw_pdfs/medical/med_table_extract.pdf"),
    ("https://arxiv.org/pdf/2210.06726", "data/raw_pdfs/financial/fin_doc_table.pdf"),
    ("https://arxiv.org/pdf/2302.09419", "data/raw_pdfs/government/gov_open_data.pdf"),
    ("https://arxiv.org/pdf/2210.01365", "data/raw_pdfs/academic/acad_benchmark.pdf"),
    ("https://arxiv.org/pdf/2305.14987", "data/raw_pdfs/corporate/corp_sec_filing.pdf"),
    ("https://arxiv.org/pdf/2301.12011", "data/raw_pdfs/general/gen_multimodal.pdf"),
    ("https://arxiv.org/pdf/2304.01143", "data/raw_pdfs/general/gen_table_llm.pdf"),
]

for url, path in remaining:
    if not os.path.exists(path):
        print(f"Downloading {os.path.basename(path)}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Done: {os.path.basename(path)}")
            time.sleep(3)
        except Exception as e:
            print(f"Failed {os.path.basename(path)}: {e}")
    else:
        print(f"Already exists: {os.path.basename(path)}")

print("\nDone.")
