import urllib.request
import os
import time

os.makedirs("data/raw_pdfs/government", exist_ok=True)
os.makedirs("data/raw_pdfs/academic", exist_ok=True)

government = [
    ("https://arxiv.org/pdf/2101.09545", "gov_policy_nlp.pdf"),
    ("https://arxiv.org/pdf/2005.14050", "gov_legal_bert.pdf"),
    ("https://arxiv.org/pdf/2010.12871", "gov_contracts.pdf"),
    ("https://arxiv.org/pdf/2103.06268", "gov_legislation.pdf"),
    ("https://arxiv.org/pdf/2011.08880", "gov_public_data.pdf"),
    ("https://arxiv.org/pdf/2104.08671", "gov_statistics.pdf"),
    ("https://arxiv.org/pdf/2106.00882", "gov_census.pdf"),
    ("https://arxiv.org/pdf/2109.12303", "gov_reports.pdf"),
    ("https://arxiv.org/pdf/2112.01523", "gov_budget.pdf"),
    ("https://arxiv.org/pdf/2203.11171", "gov_transparency.pdf"),
]

academic = [
    ("https://arxiv.org/pdf/2004.07344", "acad_survey_tables.pdf"),
    ("https://arxiv.org/pdf/2105.09458", "acad_document_ai.pdf"),
    ("https://arxiv.org/pdf/2006.01074", "acad_table_detection.pdf"),
    ("https://arxiv.org/pdf/2105.13297", "acad_table_structure.pdf"),
    ("https://arxiv.org/pdf/2010.07244", "acad_table_qa.pdf"),
    ("https://arxiv.org/pdf/2103.12173", "acad_doc_understanding.pdf"),
    ("https://arxiv.org/pdf/2111.15664", "acad_layout_analysis.pdf"),
    ("https://arxiv.org/pdf/2004.12815", "acad_information_extract.pdf"),
    ("https://arxiv.org/pdf/2203.01017", "acad_pdf_parsing.pdf"),
    ("https://arxiv.org/pdf/2206.01062", "acad_table_recognition.pdf"),
]

for url, filename in government:
    path = f"data/raw_pdfs/government/{filename}"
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

for url, filename in academic:
    path = f"data/raw_pdfs/academic/{filename}"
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

print("\nFinished.")
