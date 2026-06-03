import urllib.request
import os
import time

os.makedirs("data/raw_pdfs/medical", exist_ok=True)

medical = [
    ("https://arxiv.org/pdf/2004.09363", "med_clinical_nlp.pdf"),
    ("https://arxiv.org/pdf/1901.08746", "med_biobert.pdf"),
    ("https://arxiv.org/pdf/2007.15779", "med_pubmedbert.pdf"),
    ("https://arxiv.org/pdf/2103.00020", "med_clip.pdf"),
    ("https://arxiv.org/pdf/2010.09505", "med_health_nlp.pdf"),
    ("https://arxiv.org/pdf/2109.07958", "med_clinical_tables.pdf"),
    ("https://arxiv.org/pdf/2006.11287", "med_covid_data.pdf"),
    ("https://arxiv.org/pdf/2102.01375", "med_drug_tables.pdf"),
    ("https://arxiv.org/pdf/2005.12872", "med_ehr_extraction.pdf"),
    ("https://arxiv.org/pdf/2004.14974", "med_radiology.pdf"),
]

for url, filename in medical:
    path = f"data/raw_pdfs/medical/{filename}"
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

print("\nFinished. Files in data/raw_pdfs/medical/")
