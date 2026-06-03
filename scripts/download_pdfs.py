import urllib.request
import os
import time

os.makedirs("data/raw_pdfs/scientific", exist_ok=True)

scientific = [
    ("https://arxiv.org/pdf/2110.00061", "sci_pubtables.pdf"),
    ("https://arxiv.org/pdf/1706.03762", "sci_attention.pdf"),
    ("https://arxiv.org/pdf/2004.07606", "sci_tapas.pdf"),
    ("https://arxiv.org/pdf/1911.10683", "sci_tabfact.pdf"),
    ("https://arxiv.org/pdf/2005.14165", "sci_gpt3.pdf"),
    ("https://arxiv.org/pdf/2003.10555", "sci_tabnet.pdf"),
    ("https://arxiv.org/pdf/1810.04805", "sci_bert.pdf"),
    ("https://arxiv.org/pdf/2106.07447", "sci_tableformer.pdf"),
    ("https://arxiv.org/pdf/2010.02358", "sci_layoutlm.pdf"),
    ("https://arxiv.org/pdf/2009.13589", "sci_docparser.pdf"),
]

for url, filename in scientific:
    path = f"data/raw_pdfs/scientific/{filename}"
    if not os.path.exists(path):
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Done: {filename}")
            time.sleep(2)
        except Exception as e:
            print(f"Failed {filename}: {e}")
    else:
        print(f"Already exists: {filename}")

print("\nFinished. Files in data/raw_pdfs/scientific/")
