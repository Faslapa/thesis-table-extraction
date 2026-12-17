How to run

Setup (Python 3.11+, Tesseract 5 installed):
  pip install pdfplumber camelot-py opencv-python-headless pytesseract matplotlib pillow openai

Run from this folder.

Tests:
  python code/tests/test_tqcascade.py

Reproduce the reported results from the saved model answers (no network, no API key):
  python code/tqcascade/evaluate.py --out results/tqcascade_eval_gpt5 --size 80 --seed 20260804 --frontier-backend openai --frontier-model gpt-5 --offline
  python code/tqcascade/select_and_ablate.py --eval-dir results/tqcascade_eval_gpt5
  python code/tqcascade/threshold_cv.py --eval-dir results/tqcascade_eval_gpt5
  python code/tqcascade/evaluate_holdout.py --out results/tqcascade_holdout --size 80 --seed 20260919 --offline
  python code/tqcascade/evaluate_scanned.py --out results/tqcascade_scanned_v2 --offline

Run on your own PDF (rules only, no model needed):
  python code/tqcascade/run_pdf.py --input your.pdf --out results/my_run --no-llm

New model calls need Ollama (qwen2.5:7b) and OPENAI_API_KEY; drop --offline.

The real report used in the dissertation is not included: Earth Resources Regulator (Victoria), Annual Statistical Report FY 2023-24, resources.vic.gov.au.
