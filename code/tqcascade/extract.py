"""Multi-strategy table extraction from real PDFs.

The framework's inputs are candidate tables from several independent extractors. That
plurality is not incidental — it is what makes both the Candidate Score selection and
the disagreement signal possible.

Strategies:
    pdfplumber_lines    ruling-line driven, the analogue of Camelot Lattice
    pdfplumber_text     whitespace driven, the analogue of Camelot Stream
    camelot_lattice     ruling-line detection via OpenCV
    camelot_stream      whitespace clustering

Camelot is optional. When it is missing or fails on a page, the pdfplumber strategies
alone still give two independent views, so disagreement detection keeps working.
"""

from __future__ import annotations

from pathlib import Path

from .metrics import (
    candidate_score_for,
    clean_table_text_only,
    normalize_table,
    score_table,
)

PDFPLUMBER_STRATEGIES = {
    "pdfplumber_lines": {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
    },
    "pdfplumber_text": {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
    },
}

FORM_KEYWORDS = (
    "invoice", "receipt", "tax", "vat", "bill", "amount", "total", "subtotal",
    "address", "phone", "email", "customer", "supplier", "payment",
)


def text_has_form_signal(text: str) -> bool:
    lowered = text.lower()
    keyword_hits = sum(1 for keyword in FORM_KEYWORDS if keyword in lowered)
    return keyword_hits >= 2 or text.count(":") >= 3


def profile_pages(pdf_path: Path, max_pages: int | None = None) -> list[dict]:
    """One row per page describing whether it is worth processing."""
    import pdfplumber

    profile = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for page_number, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            has_word_table = "table" in text.lower()
            form_signal = text_has_form_signal(text)
            likely_scanned = len(text.strip()) < 25 and not tables
            profile.append(
                {
                    "page": page_number,
                    "text_characters": len(text),
                    "pdfplumber_tables": len(tables),
                    "has_word_table": has_word_table,
                    "has_form_signal": form_signal,
                    "likely_scanned": likely_scanned,
                    "candidate_page": bool(tables) or has_word_table or form_signal,
                }
            )
    return profile


def _pdfplumber_candidates(pdf_path: Path, page_number: int) -> list[dict]:
    import pdfplumber

    candidates = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[page_number - 1]
        for method, settings in PDFPLUMBER_STRATEGIES.items():
            try:
                tables = page.extract_tables(table_settings=settings) or []
            except Exception as error:
                print(f"    {method} failed on page {page_number}: {error}")
                continue
            for index, table in enumerate(tables, start=1):
                if not table:
                    continue
                candidates.append(
                    {"method": method, "table_index": index, "table": normalize_table(table)}
                )
    return candidates


def _camelot_candidates(pdf_path: Path, page_number: int) -> list[dict]:
    try:
        import camelot
    except Exception:
        return []

    candidates = []
    for flavor in ("lattice", "stream"):
        method = f"camelot_{flavor}"
        try:
            tables = camelot.read_pdf(
                str(pdf_path), pages=str(page_number), flavor=flavor, suppress_stdout=True
            )
        except Exception as error:
            print(f"    {method} failed on page {page_number}: {error}")
            continue
        for index, table in enumerate(tables, start=1):
            try:
                grid = normalize_table(table.df.values.tolist())
            except Exception:
                continue
            if grid:
                candidates.append({"method": method, "table_index": index, "table": grid})
    return candidates


def extract_candidates(
    pdf_path: Path, page_number: int, use_camelot: bool = True
) -> list[dict]:
    """All candidate tables for one page, scored and ready for the router."""
    raw = _pdfplumber_candidates(pdf_path, page_number)
    if use_camelot:
        raw.extend(_camelot_candidates(pdf_path, page_number))

    candidates = []
    for entry in raw:
        table = clean_table_text_only(entry["table"])
        if not table or len(table) < 2:
            continue
        scores = score_table(table)
        candidates.append(
            {
                "page": page_number,
                "method": entry["method"],
                "table_index": entry["table_index"],
                **scores,
                "candidate_score": candidate_score_for(scores, entry["method"]),
                "table": table,
            }
        )
    return candidates
