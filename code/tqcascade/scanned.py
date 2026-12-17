"""Scanned-document benchmark: real OCR damage against known ground truth.

The synthetic benchmark injects damage directly into a table. That is fine for
structural faults, but it cannot tell us how the framework behaves on a scan, where
the damage is produced by an actual OCR engine rather than chosen by us.

This module closes that gap without giving up measurability:

    clean table (ground truth)
        -> rendered as a page image (ruled or borderless)
        -> degraded like a scan (rotation, blur, noise, JPEG artefacts)
        -> read back with Tesseract
        -> reconstructed into a grid

Whatever comes out of that last step is a genuine OCR extraction, with all the damage
a real pipeline produces — and we still hold the original table, so TEDS is defined.

Two reconstruction strategies are provided, and they play the same role here that
Camelot and pdfplumber play on born-digital pages: independent views of the same
content, which the Candidate Score then chooses between.
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from .metrics import candidate_score_for, clean_table_text_only, score_table

Table = list[list[str]]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


#: Fraction of the figure width that matplotlib's default subplot gives to the axes.
_AXES_FRACTION = 0.775
#: Breathing room added to a column whose text would not otherwise fit, in inches.
_COLUMN_SLACK_INCHES = 0.2


def _draw_table(
    table: Table, ruled: bool, column_inches: list[float] | None = None, fontsize: float = 13
):
    """Lay the table out on a fresh figure. Returns (figure, matplotlib table)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(table)
    columns = max(len(r) for r in table)
    height = min(22, max(2.6, rows * 0.62))
    if column_inches is None:
        width = min(20, max(9.0, columns * 2.1))
        col_widths = None
    else:
        axes_inches = sum(column_inches)
        width = axes_inches / _AXES_FRACTION
        col_widths = [c / axes_inches for c in column_inches]

    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")

    padded = [list(r) + [""] * (columns - len(r)) for r in table]
    mpl_table = ax.table(
        cellText=padded[1:] if rows > 1 else padded,
        colLabels=padded[0] if rows > 1 else None,
        colWidths=col_widths,
        cellLoc="left",
        loc="center",
    )
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(fontsize)
    mpl_table.scale(1, 1.7)

    for cell in mpl_table.get_celld().values():
        cell.set_text_props(color="black")
        if ruled:
            cell.set_linewidth(0.8)
            cell.set_edgecolor("black")
        else:
            cell.set_linewidth(0)
    fig.canvas.draw()
    return fig, mpl_table


def overflowing_cells(fig, mpl_table, tolerance_px: float = 1.0) -> list[str]:
    """Texts that do not fit inside their own cell.

    A label wider than its cell is cut at the border or printed over its neighbour.
    Either way the page no longer shows the ground truth, and no repair method can
    recover characters that were never printed.
    """
    renderer = fig.canvas.get_renderer()
    overflow = []
    for cell in mpl_table.get_celld().values():
        text = cell.get_text()
        if not text.get_text().strip():
            continue
        text_box = text.get_window_extent(renderer)
        cell_box = cell.get_window_extent(renderer)
        if text_box.x0 < cell_box.x0 - tolerance_px or text_box.x1 > cell_box.x1 + tolerance_px:
            overflow.append(text.get_text())
    return overflow


def _fitted_column_inches(fig, mpl_table, columns: int) -> list[float]:
    """Column widths in inches: the equal share, widened wherever the text needs more."""
    renderer = fig.canvas.get_renderer()
    axes_inches = fig.get_figwidth() * _AXES_FRACTION
    equal_share = axes_inches / columns
    required = [0.0] * columns
    for (_, col), cell in mpl_table.get_celld().items():
        required[col] = max(required[col], cell.get_required_width(renderer) * axes_inches)
    return [max(equal_share, need + _COLUMN_SLACK_INCHES) for need in required]


def render_table_png(
    table: Table,
    out_path: Path,
    ruled: bool = True,
    dpi: int = 260,
    fit_columns: bool = True,
    fontsize: float = 13,
) -> Path:
    """Draw a table as a page image using matplotlib.

    Resolution and font size matter more than they look: at 150 dpi with 9pt text
    Tesseract's character error rate is high enough to swamp the experiment. 260 dpi
    is in the range a real office scanner produces for A4 text.

    `fit_columns` widens any column whose text does not fit. The first version of the
    scanned corpus used equal column widths. 82 of its 180 row labels ran past their cell
    (29 of them far enough to lose characters) and 40 of its 150 header cells were printed
    over their neighbours, all before OCR ever saw the page. `fit_columns=False` reproduces
    that layout.
    """
    import matplotlib.pyplot as plt

    columns = max(len(r) for r in table)
    fig, mpl_table = _draw_table(table, ruled, fontsize=fontsize)
    if fit_columns:
        for _ in range(3):
            if not overflowing_cells(fig, mpl_table):
                break
            column_inches = _fitted_column_inches(fig, mpl_table, columns)
            plt.close(fig)
            fig, mpl_table = _draw_table(table, ruled, column_inches, fontsize=fontsize)
        remaining = overflowing_cells(fig, mpl_table)
        if remaining:
            plt.close(fig)
            raise RuntimeError(f"Text still overflows its cell after fitting: {remaining[:3]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def count_overflowing_cells(
    table: Table, ruled: bool = True, fit_columns: bool = True, fontsize: float = 13
) -> int:
    """How many cells of this table would not fit when rendered. Used to audit a corpus."""
    import matplotlib.pyplot as plt

    columns = max(len(r) for r in table)
    fig, mpl_table = _draw_table(table, ruled, fontsize=fontsize)
    if fit_columns and overflowing_cells(fig, mpl_table):
        column_inches = _fitted_column_inches(fig, mpl_table, columns)
        plt.close(fig)
        fig, mpl_table = _draw_table(table, ruled, column_inches, fontsize=fontsize)
    count = len(overflowing_cells(fig, mpl_table))
    plt.close(fig)
    return count


def preprocess_for_ocr(path: Path, out_path: Path) -> Path:
    """Remove ruling lines and binarize before OCR.

    Tesseract reads long vertical rules as `|` and `[` glyphs, which corrupts the
    first column of every row. Stripping the rules with morphological opening is
    standard practice in OCR table pipelines and is what makes ruled scans usable.
    """
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return path

    binary = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )

    height, width = binary.shape
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 25), 1)),
    )
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, height // 18))),
    )
    rules = cv2.dilate(
        cv2.bitwise_or(horizontal, vertical),
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    cleaned = cv2.bitwise_and(binary, cv2.bitwise_not(rules))
    # Back to black-on-white, which is what Tesseract expects.
    result = cv2.bitwise_not(cleaned)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), result)
    return out_path


def degrade_scan(path: Path, out_path: Path, rng: random.Random, severity: str = "light") -> Path:
    """Make a clean render look like it came off a scanner."""
    from PIL import Image, ImageFilter

    settings = {
        "light": {"angle": 0.35, "blur": 0.5, "noise": 7, "quality": 72},
        "moderate": {"angle": 0.8, "blur": 0.8, "noise": 14, "quality": 55},
        "heavy": {"angle": 1.4, "blur": 1.15, "noise": 22, "quality": 38},
    }[severity]

    image = Image.open(path).convert("L")
    image = image.rotate(
        rng.uniform(-settings["angle"], settings["angle"]),
        resample=Image.BICUBIC,
        expand=True,
        fillcolor=255,
    )
    image = image.filter(ImageFilter.GaussianBlur(settings["blur"]))

    pixels = image.load()
    width, height = image.size
    amplitude = settings["noise"]
    # Sparse speckle rather than per-pixel noise: faster and closer to real scans.
    for _ in range((width * height) // 60):
        x = rng.randrange(width)
        y = rng.randrange(height)
        value = pixels[x, y] + rng.randint(-amplitude, amplitude)
        pixels[x, y] = max(0, min(255, value))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("L").save(out_path, quality=settings["quality"])
    return out_path


# ---------------------------------------------------------------------------
# OCR reconstruction
# ---------------------------------------------------------------------------


def ocr_words(path: Path) -> list[dict]:
    """Run Tesseract and return word boxes."""
    import pytesseract
    from PIL import Image

    data = pytesseract.image_to_data(
        Image.open(path),
        config="--oem 3 --psm 6 -c preserve_interword_spaces=1",
        output_type=pytesseract.Output.DICT,
    )
    words = []
    for i in range(len(data["text"])):
        text = (data["text"][i] or "").strip()
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            confidence = -1.0
        if text and confidence > 30:
            words.append(
                {
                    "text": text,
                    "left": data["left"][i],
                    "top": data["top"][i],
                    "width": data["width"][i],
                    "height": data["height"][i],
                }
            )
    return words


def words_to_rows(words: list[dict], tolerance_ratio: float = 0.6) -> list[list[dict]]:
    """Group words into visual lines by vertical position."""
    if not words:
        return []
    heights = sorted(w["height"] for w in words)
    median_height = heights[len(heights) // 2] or 10
    tolerance = median_height * tolerance_ratio

    rows: list[list[dict]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["left"])):
        centre = word["top"] + word["height"] / 2
        for row in rows:
            row_centre = sum(w["top"] + w["height"] / 2 for w in row) / len(row)
            if abs(centre - row_centre) <= tolerance:
                row.append(word)
                break
        else:
            rows.append([word])
    for row in rows:
        row.sort(key=lambda w: w["left"])
    rows.sort(key=lambda r: min(w["top"] for w in r))
    return rows


def ocr_table_by_coordinates(path: Path) -> Table:
    """Reconstruct a grid by clustering word x-positions into columns.

    This is the analogue of a lattice extractor: it uses geometry, and it recovers
    column structure that whitespace splitting loses when a cell is empty.
    """
    words = ocr_words(path)
    rows = words_to_rows(words)
    if not rows:
        return []

    # Column anchors from the left edges of every word on the page.
    lefts = sorted(w["left"] for w in words)
    if not lefts:
        return []
    widths = sorted(w["width"] for w in words)
    median_width = widths[len(widths) // 2] or 20
    gap = max(median_width * 0.9, 18)

    anchors: list[float] = []
    for left in lefts:
        if not anchors or left - anchors[-1] > gap:
            anchors.append(left)
    if not anchors:
        return []

    table: Table = []
    for row in rows:
        cells = [""] * len(anchors)
        for word in row:
            index = min(
                range(len(anchors)), key=lambda i: abs(anchors[i] - word["left"])
            )
            cells[index] = (cells[index] + " " + word["text"]).strip()
        table.append(cells)
    return table


def ocr_table_by_whitespace(path: Path) -> Table:
    """Reconstruct a grid by splitting OCR text lines on runs of spaces.

    The analogue of a stream extractor: simple, and it fails in the ways stream
    extraction fails, which is exactly why it is useful as a second opinion.
    """
    import pytesseract
    from PIL import Image
    import re

    text = pytesseract.image_to_string(
        Image.open(path), config="--oem 3 --psm 6 -c preserve_interword_spaces=1"
    )
    table: Table = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        cells = [c.strip() for c in re.split(r"\s{2,}", line.strip()) if c.strip()]
        if len(cells) >= 2:
            table.append(cells)
    if not table:
        return []
    width = max(len(r) for r in table)
    return [r + [""] * (width - len(r)) for r in table]


# ---------------------------------------------------------------------------
# Benchmark construction
# ---------------------------------------------------------------------------


OCR_METHODS = {
    "ocr_coordinates": ocr_table_by_coordinates,
    "ocr_whitespace": ocr_table_by_whitespace,
}


def build_scanned_item(
    ground_truth: Table,
    item_id: str,
    work_dir: Path,
    rng: random.Random,
    ruled: bool,
    severity: str,
    fit_columns: bool = True,
    dpi: int = 260,
    fontsize: float = 13,
) -> dict:
    """Render, degrade, OCR, and score one table."""
    clean_png = work_dir / f"{item_id}_clean.png"
    scan_png = work_dir / f"{item_id}_scan.jpg"
    prepped_png = work_dir / f"{item_id}_prepped.png"
    render_table_png(
        ground_truth, clean_png, ruled=ruled, dpi=dpi, fit_columns=fit_columns, fontsize=fontsize
    )
    degrade_scan(clean_png, scan_png, rng, severity=severity)
    ocr_input = preprocess_for_ocr(scan_png, prepped_png)

    candidates = []
    for method, reader in OCR_METHODS.items():
        try:
            table = clean_table_text_only(reader(ocr_input))
        except Exception as error:  # OCR must never kill the run
            print(f"    {method} failed on {item_id}: {error}")
            continue
        if not table or len(table) < 2:
            continue
        scores = score_table(table)
        candidates.append(
            {
                "method": method,
                "table_index": 1,
                **scores,
                "candidate_score": candidate_score_for(scores, "ocr_tesseract"),
                "table": table,
            }
        )

    return {
        "item_id": item_id,
        "ground_truth": ground_truth,
        "candidates": candidates,
        "scan_image": str(scan_png),
        "ruled": ruled,
        "severity": severity,
        "overflowing_cells": count_overflowing_cells(ground_truth, ruled, fit_columns, fontsize),
        "dpi": dpi,
        "fontsize": fontsize,
    }


def rebuild_scanned_benchmark(
    source_items: list[dict],
    seed: int = 909,
    work_dir: Path | None = None,
    dpi: int = 260,
    fontsize: float = 13,
) -> list[dict]:
    """Re-render an existing scanned corpus from its own ground-truth tables.

    The tables, their ruled/borderless flag and their scan quality are kept exactly as
    they were, so a change in the results can only come from the rendering. Each scan
    gets its own degradation stream: in the first corpus the table generator and the
    degradation shared one generator, so a different image size would have changed
    every table that followed.
    """
    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="tqcascade_scan_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for index, source in enumerate(source_items, start=1):
        item = build_scanned_item(
            source["ground_truth"],
            item_id=source["item_id"],
            work_dir=work_dir,
            rng=random.Random(f"{seed}:{source['item_id']}"),
            ruled=source["ruled"],
            severity=source["severity"],
            dpi=dpi,
            fontsize=fontsize,
        )
        item["style"] = source.get("style", "")
        items.append(item)
        print(
            f"  [{index}/{len(source_items)}] {item['item_id']} "
            f"({'ruled' if item['ruled'] else 'borderless'}, {item['severity']}): "
            f"{len(item['candidates'])} candidate(s), "
            f"{item['overflowing_cells']} overflowing cell(s)",
            flush=True,
        )
    return items


def build_scanned_benchmark(
    size: int = 30, seed: int = 909, work_dir: Path | None = None
) -> list[dict]:
    """Generate a scanned benchmark spanning ruled/borderless and three scan qualities."""
    from . import benchmark as bm

    rng = random.Random(seed)
    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="tqcascade_scan_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    styles = list(bm.TABLE_STYLES)
    severities = ["light", "moderate", "heavy"]

    items = []
    for index in range(size):
        style = styles[index % len(styles)]
        ground_truth = bm.TABLE_STYLES[style](rng, rows=6)
        item = build_scanned_item(
            ground_truth,
            item_id=f"scan_{style}_{index:03d}",
            work_dir=work_dir,
            rng=rng,
            ruled=(index % 2 == 0),
            # index//3 rather than index%3: styles already cycle on index%3, so using
            # the same modulus would tie every style to one scan quality.
            severity=severities[(index // 3) % len(severities)],
        )
        item["style"] = style
        items.append(item)
        print(
            f"  [{index + 1}/{size}] {item['item_id']} "
            f"({'ruled' if item['ruled'] else 'borderless'}, {item['severity']}): "
            f"{len(item['candidates'])} candidate(s)",
            flush=True,
        )
    return items
