"""Synthetic corruption benchmark.

Evaluating a *post-processing* framework needs pairs of (damaged table, correct table).
Public table datasets give clean tables and page images, not the specific breakages that
pdfplumber, Camelot Stream or Tesseract produce. So we generate clean tables with known
ground truth and inject the failure modes the thesis actually claims to repair.

Every fault here is one the memo names as a real extraction failure:

    split_header       multi-row header left unmerged
    collapsed_rows     a whole row flattened into its first cell (Stream behaviour)
    column_shift       body cells displaced right, breaking alignment
    dropped_cells      missing cells
    ocr_noise          character confusions on a scanned page
    blank_column       spurious empty column duplicated from the header
    footnote_row       prose captured as a table row
    merged_columns     two columns joined into one

The ground truth is always the clean, single-header-row, rectangular table. This is what
makes TEDS/GriTS measurable and therefore what makes the routing claims testable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

Table = list[list[str]]

REGIONS = [
    "Western Province", "Central Province", "Southern Province", "Northern Province",
    "Eastern Province", "North Western", "North Central", "Uva Province",
    "Sabaragamuwa", "Colombo District", "Gampaha District", "Kandy District",
    "Galle District", "Matara District", "Jaffna District",
]

CATEGORIES = [
    "Tea exports", "Rubber exports", "Coconut products", "Textiles and garments",
    "Gems and jewellery", "Machinery", "Petroleum products", "Food and beverages",
    "Chemical products", "Transport equipment", "Base metals", "Plastic articles",
]

MEASURES = ["Production (000 tonnes)", "Value of sales ($ million)"]


@dataclass
class BenchmarkItem:
    item_id: str
    ground_truth: Table
    damaged: Table
    faults: list[str] = field(default_factory=list)
    severity: str = "clean"
    style: str = "year_series"

    def as_record(self) -> dict:
        return {
            "item_id": self.item_id,
            "style": self.style,
            "severity": self.severity,
            "faults": "; ".join(self.faults) or "(none)",
            "gt_rows": len(self.ground_truth),
            "gt_columns": max((len(r) for r in self.ground_truth), default=0),
        }


# ---------------------------------------------------------------------------
# Clean table generation
# ---------------------------------------------------------------------------


def _money(rng: random.Random, scale: int = 1000) -> str:
    value = rng.randint(scale // 10, scale * 9)
    return f"{value:,}"


def _decimal(rng: random.Random) -> str:
    return f"{rng.uniform(0.4, 98.6):.1f}"


def make_year_series(rng: random.Random, rows: int = 9, years: int = 4) -> Table:
    start = rng.choice([2018, 2019, 2020, 2021])
    header = ["Category"] + [f"{start + i}-{str(start + i + 1)[2:]}" for i in range(years)]
    body = []
    for label in rng.sample(CATEGORIES, k=min(rows, len(CATEGORIES))):
        body.append([label] + [_money(rng) for _ in range(years)])
    return [header, *body]


def make_grouped_measures(rng: random.Random, rows: int = 7, years: int = 2) -> Table:
    """The layout that produces genuine multi-row headers in real reports."""
    start = rng.choice([2020, 2021, 2022])
    header = ["Region", "Sector"]
    for i in range(years):
        year = f"{start + i}-{str(start + i + 1)[2:]}"
        for measure in MEASURES:
            header.append(f"{year} {measure}")
    body = []
    for label in rng.sample(REGIONS, k=min(rows, len(REGIONS))):
        row = [label, rng.choice(["Mining", "Quarrying", "Processing"])]
        for _ in range(years):
            row.append(_decimal(rng))
            row.append(_money(rng))
        body.append(row)
    return [header, *body]


def make_summary_table(rng: random.Random, rows: int = 8) -> Table:
    header = ["Indicator", "Number", "Percentage", "Change"]
    body = []
    for label in rng.sample(REGIONS + CATEGORIES, k=rows):
        body.append(
            [
                label,
                _money(rng),
                f"{rng.uniform(0.5, 60):.1f}%",
                f"{rng.choice(['+', '-'])}{rng.uniform(0.1, 25):.1f}",
            ]
        )
    return [header, *body]


TABLE_STYLES = {
    "year_series": make_year_series,
    "grouped_measures": make_grouped_measures,
    "summary": make_summary_table,
}


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


def _copy(table: Table) -> Table:
    return [list(row) for row in table]


def fault_split_header(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    """Undo a merged header: `2021-22 Production` becomes two stacked header rows."""
    header = table[0]
    parts = [cell.split(" ", 1) for cell in header]
    if not any(len(p) == 2 for p in parts):
        return None

    top: list[str] = []
    bottom: list[str] = []
    previous_group = None
    for part in parts:
        if len(part) == 2:
            group, detail = part
            # A spanning group label is printed once, over its first column only.
            top.append("" if group == previous_group else group)
            bottom.append(detail)
            previous_group = group
        else:
            top.append(part[0])
            bottom.append("")
            previous_group = None

    return [top, bottom, *_copy(table[1:])], "split_header"


def fault_collapsed_rows(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    """Flatten whole rows into their first cell, as stream extraction often does."""
    body_indexes = list(range(1, len(table)))
    if len(body_indexes) < 2:
        return None
    count = max(1, len(body_indexes) // 3)
    targets = set(rng.sample(body_indexes, k=count))

    out: Table = []
    for index, row in enumerate(table):
        if index in targets:
            joined = " ".join(str(c) for c in row if str(c).strip())
            out.append([joined] + [""] * (len(row) - 1))
        else:
            out.append(list(row))
    return out, "collapsed_rows"


def fault_column_shift(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    """Displace body cells one column right, leaving a hole and dropping the last value."""
    body_indexes = list(range(1, len(table)))
    if len(body_indexes) < 2 or len(table[0]) < 3:
        return None
    count = max(1, len(body_indexes) // 3)
    targets = set(rng.sample(body_indexes, k=count))

    out: Table = []
    for index, row in enumerate(table):
        if index in targets:
            out.append([row[0], ""] + list(row[1:-1]))
        else:
            out.append(list(row))
    return out, "column_shift"


def fault_dropped_cells(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    out = _copy(table)
    total = sum(len(r) for r in out[1:])
    if total < 6:
        return None
    drops = max(1, int(total * rng.uniform(0.10, 0.22)))
    for _ in range(drops):
        r = rng.randrange(1, len(out))
        c = rng.randrange(0, len(out[r]))
        out[r][c] = ""
    return out, "dropped_cells"


_OCR_CONFUSIONS = {
    "0": "O", "1": "l", "5": "S", "8": "B", "6": "b", "2": "Z",
    "O": "0", "l": "1", "S": "5", "rn": "m", "m": "rn",
}


def fault_ocr_noise(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    out = _copy(table)
    changed = 0
    for r in range(len(out)):
        for c in range(len(out[r])):
            cell = str(out[r][c])
            if not cell or rng.random() > 0.22:
                continue
            chars = list(cell)
            position = rng.randrange(len(chars))
            replacement = _OCR_CONFUSIONS.get(chars[position])
            if replacement:
                chars[position] = replacement
                out[r][c] = "".join(chars)
                changed += 1
    if not changed:
        return None
    return out, "ocr_noise"


def fault_blank_column(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    if len(table[0]) < 2:
        return None
    position = rng.randrange(1, len(table[0]))
    out: Table = []
    for index, row in enumerate(table):
        new_row = list(row)
        # The header text is duplicated, the body cell is blank: exactly what a
        # spurious column split looks like after extraction.
        new_row.insert(position, row[position - 1] if index == 0 else "")
        out.append(new_row)
    return out, "blank_column"


FOOTNOTES = [
    "Note: figures are provisional and subject to revision by the statistics division.",
    "Source: Department of Census and Statistics, annual compilation of returns.",
    "1 Includes reprocessed material reported by licensed operators during the year.",
]


def fault_footnote_row(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    width = len(table[0])
    out = _copy(table)
    out.append([rng.choice(FOOTNOTES)] + [""] * (width - 1))
    return out, "footnote_row"


def fault_merged_columns(table: Table, rng: random.Random) -> tuple[Table, str] | None:
    if len(table[0]) < 4:
        return None
    position = rng.randrange(1, len(table[0]) - 1)
    out: Table = []
    for row in table:
        merged = f"{row[position]} {row[position + 1]}".strip()
        out.append([*row[:position], merged, *row[position + 2 :]])
    return out, "merged_columns"


ALL_FAULTS = [
    fault_split_header,
    fault_collapsed_rows,
    fault_column_shift,
    fault_dropped_cells,
    fault_ocr_noise,
    fault_blank_column,
    fault_footnote_row,
    fault_merged_columns,
]

#: Faults the rule tier is designed to handle deterministically.
RULE_TRACTABLE_FAULTS = {"split_header", "blank_column", "footnote_row", "collapsed_rows"}

SEVERITY_FAULT_COUNT = {"clean": 0, "light": 1, "moderate": 2, "severe": 3}


def apply_faults(
    table: Table, rng: random.Random, count: int, pool: list | None = None
) -> tuple[Table, list[str]]:
    damaged = _copy(table)
    applied: list[str] = []
    candidates = list(pool if pool is not None else ALL_FAULTS)
    rng.shuffle(candidates)

    for fault in candidates:
        if len(applied) >= count:
            break
        result = fault(damaged, rng)
        if result is None:
            continue
        damaged, name = result
        applied.append(name)
    return damaged, applied


def build_benchmark(
    size: int = 120,
    seed: int = 20260804,
    severity_mix: dict | None = None,
) -> list[BenchmarkItem]:
    """Generate a reproducible benchmark spanning clean to severely damaged tables."""
    rng = random.Random(seed)
    mix = severity_mix or {"clean": 0.25, "light": 0.30, "moderate": 0.25, "severe": 0.20}

    severities: list[str] = []
    for name, share in mix.items():
        severities.extend([name] * max(0, round(size * share)))
    while len(severities) < size:
        severities.append("light")
    severities = severities[:size]
    rng.shuffle(severities)

    styles = list(TABLE_STYLES)
    items: list[BenchmarkItem] = []
    for index, severity in enumerate(severities):
        style = styles[index % len(styles)]
        ground_truth = TABLE_STYLES[style](rng)
        damaged, faults = apply_faults(
            ground_truth, rng, SEVERITY_FAULT_COUNT[severity]
        )
        items.append(
            BenchmarkItem(
                item_id=f"{style}_{severity}_{index:04d}",
                ground_truth=ground_truth,
                damaged=damaged,
                faults=faults,
                severity=severity,
                style=style,
            )
        )
    return items


def build_single_fault_benchmark(
    fault_name: str, size: int = 40, seed: int = 7
) -> list[BenchmarkItem]:
    """Isolate one fault type — used to test the rule tier against the LLM tier."""
    by_name = {f.__name__.replace("fault_", ""): f for f in ALL_FAULTS}
    if fault_name not in by_name:
        raise ValueError(f"Unknown fault {fault_name!r}. Known: {sorted(by_name)}")

    rng = random.Random(seed)
    styles = list(TABLE_STYLES)
    items: list[BenchmarkItem] = []
    attempts = 0
    while len(items) < size and attempts < size * 20:
        attempts += 1
        # Cycle on attempts, not on accepted items: a fault that never applies to one
        # style would otherwise pin the generator to that style forever.
        style = styles[attempts % len(styles)]
        ground_truth = TABLE_STYLES[style](rng)
        result = by_name[fault_name](ground_truth, rng)
        if result is None:
            continue
        damaged, name = result
        items.append(
            BenchmarkItem(
                item_id=f"{fault_name}_{len(items):04d}",
                ground_truth=ground_truth,
                damaged=damaged,
                faults=[name],
                severity="light",
                style=style,
            )
        )
    return items
