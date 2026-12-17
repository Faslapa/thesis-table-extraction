"""Correction backends for each tier of the cascade.

Every backend implements the same interface — take a damaged table, return a
`CorrectionOutcome` — so the cascade orchestrator is agnostic to whether a repair came
from a regular expression or a 14-billion-parameter model.

The rule tier here is deliberately *generic*. The earlier prototype hard-coded column
names from one Australian minerals report, which cannot be claimed as a contribution.
These rules key on structure alone: header depth, collapsed rows, blank columns.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .metrics import detect_header_depth, normalize_table

Table = list[list[str]]


@dataclass
class CorrectionOutcome:
    table: Table | None
    notes: list[str] = field(default_factory=list)
    error: str = ""
    latency_seconds: float = 0.0
    backend: str = ""
    raw_response: str = ""

    @property
    def succeeded(self) -> bool:
        return self.table is not None and not self.error


# ---------------------------------------------------------------------------
# Tier 1: deterministic rule-based repair
# ---------------------------------------------------------------------------


def _pad(rows, width: int) -> Table:
    out: Table = []
    for row in rows:
        padded = [str(cell).strip() for cell in row]
        padded.extend([""] * (width - len(padded)))
        out.append(padded[:width])
    return out


def merge_multirow_header(rows) -> tuple[Table, list[str]]:
    """Collapse a multi-row header into a single row without touching the body.

    Spanning group labels (a year that covers two measure columns) are forward-filled
    across the columns they span before the rows are joined.
    """
    if len(rows) < 3:
        return rows, []

    width = max((len(r) for r in rows), default=0)
    grid = _pad(rows, width)
    depth = detect_header_depth(grid)
    if depth < 2:
        return rows, []

    header_rows = grid[:depth]
    body = grid[depth:]

    # Forward-fill only rows that actually look like spanning group headers, i.e.
    # rows with gaps where a later header row supplies the detail.
    filled_rows: Table = []
    for index, header_row in enumerate(header_rows):
        blanks = sum(1 for c in header_row if not c)
        is_sparse_group_row = index < depth - 1 and 0 < blanks < width
        if not is_sparse_group_row:
            filled_rows.append(list(header_row))
            continue
        filled = []
        last = ""
        for cell in header_row:
            if cell:
                last = cell
            filled.append(last)
        filled_rows.append(filled)

    merged = []
    for column in range(width):
        parts: list[str] = []
        for header_row in filled_rows:
            value = header_row[column].strip()
            if value and value not in parts:
                parts.append(value)
        merged.append(" ".join(parts))

    return [merged, *body], [f"Merged {depth}-row header into a single header row."]


_VALUE_PATTERN = re.compile(r"-?\$?[\d][\d,]*(?:\.\d+)?%?|—|–|-\B|N/?A", re.IGNORECASE)


def split_collapsed_rows(rows) -> tuple[Table, list[str]]:
    """Rebuild rows whose cells were flattened into a single first cell.

    Stream-style extractors frequently emit `"Region A 1,200 1,340 1,410"` in column 0
    with the rest of the row blank. When the number of trailing values matches the
    table width, the split is unambiguous and safe.
    """
    width = max((len(r) for r in rows), default=0)
    if width < 3:
        return rows, []

    grid = _pad(rows, width)
    repaired: Table = []
    fixed = 0

    for row in grid:
        non_empty = [(i, c) for i, c in enumerate(row) if c]
        if len(non_empty) != 1 or non_empty[0][0] != 0:
            repaired.append(row)
            continue

        text = non_empty[0][1]
        matches = list(_VALUE_PATTERN.finditer(text))
        if len(matches) != width - 1:
            repaired.append(row)
            continue

        label = text[: matches[0].start()].strip()
        values = [m.group(0).strip() for m in matches]
        if not label:
            repaired.append(row)
            continue

        repaired.append([label, *values])
        fixed += 1

    if not fixed:
        return rows, []
    return repaired, [f"Split {fixed} collapsed row(s) back into {width} columns."]


def drop_blank_columns(rows) -> tuple[Table, list[str]]:
    """Remove columns that are empty everywhere, including in the header."""
    width = max((len(r) for r in rows), default=0)
    if width < 2:
        return rows, []
    grid = _pad(rows, width)

    keep = [c for c in range(width) if any(row[c].strip() for row in grid)]
    if len(keep) == width:
        return rows, []
    if len(keep) < 2:
        return rows, []

    dropped = [str(c + 1) for c in range(width) if c not in keep]
    return [[row[c] for c in keep] for row in grid], [
        f"Dropped fully blank column(s): {', '.join(dropped)}."
    ]


def drop_duplicate_blank_header_columns(rows) -> tuple[Table, list[str]]:
    """Remove a column that repeats its neighbour's header and has no body data."""
    if len(rows) < 2:
        return rows, []
    width = max((len(r) for r in rows), default=0)
    grid = _pad(rows, width)

    header = grid[0]
    drop: list[int] = []
    for column in range(1, width):
        if not header[column] or header[column] != header[column - 1]:
            continue
        body_empty = all(not row[column].strip() for row in grid[1:])
        neighbour_has_data = any(row[column - 1].strip() for row in grid[1:])
        if body_empty and neighbour_has_data:
            drop.append(column)

    if not drop:
        return rows, []
    drop_set = set(drop)
    kept = [[c for i, c in enumerate(row) if i not in drop_set] for row in grid]
    return kept, [
        f"Removed duplicated blank header column(s): {', '.join(str(c + 1) for c in drop)}."
    ]


def drop_blank_rows(rows) -> tuple[Table, list[str]]:
    kept = [row for row in rows if any(str(c).strip() for c in row)]
    removed = len(rows) - len(kept)
    if not removed:
        return rows, []
    return kept, [f"Dropped {removed} fully blank row(s)."]


def strip_prose_rows(rows) -> tuple[Table, list[str]]:
    """Drop trailing single-cell prose lines (footnotes, source notes, captions)."""
    width = max((len(r) for r in rows), default=0)
    if width < 2 or len(rows) < 3:
        return rows, []
    grid = _pad(rows, width)

    end = len(grid)
    removed = 0
    while end > 2:
        row = grid[end - 1]
        non_empty = [c for c in row if c]
        if len(non_empty) != 1:
            break
        text = non_empty[0]
        numbers = len(re.findall(r"\d+", text))
        if len(text) > 60 and numbers < 3:
            end -= 1
            removed += 1
            continue
        break

    if not removed:
        return rows, []
    return grid[:end], [f"Removed {removed} trailing prose/footnote row(s)."]


RULE_PIPELINE = (
    drop_blank_rows,
    drop_blank_columns,
    drop_duplicate_blank_header_columns,
    split_collapsed_rows,
    merge_multirow_header,
    strip_prose_rows,
)


class RuleCorrector:
    """Deterministic structural repair. Free, fast, and cannot invent a value."""

    name = "rule_based"

    def correct(self, table, context: dict | None = None) -> CorrectionOutcome:
        started = time.perf_counter()
        rows = normalize_table(table)
        notes: list[str] = []
        for rule in RULE_PIPELINE:
            try:
                rows, rule_notes = rule(rows)
            except Exception as error:  # a broken rule must never kill the pipeline
                notes.append(f"Rule {rule.__name__} failed: {error}")
                continue
            notes.extend(rule_notes)
        return CorrectionOutcome(
            table=normalize_table(rows),
            notes=notes,
            latency_seconds=round(time.perf_counter() - started, 4),
            backend=self.name,
        )


# ---------------------------------------------------------------------------
# LLM tiers
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You repair tables that were extracted imperfectly from a PDF.

You will receive the extracted table as rows of cells. Rebuild it into a correct
rectangular table.

Return ONLY a JSON object with this exact shape:
{{"columns": ["header 1", "header 2"], "rows": [["cell", "cell"]], "corrections_made": ["note"], "confidence": "high"}}

Hard rules, in priority order:
1. NEVER change, round, reformat or invent a number. Every numeric value in the input
   must appear in your output exactly as written, and you must not add numbers that
   were not in the input.
2. NEVER drop a data row. If the input has N data rows, your output has N data rows.
3. If the header is split over several rows, merge it into one header row. Do not
   shift the body when you do this.
4. If a row was flattened into one cell, split it back out so its values line up with
   the correct columns.
5. Every row must have exactly as many cells as there are columns. Use "" for a cell
   that is genuinely empty in the source.
6. Do not abbreviate, translate or reword any label. Copy text exactly.
7. Keep numbers formatted exactly as written, including thousands separators.
8. Header text belongs in "columns" only. Never repeat the original header rows
   inside "rows".
9. If you are unsure about a cell, copy the input verbatim rather than guessing.

Extracted table ({rows} rows x {columns} columns), as JSON rows:
{table_text}
"""


def table_to_prompt_text(table, max_rows: int = 60) -> str:
    """Serialize the table as JSON rows.

    An earlier version used a `|`-delimited layout with an `<empty>` marker for blank
    cells; models copied that marker straight into their output. JSON is unambiguous
    and matches the response format we ask for.
    """
    grid = normalize_table(table)[:max_rows]
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in grid)


def extract_json_object(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model output contained no JSON object.")
    return json.loads(text[start : end + 1])


def payload_to_table(payload: dict) -> tuple[Table, list[str]]:
    """Convert the model's JSON into a rectangular grid, recording every fixup."""
    columns = [str(c).strip() for c in payload.get("columns", [])]
    raw_rows = payload.get("rows", [])
    notes: list[str] = []

    if not columns:
        raise ValueError("Model output had no 'columns'.")
    if not isinstance(raw_rows, list):
        raise ValueError("Model output 'rows' was not a list.")

    grid: Table = [columns]
    for index, row in enumerate(raw_rows, start=1):
        if not isinstance(row, list):
            row = [row]
        cells = ["" if cell is None else str(cell).strip() for cell in row]
        if len(cells) < len(columns):
            notes.append(f"Row {index} padded from {len(cells)} to {len(columns)} cells.")
            cells.extend([""] * (len(columns) - len(cells)))
        elif len(cells) > len(columns):
            notes.append(f"Row {index} truncated from {len(cells)} to {len(columns)} cells.")
            cells = cells[: len(columns)]
        grid.append(cells)

    for note in payload.get("corrections_made", [])[:6]:
        notes.append(f"model: {note}")
    return grid, notes


class OllamaCorrector:
    """Local open-weights model served by Ollama. No per-call fee, data stays on host."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        url: str = "http://127.0.0.1:11434/api/generate",
        timeout: int = 300,
        name: str | None = None,
        num_ctx: int = 8192,
    ):
        self.model = model
        self.url = url
        self.timeout = timeout
        self.name = name or f"ollama:{model}"
        self.num_ctx = num_ctx

    def correct(self, table, context: dict | None = None) -> CorrectionOutcome:
        started = time.perf_counter()
        grid = normalize_table(table)
        prompt = PROMPT_TEMPLATE.format(
            rows=len(grid),
            columns=max((len(r) for r in grid), default=0),
            table_text=table_to_prompt_text(grid),
        )
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0, "num_ctx": self.num_ctx},
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            raw = data.get("response", "")
            payload = extract_json_object(raw)
            corrected, notes = payload_to_table(payload)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return CorrectionOutcome(
                None,
                error=f"{self.name} unreachable: {error}",
                latency_seconds=round(time.perf_counter() - started, 3),
                backend=self.name,
            )
        except (ValueError, json.JSONDecodeError, KeyError) as error:
            return CorrectionOutcome(
                None,
                error=f"{self.name} returned unusable output: {error}",
                latency_seconds=round(time.perf_counter() - started, 3),
                backend=self.name,
                raw_response=locals().get("raw", "")[:2000],
            )

        return CorrectionOutcome(
            table=corrected,
            notes=notes,
            latency_seconds=round(time.perf_counter() - started, 3),
            backend=self.name,
            raw_response=raw[:2000],
        )


class OpenAICorrector:
    """Frontier API model. Implemented for production use; billed per call."""

    def __init__(self, model: str = "gpt-4.1", max_output_tokens: int = 4000, name: str | None = None):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.name = name or f"openai:{model}"

    def correct(self, table, context: dict | None = None) -> CorrectionOutcome:
        started = time.perf_counter()
        grid = normalize_table(table)
        prompt = PROMPT_TEMPLATE.format(
            rows=len(grid),
            columns=max((len(r) for r in grid), default=0),
            table_text=table_to_prompt_text(grid),
        )
        try:
            from openai import OpenAI

            client = OpenAI()
            response = client.responses.create(
                model=self.model,
                input=prompt,
                max_output_tokens=self.max_output_tokens,
            )
            raw = response.output_text
            payload = extract_json_object(raw)
            corrected, notes = payload_to_table(payload)
        except Exception as error:
            return CorrectionOutcome(
                None,
                error=f"{self.name} failed: {error}",
                latency_seconds=round(time.perf_counter() - started, 3),
                backend=self.name,
            )

        return CorrectionOutcome(
            table=corrected,
            notes=notes,
            latency_seconds=round(time.perf_counter() - started, 3),
            backend=self.name,
            raw_response=raw[:2000],
        )


class OfflineCorrector:
    """Never contacts a model; pairs with a read-only cache to replay saved answers.

    It carries the same name as the real backend so cache keys line up, which is what
    lets every reported number be regenerated with no model server and no API key.
    """

    def __init__(self, name: str):
        self.name = name

    def correct(self, table, context: dict | None = None) -> CorrectionOutcome:
        return CorrectionOutcome(
            None, error=f"{self.name}: offline mode and no saved answer.", backend=self.name
        )


class NullCorrector:
    """Stands in for a tier that is configured off; always reports unavailability."""

    def __init__(self, name: str = "unavailable"):
        self.name = name

    def correct(self, table, context: dict | None = None) -> CorrectionOutcome:
        return CorrectionOutcome(None, error=f"{self.name} tier is not configured.", backend=self.name)


def ollama_available(url: str = "http://127.0.0.1:11434/api/tags", timeout: int = 3) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False
