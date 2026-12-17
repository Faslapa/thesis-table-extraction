"""Post-correction validation.

Critical constraint: at runtime there is no ground truth. Every check here compares
the *model's output* against the *model's input* — the extracted table — and asks
whether the correction stayed faithful to the evidence it was given.

That asymmetry is deliberate. A repair may legitimately move cells around, merge a
split header, or re-align a row. It may not invent a number that was never on the
page, drop half the rows, or abbreviate a label into something shorter. The checks
below encode exactly that distinction.

A failed validation is not a discarded table: it is the signal that escalates the
table to the next tier of the cascade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .metrics import (
    detect_header_depth,
    is_number_like,
    normalize_cell,
    normalize_table,
    normalized_edit_distance,
)


@dataclass
class ValidationResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "validation_passed": self.passed,
            "validation_failures": "; ".join(self.failures),
            "validation_warnings": "; ".join(self.warnings),
            **{f"validation_{key}": value for key, value in self.stats.items()},
        }


@dataclass(frozen=True)
class ValidationConfig:
    #: Every source number must survive. Below this fraction the correction is rejected.
    min_numeric_retention: float = 1.0
    #: Fraction of source text that must still appear somewhere in the output.
    min_content_retention: float = 0.85
    #: "token" measures retention over words, "cell" over whole cell strings.
    #: Cell mode was the original rule and is kept for the ablation: it rejected 25 of
    #: 80 frontier-model corrections that had each *improved* the table, because
    #: splitting a fused cell destroys the original string while losing no content.
    content_retention_mode: str = "token"
    #: Output numbers absent from the source, as a fraction of all output numbers.
    max_numeric_hallucination: float = 0.0
    #: A number may also be justified by a garbled source token within this normalized
    #: edit distance, which is how a legitimate OCR fix (`l,2OO` -> `1,200`) is allowed.
    ocr_trace_distance: float = 0.34
    #: Output may not lose more than this fraction of the source's populated rows.
    max_row_loss_ratio: float = 0.10
    #: Nor gain rows: a model that re-emits the original header rows as data inflates
    #: the table while every individual check still passes.
    max_row_gain_ratio: float = 0.10
    min_columns: int = 2
    min_rows: int = 2


DEFAULT_VALIDATION = ValidationConfig()


def _numeric_key(text: str) -> str | None:
    cleaned = str(text).strip().replace(",", "").replace("%", "").lstrip("$€£")
    if not cleaned or not is_number_like(text):
        return None
    try:
        return repr(float(cleaned))
    except ValueError:
        return None


def repr_to_literal(key: str) -> str:
    """Turn the canonical float key back into a comparable display string."""
    try:
        value = float(key)
    except ValueError:
        return key
    if value.is_integer():
        return str(int(value))
    return str(value)


def _numeric_counts(table) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in normalize_table(table):
        for cell in row:
            key = _numeric_key(cell)
            if key is not None:
                counts[key] = counts.get(key, 0) + 1
    return counts


def _text_counts(table) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in normalize_table(table):
        for cell in row:
            key = normalize_cell(cell)
            if key and _numeric_key(cell) is None:
                counts[key] = counts.get(key, 0) + 1
    return counts


def _populated_rows(table) -> int:
    return sum(1 for row in normalize_table(table) if any(str(c).strip() for c in row))


def _tokenized_text(table) -> set[str]:
    """All whitespace tokens in the table, used for the softer containment check."""
    tokens: set[str] = set()
    for row in normalize_table(table):
        for cell in row:
            tokens.update(normalize_cell(cell).split())
    return tokens


def _strip_separators(text: str) -> str:
    """Drop thousands separators, currency marks and percent signs for comparison."""
    return (
        str(text)
        .strip()
        .lower()
        .replace(",", "")
        .replace("%", "")
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace(" ", "")
    )


def _number_survives_in_text(literal: str, tokens: set[str]) -> bool:
    """True when a value still appears somewhere, even fused into a larger cell.

    Merging a split header turns the cell `2021` into `2021 Prod`. The figure has not
    been altered — it has been absorbed into a label — so retention must recognise it.
    """
    bare = _strip_separators(literal)
    if not bare:
        return False
    return any(_strip_separators(token) == bare for token in tokens)


def _fuzzy_retained(needle: str, haystack: set[str], max_distance: float) -> bool:
    """True when some candidate is close enough to count as the same content."""
    if needle in haystack:
        return True
    bare_needle = _strip_separators(needle)
    for candidate in haystack:
        if _strip_separators(candidate) == bare_needle:
            return True
        if normalized_edit_distance(bare_needle, _strip_separators(candidate)) <= max_distance:
            return True
    return False


def validate_correction(
    corrected,
    source,
    config: ValidationConfig = DEFAULT_VALIDATION,
) -> ValidationResult:
    """Check a corrected table against the extracted table it was derived from."""
    failures: list[str] = []
    warnings: list[str] = []

    corrected_grid = normalize_table(corrected)
    source_grid = normalize_table(source)

    # --- structural sanity -------------------------------------------------
    if not corrected_grid:
        return ValidationResult(False, ["Correction produced an empty table."], [], {})

    corrected_cols = max((len(row) for row in corrected_grid), default=0)
    if corrected_cols < config.min_columns:
        failures.append(f"Only {corrected_cols} column(s); a table needs at least {config.min_columns}.")
    if len(corrected_grid) < config.min_rows:
        failures.append(f"Only {len(corrected_grid)} row(s); a table needs at least {config.min_rows}.")
    if len({len(row) for row in corrected_grid}) != 1:
        failures.append("Rows are not all the same width; output is not a rectangular grid.")

    # --- numeric fidelity: the values must not drift -----------------------
    source_numbers = _numeric_counts(source_grid)
    corrected_numbers = _numeric_counts(corrected_grid)
    total_source_numbers = sum(source_numbers.values())

    corrected_tokens = _tokenized_text(corrected_grid)

    if total_source_numbers:
        preserved = 0
        lost: list[str] = []
        for key, count in source_numbers.items():
            as_cells = min(count, corrected_numbers.get(key, 0))
            preserved += as_cells
            shortfall = count - as_cells
            if shortfall > 0:
                # The figure may have been absorbed into a merged header label.
                if _number_survives_in_text(repr_to_literal(key), corrected_tokens):
                    preserved += shortfall
                else:
                    lost.append(repr_to_literal(key))
        retention = preserved / total_source_numbers
        if retention < config.min_numeric_retention:
            failures.append(
                f"Numeric retention {retention:.1%} below required "
                f"{config.min_numeric_retention:.0%}; missing values include "
                f"{', '.join(sorted(lost)[:5])}."
            )
    else:
        retention = 1.0

    total_corrected_numbers = sum(corrected_numbers.values())
    if total_corrected_numbers:
        source_tokens_all = _tokenized_text(source_grid) | {
            normalize_cell(c) for row in source_grid for c in row if str(c).strip()
        }
        ungrounded_keys: list[str] = []
        ungrounded_count = 0
        for key, count in corrected_numbers.items():
            surplus = count - source_numbers.get(key, 0)
            if surplus <= 0:
                continue
            # Allow a number that plausibly repairs a garbled source token, comparing
            # with separators stripped so `1,000` and `l,000` are one edit apart.
            literal = repr_to_literal(key)
            traceable = _fuzzy_retained(literal, source_tokens_all, config.ocr_trace_distance)
            if not traceable:
                ungrounded_keys.append(literal)
                ungrounded_count += surplus

        hallucination = ungrounded_count / total_corrected_numbers
        if hallucination > config.max_numeric_hallucination:
            failures.append(
                f"{hallucination:.1%} of output numbers are not traceable to the source; "
                f"invented values include {', '.join(ungrounded_keys[:5])}."
            )
    else:
        hallucination = 0.0

    # --- content retention: headers and labels must not be abbreviated away --
    source_text = _text_counts(source_grid)
    corrected_text = _text_counts(corrected_grid)
    total_source_text = sum(source_text.values())
    if total_source_text:
        exact_kept = sum(
            min(count, corrected_text.get(key, 0)) for key, count in source_text.items()
        )
        exact_retention = exact_kept / total_source_text

        if exact_retention >= config.min_content_retention:
            content_retention = exact_retention
        else:
            # Merging a header and fixing an OCR character both change exact cell
            # strings without losing information, so fall back to a fuzzy match
            # against every token and cell in the output before declaring failure.
            corrected_pool = corrected_tokens | {
                normalize_cell(c) for row in corrected_grid for c in row if str(c).strip()
            }
            traced = 0
            dropped: list[str] = []
            for key, count in source_text.items():
                matched = min(count, corrected_text.get(key, 0))
                traced += matched
                if matched < count:
                    if _fuzzy_retained(key, corrected_pool, config.ocr_trace_distance):
                        traced += count - matched
                    else:
                        dropped.append(key)
            content_retention = traced / total_source_text

            if (
                content_retention < config.min_content_retention
                and config.content_retention_mode == "token"
            ):
                # Splitting a collapsed row is the single most valuable repair the
                # framework can make, and it necessarily destroys the fused cell
                # string. Measured per cell that reads as catastrophic content loss;
                # measured per token nothing has gone anywhere. Token level is the
                # semantically correct unit for "was anything actually lost".
                source_token_bag = _tokenized_text(source_grid)
                if source_token_bag:
                    kept_tokens = sum(
                        1
                        for token in source_token_bag
                        if _fuzzy_retained(token, corrected_pool, config.ocr_trace_distance)
                    )
                    token_retention = kept_tokens / len(source_token_bag)
                    if token_retention >= config.min_content_retention:
                        warnings.append(
                            f"Cell-level content retention {content_retention:.1%} is low "
                            f"but token-level retention is {token_retention:.1%}: content "
                            "was redistributed across cells, not lost."
                        )
                        content_retention = token_retention

            if content_retention < config.min_content_retention:
                failures.append(
                    f"Content retention {content_retention:.1%} below required "
                    f"{config.min_content_retention:.0%}; dropped text includes "
                    f"{', '.join(repr(d) for d in sorted(dropped)[:4])}."
                )
    else:
        content_retention = 1.0

    # --- row loss ----------------------------------------------------------
    source_rows = _populated_rows(source_grid)
    corrected_rows = _populated_rows(corrected_grid)
    if source_rows:
        # A repaired multi-row header legitimately collapses rows, so allow the
        # header rows themselves to disappear but nothing more.
        allowance = max(2, int(source_rows * config.max_row_loss_ratio))
        if corrected_rows < source_rows - allowance:
            failures.append(
                f"Row count dropped from {source_rows} to {corrected_rows}, "
                f"more than the {allowance}-row allowance; rows were likely omitted."
            )
        gain_allowance = max(1, int(source_rows * config.max_row_gain_ratio))
        if corrected_rows > source_rows + gain_allowance:
            failures.append(
                f"Row count grew from {source_rows} to {corrected_rows}; the model "
                "likely duplicated header or body rows."
            )
        row_loss = (source_rows - corrected_rows) / source_rows
    else:
        row_loss = 0.0

    # A merged header must not also survive as a data row.
    if len(corrected_grid) > 1:
        header_signature = [normalize_cell(c) for c in corrected_grid[0]]
        duplicate_header_rows = sum(
            1
            for row in corrected_grid[1:]
            if [normalize_cell(c) for c in row] == header_signature
        )
        if duplicate_header_rows:
            failures.append(
                f"The header row is repeated {duplicate_header_rows} time(s) in the body."
            )

        # Observed with a real 7B model: it emits the correct merged header *and*
        # replays the original header rows as data. Every other check passes, because
        # nothing was invented and nothing was lost — the table is simply wrong.
        header_depth = detect_header_depth(source_grid)
        if header_depth >= 1:
            source_header_signatures = {
                tuple(normalize_cell(c) for c in row if normalize_cell(c))
                for row in source_grid[:header_depth]
            }
            source_header_signatures.discard(())
            echoed = sum(
                1
                for row in corrected_grid[1:]
                if tuple(normalize_cell(c) for c in row if normalize_cell(c))
                in source_header_signatures
            )
            if echoed:
                failures.append(
                    f"{echoed} original header row(s) were replayed as body rows "
                    "instead of being merged into the header."
                )

    return ValidationResult(
        passed=not failures,
        failures=failures,
        warnings=warnings,
        stats={
            "numeric_retention": round(retention, 4),
            "numeric_hallucination": round(hallucination, 4),
            "content_retention": round(content_retention, 4),
            "row_loss": round(row_loss, 4),
            "rows_in": source_rows,
            "rows_out": corrected_rows,
        },
    )
