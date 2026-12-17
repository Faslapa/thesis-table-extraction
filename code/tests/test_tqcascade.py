"""Test suite for the TQ-Cascade framework.

Run with:  .venv/bin/python -m pytest work/tests -q
or:        .venv/bin/python work/tests/test_tqcascade.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqcascade import benchmark as bm
from tqcascade.cascade import Cascade, CascadeConfig, score_candidate_row
from tqcascade.correctors import (
    CorrectionOutcome,
    RuleCorrector,
    detect_header_depth,
    extract_json_object,
    payload_to_table,
)
from tqcascade.metrics import (
    candidate_score_for,
    cell_content_f1,
    grits_con,
    normalize_table,
    numeric_preservation,
    score_table,
    spearman,
    teds,
)
from tqcascade.routing import (
    ACCEPT,
    FRONTIER_LLM,
    HUMAN_REVIEW,
    LOCAL_LLM,
    REJECT,
    RULE_REPAIR,
    RoutingPolicy,
    apply_disagreement_escalation,
    decide_tier,
    detect_extractor_disagreement,
    escalate_one_tier,
)
from tqcascade.validation import validate_correction

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)
        print(f"  FAIL  {message}")
    else:
        print(f"  ok    {message}")


# ---------------------------------------------------------------------------
# Legacy-compatibility: the new TQI must equal the original implementation
# ---------------------------------------------------------------------------


def legacy_score_table(table):
    """Verbatim copy of single_pdf_pipeline.score_table for equivalence testing."""
    def clamp(v):
        return max(0, min(1, v))

    def is_number_like(value):
        value = str(value).strip().replace(",", "").replace("%", "")
        if value.startswith(("$", "€", "£")):
            value = value[1:]
        try:
            float(value)
            return True
        except ValueError:
            return False

    def normalize(t):
        if not t:
            return []
        max_columns = max(len(row) for row in t)
        out = []
        for row in t:
            cr = ["" if c is None else str(c).strip() for c in row]
            while len(cr) < max_columns:
                cr.append("")
            out.append(cr)
        return out

    table = normalize(table)
    rows = len(table)
    columns = max((len(row) for row in table), default=0)
    total_cells = rows * columns
    if total_cells == 0:
        return {"rows": 0, "columns": 0, "empty_cell_ratio": 1, "row_width_consistency": 0,
                "numeric_body_ratio": 0, "key_value_ratio": 0, "table_quality_index": 0}

    non_empty_cells = 0
    row_non_empty_counts = []
    for row in table:
        rc = 0
        for cell in row:
            if str(cell).strip():
                non_empty_cells += 1
                rc += 1
        row_non_empty_counts.append(rc)

    empty_cell_ratio = 1 - (non_empty_cells / total_cells)
    max_row_width = max(row_non_empty_counts) if row_non_empty_counts else 0
    if max_row_width == 0:
        row_width_consistency = 0
    else:
        avg = mean(abs(c - max_row_width) for c in row_non_empty_counts)
        row_width_consistency = clamp(1 - (avg / max_row_width))

    body_cells = [c for row in table[1:] for c in row if str(c).strip()]
    numeric_body_ratio = (
        sum(1 for c in body_cells if is_number_like(c)) / len(body_cells) if body_cells else 0
    )
    tqi = clamp(0.40 * row_width_consistency + 0.30 * (1 - empty_cell_ratio) + 0.30 * numeric_body_ratio)

    net = [str(c).strip() for row in table for c in row if str(c).strip()]
    kv = [c for c in net if ":" in c or any(k in c.lower() for k in
          ["name", "address", "phone", "invoice", "tax id", "vat", "postal", "country", "currency", "total"])]
    kvr = len(kv) / len(net) if net else 0
    if columns < 2 and kvr < 0.35:
        tqi = 0

    return {"rows": rows, "columns": columns, "empty_cell_ratio": round(empty_cell_ratio, 3),
            "row_width_consistency": round(row_width_consistency, 3),
            "numeric_body_ratio": round(numeric_body_ratio, 3),
            "key_value_ratio": round(kvr, 3), "table_quality_index": round(tqi, 3)}


def test_tqi_matches_legacy_implementation():
    print("\n[1] TQI equivalence with the original pipeline")
    rng = random.Random(11)
    items = bm.build_benchmark(size=40, seed=99)
    mismatches = 0
    for item in items:
        for table in (item.ground_truth, item.damaged):
            if legacy_score_table(table) != score_table(table):
                mismatches += 1
    # also fuzz irregular / degenerate tables
    for _ in range(60):
        rows = rng.randint(0, 6)
        table = [
            [rng.choice(["", "12", "1,340", "Region A", "45.7%", "Name: X", None])
             for _ in range(rng.randint(0, 5))]
            for _ in range(rows)
        ]
        if legacy_score_table(table) != score_table(table):
            mismatches += 1
    check(mismatches == 0, f"TQI identical to legacy on 140 tables (mismatches={mismatches})")


def test_tqi_weights_sum_to_one():
    print("\n[2] TQI definition")
    from tqcascade.metrics import W_COMPLETENESS, W_NUMERIC_BODY, W_ROW_CONSISTENCY

    check(
        abs((W_ROW_CONSISTENCY + W_COMPLETENESS + W_NUMERIC_BODY) - 1.0) < 1e-9,
        "TQI weights sum to exactly 1.00",
    )
    all_numeric = [["2021", "2022"], ["10", "20"], ["30", "40"]]
    check(
        score_table(all_numeric)["table_quality_index"] == 1.0,
        "A fully numeric, fully populated, consistent table scores TQI = 1.000",
    )

    # Documented property, not a defect: numeric_body_ratio counts the text label
    # column, so a table with one label column can never exceed 1 - 0.3/n_columns.
    labelled = [["Region", "2021", "2022"], ["A", "10", "20"], ["B", "30", "40"]]
    scores = score_table(labelled)
    check(
        abs(scores["table_quality_index"] - 0.9) < 1e-9,
        f"A 3-column table with a text label column caps at TQI 0.900 "
        f"(got {scores['table_quality_index']}) — the label-column ceiling",
    )
    check(
        score_table([["Region", "Sector", "2021", "2022"],
                     ["A", "Mining", "10", "20"],
                     ["B", "Quarrying", "30", "40"]])["table_quality_index"] < 0.9,
        "Two text columns lower the ceiling further, as the formula implies",
    )
    check(
        0 <= score_table([["a"], ["b"]])["table_quality_index"] <= 1,
        "TQI stays inside [0, 1] for degenerate input",
    )


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------


def test_evaluation_metrics():
    print("\n[3] Evaluation metrics (TEDS / GriTS / F1 / numeric preservation)")
    table = [["Region", "2021", "2022"], ["A", "10", "20"], ["B", "30", "40"]]
    check(teds(table, table) == 1.0, "TEDS of a table against itself is 1.0")
    check(grits_con(table, table) == 1.0, "GriTS of a table against itself is 1.0")
    check(cell_content_f1(table, table) == 1.0, "Cell F1 of a table against itself is 1.0")

    damaged = [["Region", "2021", "2022"], ["A", "10", ""], ["B", "30", "40"]]
    check(0.0 < teds(damaged, table) < 1.0, "TEDS drops below 1.0 when a cell is lost")
    check(
        teds(damaged, table) > teds([["x"]], table),
        "TEDS ranks a slightly damaged table above a totally wrong one",
    )

    altered = [["Region", "2021", "2022"], ["A", "10", "99"], ["B", "30", "40"]]
    check(
        numeric_preservation(altered, table) < 1.0,
        "numeric_preservation catches a changed figure",
    )
    check(
        numeric_preservation(table, table) == 1.0,
        "numeric_preservation is 1.0 when every figure survives",
    )

    dropped_row = [["Region", "2021", "2022"], ["A", "10", "20"]]
    check(cell_content_f1(dropped_row, table) < 1.0, "Cell F1 catches an omitted row")

    check(
        abs(spearman([1, 2, 3, 4], [1, 2, 3, 4]) - 1.0) < 1e-9,
        "Spearman is 1.0 for a perfectly monotone pair",
    )
    check(
        abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9,
        "Spearman is -1.0 for a perfectly inverted pair",
    )


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_routing_tiers():
    print("\n[4] Routing thresholds")
    policy = RoutingPolicy()

    clean = score_candidate_row(
        [["Region", "2021", "2022"], ["A", "10", "20"], ["B", "30", "40"]], "pdfplumber_default"
    )
    tier, _ = decide_tier(clean, policy)
    check(tier == ACCEPT, f"A clean table is accepted with no model (got {tier})")

    header_split = score_candidate_row(
        [["Region", "2021", ""], ["", "Prod", "Value"], ["A", "10", "20"], ["B", "30", "40"]],
        "camelot_stream",
    )
    tier, _ = decide_tier(header_split, policy)
    check(
        tier in (RULE_REPAIR, LOCAL_LLM),
        f"A split-header table routes to a repair tier, not straight to the frontier (got {tier})",
    )

    # Known TQI blind spot, quantified in the evaluation: a *uniformly* sparse grid
    # scores a perfect row_width_consistency because every row is equally empty.
    # The baseline formula therefore under-escalates it. The extended penalty
    # (evaluated as a proposed improvement) is what corrects this.
    shredded_table = [["a", "", "", ""], ["", "", "b", ""], ["", "c", "", ""], ["1", "", "", ""]]
    shredded = score_candidate_row(shredded_table, "camelot_stream")
    check(
        shredded["row_width_consistency"] == 1.0 and shredded["empty_cell_ratio"] >= 0.7,
        f"Uniformly sparse grid scores perfect row consistency "
        f"({shredded['row_width_consistency']}) despite "
        f"{shredded['empty_cell_ratio']:.0%} empty cells — the documented blind spot",
    )
    from tqcascade.metrics import candidate_score_extended

    check(
        candidate_score_extended(score_table(shredded_table), "camelot_stream")
        < shredded["candidate_score"],
        "The extended sparsity penalty scores that same grid lower than the baseline",
    )

    paragraph = score_candidate_row(
        [["This is a long sentence of running prose that a stream extractor mistook for a table."]]
        * 12,
        "camelot_stream",
    )
    tier, _ = decide_tier(paragraph, policy)
    check(tier == REJECT, f"Running prose is rejected before any spend (got {tier})")

    form = score_candidate_row(
        [["Invoice No:", "123"], ["Name:", "A Perera"], ["Address:", "Colombo"],
         ["Total:", "4,500"]],
        "pdfplumber_default",
    )
    tier, _ = decide_tier(form, policy)
    check(tier not in (FRONTIER_LLM,), f"A key-value form is not escalated to a paid model (got {tier})")


def test_threshold_monotonicity():
    print("\n[5] Threshold monotonicity")
    policy = RoutingPolicy()
    order = {ACCEPT: 0, RULE_REPAIR: 1, LOCAL_LLM: 2, FRONTIER_LLM: 3}
    previous = None
    violations = 0
    for score in [round(x / 100, 2) for x in range(100, -1, -5)]:
        row = {
            "candidate_score": score, "rows": 8, "columns": 4,
            "row_width_consistency": 1.0, "empty_cell_ratio": 0.0,
            "numeric_body_ratio": 0.8, "key_value_ratio": 0.0, "method": "pdfplumber_default",
        }
        tier, _ = decide_tier(row, policy)
        if tier in order:
            if previous is not None and order[tier] < previous:
                violations += 1
            previous = order[tier]
    check(violations == 0, f"Lower Candidate Score never routes to a cheaper tier ({violations} violations)")


def test_disagreement_escalation():
    print("\n[6] Extractor-disagreement escalation")
    policy = RoutingPolicy()

    agreeing = [
        {"method": "pdfplumber_default", "candidate_score": 0.72, "rows": 9, "columns": 4, "tier": RULE_REPAIR},
        {"method": "camelot_stream", "candidate_score": 0.70, "rows": 9, "columns": 4, "tier": RULE_REPAIR},
    ]
    found, _ = detect_extractor_disagreement(agreeing, policy)
    check(not found, "Extractors that agree on shape raise no disagreement flag")

    disagreeing = [
        {"method": "pdfplumber_default", "candidate_score": 0.72, "rows": 9, "columns": 4, "tier": RULE_REPAIR},
        {"method": "camelot_stream", "candidate_score": 0.70, "rows": 9, "columns": 7, "tier": RULE_REPAIR},
    ]
    found, reason = detect_extractor_disagreement(disagreeing, policy)
    check(found, "Near-tied extractors with different shapes raise the flag")

    enabled = RoutingPolicy(disagreement_enabled=True)
    tier, note = apply_disagreement_escalation(RULE_REPAIR, disagreeing, enabled)
    check(tier == LOCAL_LLM and note, f"When enabled, disagreement bumps rule -> local (got {tier})")

    tier, _ = apply_disagreement_escalation(ACCEPT, disagreeing, enabled)
    check(tier == RULE_REPAIR, f"Disagreement downgrades accept only to free rule repair (got {tier})")

    tier, note = apply_disagreement_escalation(RULE_REPAIR, disagreeing, policy)
    check(
        tier == RULE_REPAIR and "flagged" in note,
        f"By default disagreement is reported but does not escalate (got {tier}, {note[:40]!r})",
    )

    far_apart = [
        {"method": "pdfplumber_default", "candidate_score": 0.90, "rows": 9, "columns": 4, "tier": ACCEPT},
        {"method": "camelot_stream", "candidate_score": 0.40, "rows": 3, "columns": 9, "tier": LOCAL_LLM},
    ]
    found, _ = detect_extractor_disagreement(far_apart, policy)
    check(not found, "A clearly-worse rival does not trigger disagreement")

    # Regression: a page holding two genuinely different tables must not read as
    # disagreement. Observed on page 13 of the real annual statistical report, where
    # candidate 1 (8x8) and candidate 2 (8x9) from the same extractor were compared.
    two_tables_one_page = [
        {"method": "camelot_lattice", "candidate_score": 0.87, "rows": 8, "columns": 8,
         "tier": RULE_REPAIR,
         "table": [["Region", "2021"], ["Colombo", "10"], ["Kandy", "20"]]},
        {"method": "camelot_lattice", "candidate_score": 0.84, "rows": 8, "columns": 9,
         "tier": RULE_REPAIR,
         "table": [["Commodity", "Tonnes"], ["Tea", "500"], ["Rubber", "600"]]},
    ]
    found, _ = detect_extractor_disagreement(two_tables_one_page, policy)
    check(not found, "Two distinct tables on one page do not count as disagreement")

    same_table_two_extractors = [
        {"method": "camelot_lattice", "candidate_score": 0.87, "rows": 3, "columns": 2,
         "tier": RULE_REPAIR,
         "table": [["Region", "2021"], ["Colombo", "10"], ["Kandy", "20"]]},
        {"method": "camelot_stream", "candidate_score": 0.85, "rows": 3, "columns": 4,
         "tier": RULE_REPAIR,
         "table": [["Region", "2021"], ["Colombo", "10"], ["Kandy", "20"]]},
    ]
    found, reason = detect_extractor_disagreement(same_table_two_extractors, policy)
    check(
        found and "overlap" in reason,
        f"Two extractors on the same content with different shapes do disagree ({reason})",
    )

    check(escalate_one_tier(LOCAL_LLM) == FRONTIER_LLM, "Ladder step local -> frontier")
    check(escalate_one_tier(FRONTIER_LLM) == HUMAN_REVIEW, "Ladder step frontier -> human")
    check(escalate_one_tier(HUMAN_REVIEW) == HUMAN_REVIEW, "Human review is terminal")
    check(escalate_one_tier(REJECT) == REJECT, "Rejects never escalate")

    check(
        not RoutingPolicy().disagreement_enabled,
        "Automatic disagreement escalation is off by default (per the E7 result)",
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation():
    print("\n[7] Correction validation")
    source = [["Region", "2021", "2022"], ["A", "1,000", "2,000"], ["B", "3,000", "4,000"]]

    ok = validate_correction(source, source)
    check(ok.passed, "An unchanged table passes validation")

    changed = [["Region", "2021", "2022"], ["A", "1,000", "9,999"], ["B", "3,000", "4,000"]]
    result = validate_correction(changed, source)
    check(not result.passed, "A silently altered figure fails validation")
    check(
        any("not traceable" in f or "retention" in f for f in result.failures),
        "The numeric failure is reported with a readable reason",
    )

    dropped = [["Region", "2021", "2022"], ["A", "1,000", "2,000"]]
    result = validate_correction(dropped, source)
    check(not result.passed, "An omitted data row fails validation")

    ragged = [["Region", "2021", "2022"], ["A", "1,000"], ["B", "3,000", "4,000"]]
    result = validate_correction(ragged, source)
    check(not result.passed, "A non-rectangular output fails validation")

    # A legitimate header merge changes header strings but keeps every number.
    split_source = [["Region", "2021", ""], ["", "Prod", "Value"],
                    ["A", "1,000", "2,000"], ["B", "3,000", "4,000"]]
    merged = [["Region", "2021 Prod", "2021 Value"],
              ["A", "1,000", "2,000"], ["B", "3,000", "4,000"]]
    result = validate_correction(merged, split_source)
    check(result.passed, f"A legitimate header merge passes validation ({result.failures})")

    # An OCR fix introduces a number absent from the garbled source: must be allowed.
    ocr_source = [["Region", "2021"], ["A", "l,000"], ["B", "3,000"]]
    ocr_fixed = [["Region", "2021"], ["A", "1,000"], ["B", "3,000"]]
    result = validate_correction(ocr_fixed, ocr_source)
    check(result.passed, f"A traceable OCR digit fix passes validation ({result.failures})")

    invented = [["Region", "2021"], ["A", "l,000"], ["B", "3,000"], ["C", "8,214"]]
    result = validate_correction(invented, ocr_source)
    check(not result.passed, "An untraceable invented row fails validation")


# ---------------------------------------------------------------------------
# Rule corrector
# ---------------------------------------------------------------------------


def test_rule_corrector():
    print("\n[8] Deterministic rule tier")
    corrector = RuleCorrector()

    split = [["Region", "2021", ""], ["", "Prod", "Value"],
             ["A", "1.0", "2,000"], ["B", "3.0", "4,000"]]
    out = corrector.correct(split)
    check(out.succeeded and len(out.table) == 3, f"Multi-row header merged into one ({len(out.table)} rows)")
    check(
        out.table[0] == ["Region", "2021 Prod", "2021 Value"],
        f"Spanning group label forward-filled correctly: {out.table[0]}",
    )
    check(
        numeric_preservation(out.table[1:], split[2:]) == 1.0,
        "Header merge preserved every numeric body value",
    )
    check(
        out.table[1:] == split[2:],
        "Header merge left the body rows completely untouched",
    )
    # The row that a fused extractor produced must not be mistaken for a header.
    fused = [["Category", "2020-21", "2021-22"],
             ["Base metals 8,276 4,011", "", ""],
             ["Tea exports", "7,061", "1,491"]]
    check(detect_header_depth(fused) == 1, "A fused data row is not counted as a header row")

    # Regression: OCR damage must not turn a data row into a header row.
    ocr_damaged = [["Category", "2021-22", "Z022-23", "2023-24"],
                   ["Base metals", "6,Z29", "1,O05", "4,560"],
                   ["Tea exports", "7,061", "1,491", "2,203"]]
    check(
        detect_header_depth(ocr_damaged) == 1,
        "An OCR-garbled data row is still recognised as data, not header",
    )
    # ...while a genuine unit-annotated header must still read as a header.
    unit_header = [["Region", "Sector", "2022-23 Production (000 tonnes)",
                    "2022-23 Value of sales ($ million)"],
                   ["North Central", "Mining", "27.1", "7,533"],
                   ["Kandy", "Quarrying", "75.7", "2,323"]]
    check(
        detect_header_depth(unit_header) == 1,
        "A header containing unit annotations like '(000 tonnes)' stays a header",
    )

    check(detect_header_depth([["A", "B"], ["1", "2"], ["3", "4"]]) == 1, "Single-row header detected")
    check(
        detect_header_depth([["A", ""], ["", "B"], ["1", "2"]]) == 2, "Two-row header detected"
    )

    collapsed = [["Region", "2021", "2022"], ["A 1,000 2,000", "", ""], ["B", "3,000", "4,000"]]
    out = corrector.correct(collapsed)
    check(
        out.table[1] == ["A", "1,000", "2,000"],
        f"Collapsed row split back into columns: {out.table[1]}",
    )

    blanks = [["Region", "2021", "2021"], ["A", "1,000", ""], ["B", "3,000", ""]]
    out = corrector.correct(blanks)
    check(
        max(len(r) for r in out.table) == 2,
        f"Duplicated blank header column removed (width {max(len(r) for r in out.table)})",
    )

    footnote = [["Region", "2021"], ["A", "1,000"], ["B", "3,000"],
                ["Note: figures are provisional and subject to later revision by the office.", ""]]
    out = corrector.correct(footnote)
    check(len(out.table) == 3, f"Trailing footnote row stripped ({len(out.table)} rows)")

    clean = [["Region", "2021"], ["A", "1,000"], ["B", "3,000"]]
    out = corrector.correct(clean)
    check(not out.notes, "The rule tier reports no change on an already-clean table")

    # The rule tier must never fabricate a number, on any benchmark input.
    violations = 0
    for item in bm.build_benchmark(size=60, seed=5):
        result = corrector.correct(item.damaged)
        if result.table and numeric_preservation(result.table, item.damaged) < 1.0:
            violations += 1
    check(violations == 0, f"Rule tier never lost a number across 60 damaged tables ({violations})")


# ---------------------------------------------------------------------------
# Model output parsing
# ---------------------------------------------------------------------------


def test_model_output_parsing():
    print("\n[9] Model output parsing")
    check(extract_json_object('{"a": 1}') == {"a": 1}, "Plain JSON parsed")
    check(
        extract_json_object('```json\n{"a": 1}\n```') == {"a": 1},
        "JSON inside a markdown fence parsed",
    )
    check(
        extract_json_object('Sure! {"a": 1} hope that helps') == {"a": 1},
        "JSON embedded in chatty prose parsed",
    )
    try:
        extract_json_object("no json here")
        check(False, "Non-JSON input raises")
    except ValueError:
        check(True, "Non-JSON input raises a clear error")

    grid, notes = payload_to_table({"columns": ["A", "B"], "rows": [["1", "2"], ["3"]]})
    check(grid == [["A", "B"], ["1", "2"], ["3", ""]], f"Short row padded: {grid}")
    check(any("padded" in n for n in notes), "Padding is recorded as a note")


# ---------------------------------------------------------------------------
# Cascade
# ---------------------------------------------------------------------------


class _StubCorrector:
    """Deterministic stand-in so cascade control flow can be tested without a model."""

    def __init__(self, name, table=None, error=""):
        self.name = name
        self._table = table
        self._error = error
        self.calls = 0

    def correct(self, table, context=None):
        self.calls += 1
        if self._error:
            return CorrectionOutcome(None, error=self._error, backend=self.name)
        return CorrectionOutcome(
            table=self._table, notes=[f"{self.name} rewrote the table"], backend=self.name
        )


def test_cascade_escalation():
    print("\n[10] Cascade escalation ladder")
    source = [["Region", "2021", ""], ["", "Prod", "Value"],
              ["A", "1.0", "2,000"], ["B", "3.0", "4,000"]]
    candidate = score_candidate_row(source, "camelot_stream")

    # Accepted tables must never invoke any corrector.
    clean = [["Region", "2021", "2022"], ["A", "10", "20"], ["B", "30", "40"]]
    local = _StubCorrector("local", clean)
    frontier = _StubCorrector("frontier", clean)
    cascade = Cascade(local_corrector=local, frontier_corrector=frontier)
    result = cascade.run([score_candidate_row(clean, "pdfplumber_default")])
    check(result.final_tier == ACCEPT, f"Clean table terminates at accept (got {result.final_tier})")
    check(local.calls == 0 and frontier.calls == 0, "No model was called for an accepted table")
    check(result.monetary_cost == 0.0, "An accepted table costs nothing")

    # A bad local model must escalate rather than corrupt the output.
    bad = [["Region", "Prod"], ["A", "9,999"], ["B", "8,888"]]
    good = [["Region", "2021 Prod", "2021 Value"], ["A", "1.0", "2,000"], ["B", "3.0", "4,000"]]
    local = _StubCorrector("local", bad)
    frontier = _StubCorrector("frontier", good)
    cascade = Cascade(
        rule_corrector=_StubCorrector("rule", None, error="no rule matched"),
        local_corrector=local,
        frontier_corrector=frontier,
    )
    result = cascade.run([candidate])
    check(
        result.final_tier == FRONTIER_LLM,
        f"An invalid local correction escalates to the frontier tier (got {result.final_tier})",
    )
    check(local.calls == 1 and frontier.calls == 1, "Each tier is attempted exactly once")
    check(result.table == good, "The frontier tier's valid output is the one kept")
    check(result.escalated, "The result is marked as escalated")

    # Everything failing must end at human review, not at a silently bad table.
    local = _StubCorrector("local", bad)
    frontier = _StubCorrector("frontier", bad)
    cascade = Cascade(
        rule_corrector=_StubCorrector("rule", None, error="no rule matched"),
        local_corrector=local,
        frontier_corrector=frontier,
    )
    result = cascade.run([candidate])
    check(result.final_tier == HUMAN_REVIEW, f"Exhausted ladder ends at human review (got {result.final_tier})")
    check(result.table == source, "A failed cascade returns the original extraction, not bad output")

    # With escalation off, one failure goes straight to a human (the old behaviour).
    policy = RoutingPolicy(escalate_on_validation_failure=False)
    local = _StubCorrector("local", bad)
    frontier = _StubCorrector("frontier", good)
    cascade = Cascade(
        rule_corrector=_StubCorrector("rule", None, error="no rule matched"),
        local_corrector=local,
        frontier_corrector=frontier,
        config=CascadeConfig(policy=policy),
    )
    result = cascade.run([candidate])
    check(
        result.final_tier == HUMAN_REVIEW and frontier.calls == 0,
        "With escalation disabled the frontier tier is never reached",
    )


def test_cascade_never_returns_worse_table():
    print("\n[11] Cascade safety property on the benchmark")
    corrector = RuleCorrector()
    cascade = Cascade(rule_corrector=corrector)
    worse = 0
    checked = 0
    for item in bm.build_benchmark(size=80, seed=321):
        candidate = score_candidate_row(item.damaged, "camelot_stream")
        result = cascade.run([candidate])
        before = teds(item.damaged, item.ground_truth)
        after = teds(result.table, item.ground_truth)
        checked += 1
        if after < before - 1e-9:
            worse += 1
    check(
        worse == 0,
        f"Across {checked} tables the cascade never returned a table worse than the input ({worse} regressions)",
    )


def test_benchmark_integrity():
    print("\n[12] Benchmark integrity")
    items = bm.build_benchmark(size=60, seed=42)
    check(len(items) == 60, f"Benchmark produced the requested size ({len(items)})")

    again = bm.build_benchmark(size=60, seed=42)
    check(
        all(a.damaged == b.damaged for a, b in zip(items, again)),
        "Benchmark generation is reproducible for a fixed seed",
    )

    clean_items = [i for i in items if i.severity == "clean"]
    check(
        all(i.damaged == i.ground_truth for i in clean_items),
        "Clean items are byte-identical to their ground truth",
    )
    check(
        all(teds(i.damaged, i.ground_truth) == 1.0 for i in clean_items),
        "Clean items score TEDS = 1.0 against their ground truth",
    )

    damaged_items = [i for i in items if i.severity != "clean"]
    actually_damaged = sum(
        1 for i in damaged_items if teds(i.damaged, i.ground_truth) < 1.0
    )
    check(
        actually_damaged >= len(damaged_items) * 0.9,
        f"At least 90% of damaged items really are damaged ({actually_damaged}/{len(damaged_items)})",
    )

    severities = {}
    for item in items:
        severities.setdefault(item.severity, []).append(teds(item.damaged, item.ground_truth))
    ordered = ["clean", "light", "moderate", "severe"]
    means = [mean(severities[s]) for s in ordered if s in severities]
    check(
        all(a >= b - 1e-9 for a, b in zip(means, means[1:])),
        f"Mean TEDS decreases monotonically with severity: "
        f"{[round(m, 3) for m in means]}",
    )

    single = bm.build_single_fault_benchmark("split_header", size=10)
    check(
        len(single) == 10 and all(i.faults == ["split_header"] for i in single),
        "Single-fault benchmark isolates exactly one fault type",
    )


def test_scan_rendering_fits_every_cell():
    print("\n[scanned] rendered tables must show the whole ground truth")
    from tqcascade.scanned import count_overflowing_cells

    table = [
        ["Region", "Sector", "2020-21 Production (000 tonnes)", "2020-21 Value of sales ($ million)"],
        ["Southern Province", "Quarrying", "26.6", "6,764"],
        ["Gems and jewellery", "Mining", "55.7", "7,914"],
    ]
    for ruled in (True, False):
        style = "ruled" if ruled else "borderless"
        check(
            count_overflowing_cells(table, ruled=ruled, fit_columns=False) > 0,
            f"Equal column widths reproduce the overflow artefact ({style})",
        )
        check(
            count_overflowing_cells(table, ruled=ruled, fit_columns=True) == 0,
            f"Fitted column widths leave no cell overflowing ({style})",
        )
    short = [["Item", "2021", "2022"], ["Tea", "159", "920"]]
    check(
        count_overflowing_cells(short, fit_columns=False) == 0,
        "A table that already fits is reported as fitting",
    )


def test_skipped_frontier_never_writes_its_cache():
    print("\n[evaluation] a skipped paid tier must leave its cache untouched")
    import tempfile

    from tqcascade.correctors import OfflineCorrector
    from tqcascade.evaluate import CachedCorrector

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "frontier.json"
        corrector = CachedCorrector(OfflineCorrector("openai:gpt-5"), path, read_only=True)
        outcome = corrector.correct([["a", "b"], ["1", "2"]])
        check(outcome.table is None and bool(outcome.error), "Offline corrector returns an error, not a table")
        check(not path.exists(), "Read-only cache is never written, so no error is stored for later runs")

        writable = Path(folder) / "writable.json"
        failing = CachedCorrector(OfflineCorrector("openai:gpt-5"), writable)
        failing.correct([["a", "b"], ["1", "2"]])
        stored = failing.cache
        check(len(stored) == 0, "A failed call is never cached, even by a writable cache")
        working = CachedCorrector(RuleCorrector(), Path(folder) / "rules.json")
        working.correct([["a", "b"], ["1", "2"]])
        check(len(working.cache) == 1, "A call that returns a table is still cached")


def test_threshold_cross_validation():
    print("\n[thresholds] selection and evaluation use different tables")
    from tqcascade.evaluate import _score_tier_outcome
    from tqcascade.evaluate_holdout import build_records
    from tqcascade.threshold_cv import grid_on, per_item_outcomes, stratified_folds, threshold_grid

    items = bm.build_benchmark(40, 7)
    records = build_records(items)
    rules = RuleCorrector()
    for item, record in zip(items, records):
        record["tiers"][RULE_REPAIR] = _score_tier_outcome(
            rules.correct(item.damaged), item, record["scores"], RULE_REPAIR
        )

    folds = stratified_folds(records, 5, random.Random(1))
    flat = sorted(i for fold in folds for i in fold)
    check(flat == list(range(len(records))), "Folds are disjoint and cover every table exactly once")
    for severity in {r["severity"] for r in records}:
        counts = [sum(1 for i in fold if records[i]["severity"] == severity) for fold in folds]
        check(max(counts) - min(counts) <= 1, f"Severity '{severity}' is spread evenly over the folds")

    check(len(threshold_grid()) == 381, "The cross-validation sweeps the same 381 settings as the main sweep")
    outcomes = per_item_outcomes(records, RoutingPolicy())
    everything = list(range(len(records)))
    from tqcascade.evaluate import simulate_policy

    reference = simulate_policy(records, RoutingPolicy().with_thresholds(accept=0.8, rule=0.65, local=0.5))
    point = next(p for p in grid_on(outcomes, everything)
                 if (p["accept"], p["rule"], p["local"]) == (0.8, 0.65, 0.5))
    check(
        abs(point["mean_teds"] - reference["mean_teds_after"]) < 1e-4
        and abs(point["total_cost"] - reference["total_cost"]) < 1e-4,
        "A grid point rebuilt from per-table outcomes equals a direct simulation",
    )


def test_holdout_set_is_disjoint_from_development_set():
    print("\n[holdout] the test set shares no table with the development set")
    from tqcascade.evaluate_holdout import DEV_SEED, DEV_SIZE, tables_shared_with_development_set

    holdout = bm.build_benchmark(80, 20260919)
    check(tables_shared_with_development_set(holdout) == 0, "Held-out seed 20260919 shares no table with the dev set")
    check(
        tables_shared_with_development_set(bm.build_benchmark(DEV_SIZE, DEV_SEED)) == DEV_SIZE,
        "The overlap check does detect the development set itself",
    )


def test_normalize_table():
    print("\n[13] Table normalization")
    check(normalize_table(None) == [], "None normalizes to an empty table")
    check(normalize_table([]) == [], "Empty input normalizes to an empty table")
    check(
        normalize_table([["a"], ["b", "c"]]) == [["a", ""], ["b", "c"]],
        "Short rows are padded to the widest row",
    )
    check(
        normalize_table([[None, " x "]]) == [["", "x"]],
        "None cells become empty strings and whitespace is stripped",
    )
    check(score_table([])["table_quality_index"] == 0, "An empty table scores TQI 0")
    check(candidate_score_for(score_table([]), "camelot_stream") == 0, "Empty table candidate score is 0")


def main() -> int:
    print("=" * 72)
    print("TQ-Cascade test suite")
    print("=" * 72)
    for test in [
        test_scan_rendering_fits_every_cell,
        test_skipped_frontier_never_writes_its_cache,
        test_threshold_cross_validation,
        test_holdout_set_is_disjoint_from_development_set,
        test_tqi_matches_legacy_implementation,
        test_tqi_weights_sum_to_one,
        test_evaluation_metrics,
        test_routing_tiers,
        test_threshold_monotonicity,
        test_disagreement_escalation,
        test_validation,
        test_rule_corrector,
        test_model_output_parsing,
        test_cascade_escalation,
        test_cascade_never_returns_worse_table,
        test_benchmark_integrity,
        test_normalize_table,
    ]:
        test()

    print("\n" + "=" * 72)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
