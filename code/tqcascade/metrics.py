"""Quality metrics (TQI / Candidate Score) and ground-truth evaluation metrics.

Two distinct families live here and must not be confused:

1. *Routing signals* — TQI, structural penalty, Candidate Score. These are computed
   from the extracted table alone, with no ground truth. They are what the cascade
   routes on.

2. *Evaluation metrics* — TEDS, GriTS, cell F1, numeric preservation. These compare
   a table against a ground-truth table and are only available in experiments. They
   are never visible to the router.

The TQI implementation here is a faithful reimplementation of the original
`single_pdf_pipeline.score_table`, kept byte-compatible so that historical runs stay
comparable (see tests/test_tqcascade.py::test_tqi_matches_legacy_implementation).
"""

from __future__ import annotations

import re
from statistics import mean
from typing import Iterable, Sequence

Table = list[list[str]]

# ---------------------------------------------------------------------------
# Shared table helpers
# ---------------------------------------------------------------------------


def clamp(value: float) -> float:
    return max(0, min(1, value))


def normalize_table(table: Sequence[Sequence[object]] | None) -> Table:
    """Pad every row to the same width and coerce cells to stripped strings."""
    if not table:
        return []

    max_columns = max(len(row) for row in table)
    normalized: Table = []
    for row in table:
        clean_row = ["" if cell is None else str(cell).strip() for cell in row]
        clean_row.extend([""] * (max_columns - len(clean_row)))
        normalized.append(clean_row)
    return normalized


def clean_table_text_only(table: Sequence[Sequence[object]] | None) -> Table:
    """Collapse whitespace inside cells without changing table shape."""
    cleaned: Table = []
    for row in normalize_table(table):
        cleaned.append([" ".join(str(cell).replace("\n", " ").split()) for cell in row])
    return cleaned


def is_number_like(value: object) -> bool:
    text = str(value).strip().replace(",", "").replace("%", "")
    if text.startswith(("$", "€", "£")):
        text = text[1:]
    try:
        float(text)
        return True
    except ValueError:
        return False


_KEY_VALUE_KEYWORDS = (
    "name",
    "address",
    "phone",
    "invoice",
    "tax id",
    "vat",
    "postal",
    "country",
    "currency",
    "total",
)


# ---------------------------------------------------------------------------
# Routing signals: TQI and Candidate Score
# ---------------------------------------------------------------------------

# TQI weights. These are the thesis's declared weights and sum to 1.0.
W_ROW_CONSISTENCY = 0.40
W_COMPLETENESS = 0.30
W_NUMERIC_BODY = 0.30

METHOD_COSTS = {
    "pdfplumber_default": 0.01,
    "pdfplumber_lines": 0.01,
    "pdfplumber_text": 0.01,
    "camelot_lattice": 0.02,
    "camelot_stream": 0.02,
    "ocr_tesseract": 0.03,
}


def score_table(table: Sequence[Sequence[object]] | None) -> dict:
    """Compute the structural quality metrics for one extracted table."""
    grid = normalize_table(table)
    rows = len(grid)
    columns = max((len(row) for row in grid), default=0)
    total_cells = rows * columns

    if total_cells == 0:
        return {
            "rows": 0,
            "columns": 0,
            "empty_cell_ratio": 1,
            "row_width_consistency": 0,
            "numeric_body_ratio": 0,
            "key_value_ratio": 0,
            "table_quality_index": 0,
        }

    non_empty_cells = 0
    row_non_empty_counts: list[int] = []
    for row in grid:
        row_count = sum(1 for cell in row if str(cell).strip())
        non_empty_cells += row_count
        row_non_empty_counts.append(row_count)

    empty_cell_ratio = 1 - (non_empty_cells / total_cells)

    max_row_width = max(row_non_empty_counts) if row_non_empty_counts else 0
    if max_row_width == 0:
        row_width_consistency = 0
    else:
        average_difference = mean(abs(count - max_row_width) for count in row_non_empty_counts)
        row_width_consistency = clamp(1 - (average_difference / max_row_width))

    body_cells = [cell for row in grid[1:] for cell in row if str(cell).strip()]
    numeric_body_ratio = (
        sum(1 for cell in body_cells if is_number_like(cell)) / len(body_cells)
        if body_cells
        else 0
    )

    table_quality_index = clamp(
        W_ROW_CONSISTENCY * row_width_consistency
        + W_COMPLETENESS * (1 - empty_cell_ratio)
        + W_NUMERIC_BODY * numeric_body_ratio
    )

    non_empty_text = [str(cell).strip() for row in grid for cell in row if str(cell).strip()]
    key_value_cells = [
        cell
        for cell in non_empty_text
        if ":" in cell or any(keyword in cell.lower() for keyword in _KEY_VALUE_KEYWORDS)
    ]
    key_value_ratio = len(key_value_cells) / len(non_empty_text) if non_empty_text else 0

    # A single-column strip is not a table unless it is clearly a key-value form.
    if columns < 2 and key_value_ratio < 0.35:
        table_quality_index = 0

    return {
        "rows": rows,
        "columns": columns,
        "empty_cell_ratio": round(empty_cell_ratio, 3),
        "row_width_consistency": round(row_width_consistency, 3),
        "numeric_body_ratio": round(numeric_body_ratio, 3),
        "key_value_ratio": round(key_value_ratio, 3),
        "table_quality_index": round(table_quality_index, 3),
    }


_PERIOD_LABEL = re.compile(r"^\s*(?:FY\s*)?(19|20)\d{2}\s*(?:[-/]\s*\d{2,4})?\s*$")


def is_period_label(value: object) -> bool:
    """True for `2021`, `2021-22`, `2021/2022`, `FY2021` — header material, not data."""
    return bool(_PERIOD_LABEL.match(str(value)))


def is_measurement_cell(value: object) -> bool:
    """True for a cell holding a figure, including an OCR-garbled one.

    `6,Z29` is not parseable as a number but is plainly a damaged `6,229`. Requiring
    strict parseability here would classify an OCR-damaged data row as a header, and
    header-merge logic would then swallow real data.
    """
    text = str(value).strip()
    if not text or is_period_label(text):
        return False
    if is_number_like(text):
        return True
    alnum = [c for c in text if c.isalnum()]
    if not alnum:
        return False
    digits = sum(1 for c in alnum if c.isdigit())
    return digits >= 2 and digits / len(alnum) >= 0.5


def looks_like_data_row(row: Sequence[object]) -> bool:
    """A data row carries measurements rather than column labels."""
    cells = [str(c).strip() for c in row if str(c).strip()]
    if not cells:
        return False

    # Two or more cells that read as figures, tolerating OCR damage.
    if sum(1 for c in cells if is_measurement_cell(c)) >= 2:
        return True

    # Two or more clean numeric tokens anywhere: catches a row an extractor fused
    # into a single cell, where cell-level tests see one long mixed string.
    tokens = [token for cell in cells for token in cell.split()]
    if sum(1 for t in tokens if is_number_like(t) and not is_period_label(t)) >= 2:
        return True

    body = [str(c).strip() for c in row[1:] if str(c).strip() and not is_period_label(c)]
    if not body:
        return False
    return sum(1 for c in body if is_number_like(c)) / len(body) >= 0.5


def detect_header_depth(rows: Sequence[Sequence[object]], max_depth: int = 3) -> int:
    """Number of leading rows that form the header block."""
    depth = 0
    for row in rows[:max_depth]:
        if looks_like_data_row(row):
            break
        depth += 1
    if depth == 0 or depth >= len(rows):
        return 0
    if not any(looks_like_data_row(row) for row in rows[depth:]):
        return 0
    return depth


def structural_penalty(scores: dict) -> float:
    """Extra penalty for wide-and-sparse grids, which are usually shredded tables."""
    penalty = 0.0
    if scores["columns"] >= 12 and scores["empty_cell_ratio"] >= 0.55:
        penalty += 0.08
    if scores["columns"] >= 16 and scores["empty_cell_ratio"] >= 0.50:
        penalty += 0.05
    return round(clamp(penalty), 3)


def candidate_score_for(scores: dict, method: str, method_costs: dict | None = None) -> float:
    """Candidate Score = TQI - method_cost - structural_penalty, clamped to [0, 1].

    This is the thesis's declared formula and is kept unchanged so that results stay
    comparable with earlier runs. See `candidate_score_extended` for the evaluated
    variant that closes the sparse-grid blind spot.
    """
    costs = METHOD_COSTS if method_costs is None else method_costs
    method_cost = costs.get(method, 0.0)
    penalty = structural_penalty(scores)
    return round(clamp(scores["table_quality_index"] - method_cost - penalty), 3)


def sparsity_penalty(scores: dict) -> float:
    """Penalty for grids that are mostly empty at any width.

    `row_width_consistency` measures how *equal* the rows are, not how *full* they
    are, so a shredded grid in which every row holds one stray cell earns a perfect
    consistency score. Density is the missing signal: a table that is 70% empty is
    not a well-formed table however evenly the emptiness is spread.

    Off by default; enabled through `candidate_score_extended` and reported as a
    proposed refinement rather than folded silently into the published metric.
    """
    empty_ratio = scores.get("empty_cell_ratio", 0)
    if empty_ratio < 0.50:
        return 0.0
    # Ramp from 0 at 50% empty to 0.25 at 100% empty.
    return round(clamp((empty_ratio - 0.50) * 0.5), 3)


def candidate_score_extended(
    scores: dict, method: str, method_costs: dict | None = None
) -> float:
    """Candidate Score with the additional density penalty applied."""
    costs = METHOD_COSTS if method_costs is None else method_costs
    method_cost = costs.get(method, 0.0)
    penalty = structural_penalty(scores) + sparsity_penalty(scores)
    return round(clamp(scores["table_quality_index"] - method_cost - penalty), 3)


# ---------------------------------------------------------------------------
# Evaluation metric: normalized string edit distance
# ---------------------------------------------------------------------------


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    """0.0 when identical, 1.0 when maximally different."""
    if not a and not b:
        return 0.0
    return _levenshtein(a, b) / max(len(a), len(b))


def normalize_cell(value: object) -> str:
    """Canonical cell form used by all content-comparison metrics."""
    return " ".join(str(value).replace("\n", " ").split()).strip().lower()


# ---------------------------------------------------------------------------
# Evaluation metric: TEDS (Zhong et al., ECCV 2020)
# ---------------------------------------------------------------------------


class _TreeNode:
    __slots__ = ("tag", "content", "children")

    def __init__(self, tag: str, content: str = "", children: list["_TreeNode"] | None = None):
        self.tag = tag
        self.content = content
        self.children = children if children is not None else []


def table_to_tree(table: Sequence[Sequence[object]]) -> _TreeNode:
    """Represent a grid as the <table><tr><td> tree that TEDS operates on."""
    rows = []
    for row in normalize_table(table):
        cells = [_TreeNode("td", normalize_cell(cell)) for cell in row]
        rows.append(_TreeNode("tr", "", cells))
    return _TreeNode("table", "", rows)


def _postorder(root: _TreeNode) -> tuple[list[_TreeNode], list[int]]:
    """Return nodes in postorder plus the leftmost-leaf index of each node."""
    nodes: list[_TreeNode] = []
    leftmost: list[int] = []

    def visit(node: _TreeNode) -> int:
        first_child_leftmost = None
        for child in node.children:
            child_leftmost = visit(child)
            if first_child_leftmost is None:
                first_child_leftmost = child_leftmost
        index = len(nodes)
        nodes.append(node)
        leftmost.append(index if first_child_leftmost is None else first_child_leftmost)
        return leftmost[index]

    visit(root)
    return nodes, leftmost


def _relabel_cost(a: _TreeNode, b: _TreeNode) -> float:
    if a.tag != b.tag:
        return 1.0
    if a.tag != "td":
        return 0.0
    return normalized_edit_distance(a.content, b.content)


def _tree_edit_distance(root_a: _TreeNode, root_b: _TreeNode) -> float:
    """Zhang-Shasha tree edit distance with TEDS's content-aware relabel cost."""
    nodes_a, left_a = _postorder(root_a)
    nodes_b, left_b = _postorder(root_b)
    n, m = len(nodes_a), len(nodes_b)

    def keyroots(leftmost: list[int], size: int) -> list[int]:
        seen: dict[int, int] = {}
        for index in range(size):
            seen[leftmost[index]] = index
        return sorted(seen.values())

    keyroots_a = keyroots(left_a, n)
    keyroots_b = keyroots(left_b, m)

    treedist = [[0.0] * m for _ in range(n)]

    for i in keyroots_a:
        for j in keyroots_b:
            li, lj = left_a[i], left_b[j]
            rows = i - li + 2
            cols = j - lj + 2
            forest = [[0.0] * cols for _ in range(rows)]

            for x in range(1, rows):
                forest[x][0] = forest[x - 1][0] + 1.0  # delete
            for y in range(1, cols):
                forest[0][y] = forest[0][y - 1] + 1.0  # insert

            for x in range(1, rows):
                for y in range(1, cols):
                    node_x = li + x - 1
                    node_y = lj + y - 1
                    delete = forest[x - 1][y] + 1.0
                    insert = forest[x][y - 1] + 1.0
                    if left_a[node_x] == li and left_b[node_y] == lj:
                        change = forest[x - 1][y - 1] + _relabel_cost(
                            nodes_a[node_x], nodes_b[node_y]
                        )
                        forest[x][y] = min(delete, insert, change)
                        treedist[node_x][node_y] = forest[x][y]
                    else:
                        offset_x = left_a[node_x] - li
                        offset_y = left_b[node_y] - lj
                        forest[x][y] = min(
                            delete,
                            insert,
                            forest[offset_x][offset_y] + treedist[node_x][node_y],
                        )

    return treedist[n - 1][m - 1]


def teds(predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]) -> float:
    """Tree-Edit-Distance-based Similarity in [0, 1]; 1.0 means identical structure+content."""
    if not predicted and not ground_truth:
        return 1.0
    tree_p = table_to_tree(predicted)
    tree_g = table_to_tree(ground_truth)
    nodes_p, _ = _postorder(tree_p)
    nodes_g, _ = _postorder(tree_g)
    denominator = max(len(nodes_p), len(nodes_g))
    if denominator == 0:
        return 1.0
    distance = _tree_edit_distance(tree_p, tree_g)
    return round(max(0.0, 1.0 - distance / denominator), 4)


# ---------------------------------------------------------------------------
# Evaluation metric: GriTS (row/column-factorized approximation)
# ---------------------------------------------------------------------------


def _row_similarity(row_a: Sequence[str], row_b: Sequence[str]) -> float:
    """Best cell-to-cell alignment score between two rows, normalized to [0, 1]."""
    n, m = len(row_a), len(row_b)
    if n == 0 and m == 0:
        return 1.0
    if n == 0 or m == 0:
        return 0.0

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match = 1.0 - normalized_edit_distance(row_a[i - 1], row_b[j - 1])
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + match)
    return dp[n][m] / max(n, m)


def grits_con(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> float:
    """Grid Table Similarity (content), factorized row-then-cell approximation.

    The exact 2D maximum-similar-substructure problem of Smock et al. is NP-hard;
    this is the standard practical factorization (align rows by DP, then align cells
    within matched rows). Reported alongside TEDS, not instead of it.
    """
    grid_p = [[normalize_cell(cell) for cell in row] for row in normalize_table(predicted)]
    grid_g = [[normalize_cell(cell) for cell in row] for row in normalize_table(ground_truth)]

    cells_p = sum(len(row) for row in grid_p)
    cells_g = sum(len(row) for row in grid_g)
    if cells_p == 0 and cells_g == 0:
        return 1.0
    if cells_p == 0 or cells_g == 0:
        return 0.0

    n, m = len(grid_p), len(grid_g)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            similarity = _row_similarity(grid_p[i - 1], grid_g[j - 1])
            weight = similarity * min(len(grid_p[i - 1]), len(grid_g[j - 1]))
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + weight)

    matched = dp[n][m]
    precision = matched / cells_p
    recall = matched / cells_g
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


# ---------------------------------------------------------------------------
# Evaluation metrics: interpretable faithfulness checks
# ---------------------------------------------------------------------------


def _cell_multiset(table: Sequence[Sequence[object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in normalize_table(table):
        for cell in row:
            key = normalize_cell(cell)
            if key:
                counts[key] = counts.get(key, 0) + 1
    return counts


def cell_content_f1(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> float:
    """F1 over the multiset of non-empty cell contents; position-independent.

    Catches hallucinated cells (precision drop) and omitted cells (recall drop)
    even when the grid shape happens to look plausible.
    """
    pred = _cell_multiset(predicted)
    truth = _cell_multiset(ground_truth)
    total_pred = sum(pred.values())
    total_truth = sum(truth.values())
    if total_pred == 0 and total_truth == 0:
        return 1.0
    if total_pred == 0 or total_truth == 0:
        return 0.0

    overlap = sum(min(count, truth.get(key, 0)) for key, count in pred.items())
    precision = overlap / total_pred
    recall = overlap / total_truth
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _numeric_multiset(table: Sequence[Sequence[object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in normalize_table(table):
        for cell in row:
            text = str(cell).strip()
            if text and is_number_like(text):
                key = text.replace(",", "").replace("%", "").lstrip("$€£")
                try:
                    key = repr(float(key))
                except ValueError:
                    continue
                counts[key] = counts.get(key, 0) + 1
    return counts


def numeric_preservation(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> float:
    """Fraction of ground-truth numeric values still present in the prediction.

    This is the metric that detects the most damaging LLM failure mode: silently
    altering a figure. 1.0 means every number survived.
    """
    pred = _numeric_multiset(predicted)
    truth = _numeric_multiset(ground_truth)
    total_truth = sum(truth.values())
    if total_truth == 0:
        return 1.0
    preserved = sum(min(count, pred.get(key, 0)) for key, count in truth.items())
    return round(preserved / total_truth, 4)


def numeric_hallucination_rate(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> float:
    """Fraction of predicted numbers that do not appear in the ground truth."""
    pred = _numeric_multiset(predicted)
    truth = _numeric_multiset(ground_truth)
    total_pred = sum(pred.values())
    if total_pred == 0:
        return 0.0
    grounded = sum(min(count, truth.get(key, 0)) for key, count in pred.items())
    return round((total_pred - grounded) / total_pred, 4)


def canonicalize_numeric_format(table: Sequence[Sequence[object]]) -> Table:
    """Rewrite numeric cells into one canonical form, leaving text cells alone.

    TEDS is a string metric, so a model that returns `7787` where the source said
    `7,787` is scored as if it had damaged the cell, even though the value is
    identical. Reporting a format-insensitive TEDS alongside the strict one separates
    "changed the number" from "changed the punctuation" — a distinction that matters
    when the whole claim is about numeric fidelity.
    """
    out: Table = []
    for row in normalize_table(table):
        new_row = []
        for cell in row:
            text = str(cell).strip()
            if text and is_number_like(text):
                stripped = text.replace(",", "").replace("%", "").lstrip("$€£")
                try:
                    value = float(stripped)
                    new_row.append(str(int(value)) if value.is_integer() else str(value))
                    continue
                except ValueError:
                    pass
            new_row.append(text)
        out.append(new_row)
    return out


def teds_format_insensitive(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> float:
    """TEDS after canonicalizing numeric formatting on both sides."""
    return teds(
        canonicalize_numeric_format(predicted), canonicalize_numeric_format(ground_truth)
    )


def evaluate_against_truth(
    predicted: Sequence[Sequence[object]], ground_truth: Sequence[Sequence[object]]
) -> dict:
    """Full evaluation bundle for one predicted table against its ground truth."""
    return {
        "teds": teds(predicted, ground_truth),
        "teds_format_insensitive": teds_format_insensitive(predicted, ground_truth),
        "grits_con": grits_con(predicted, ground_truth),
        "cell_f1": cell_content_f1(predicted, ground_truth),
        "numeric_preservation": numeric_preservation(predicted, ground_truth),
        "numeric_hallucination": numeric_hallucination_rate(predicted, ground_truth),
        "row_delta": len(normalize_table(predicted)) - len(normalize_table(ground_truth)),
        "col_delta": (
            max((len(r) for r in normalize_table(predicted)), default=0)
            - max((len(r) for r in normalize_table(ground_truth)), default=0)
        ),
    }


def spearman(xs: Iterable[float], ys: Iterable[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    xs = list(xs)
    ys = list(ys)
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")

    def rank(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = average
            i = j + 1
        return ranks

    rx, ry = rank(xs), rank(ys)
    n = len(rx)
    mean_x, mean_y = sum(rx) / n, sum(ry) / n
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    denom_x = sum((a - mean_x) ** 2 for a in rx) ** 0.5
    denom_y = sum((b - mean_y) ** 2 for b in ry) ** 0.5
    if denom_x == 0 or denom_y == 0:
        return float("nan")
    return round(numerator / (denom_x * denom_y), 4)
