"""Cascade routing policy.

Tier names are deliberately generic (`local_llm`, `frontier_llm`) rather than tied to
specific products. The framework is the contribution; the models are instantiations.

Routing order matters and is not arbitrary:

    ocr_required -> accept_key_value -> reject_non_table -> quality-threshold tiers

Form-like tables are recognised *before* the quality thresholds because their low
`numeric_body_ratio` would otherwise push a perfectly good invoice into a repair tier.
Non-tables are rejected *before* the thresholds so that no correction budget is ever
spent on a paragraph that a stream extractor mistook for a table.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------

ACCEPT = "accept_without_llm"
ACCEPT_KEY_VALUE = "accept_key_value_table"
RULE_REPAIR = "rule_based_repair"
LOCAL_LLM = "local_llm_review"
FRONTIER_LLM = "frontier_llm_escalation"
HUMAN_REVIEW = "human_review_required"
REJECT = "reject_non_table"
OCR_REQUIRED = "ocr_required"

#: Ordered correction ladder. Escalation always moves right, never left.
CASCADE_LADDER = (RULE_REPAIR, LOCAL_LLM, FRONTIER_LLM, HUMAN_REVIEW)

#: Legacy route identifiers kept so historical CSVs remain readable.
LEGACY_ROUTE_ALIASES = {
    "gpt4_escalation": FRONTIER_LLM,
    "local_llm_review": LOCAL_LLM,
}

#: Human-facing labels used in the thesis text and figures.
TIER_LABELS = {
    ACCEPT: "Accepted (no model)",
    ACCEPT_KEY_VALUE: "Key-value form (no model)",
    RULE_REPAIR: "Rule-based repair",
    LOCAL_LLM: "Local open-weights LLM",
    FRONTIER_LLM: "Frontier API LLM",
    HUMAN_REVIEW: "Human review",
    REJECT: "Rejected (not a table)",
    OCR_REQUIRED: "OCR required",
}


@dataclass(frozen=True)
class RoutingPolicy:
    """All tunable decision parameters in one place, so they can be swept."""

    accept_threshold: float = 0.80
    rule_threshold: float = 0.65
    local_threshold: float = 0.50

    # Guards that certify "the body is intact, only the header is damaged".
    rule_min_row_consistency: float = 0.70
    rule_max_empty_ratio: float = 0.35

    # Key-value / form detection.
    key_value_min_ratio: float = 0.35
    key_value_max_columns: int = 4
    key_value_min_rows: int = 3

    # Disagreement escalation (memo refinement 4).
    #: Off by default on the evidence: in the controlled two-extractor experiment the
    #: flag fired on 2% of pages and caught none of the accepted-but-damaged tables,
    #: so automatic escalation buys cost without buying quality. The flag is still
    #: computed and reported, which is where it does earn its keep — as a cheap
    #: annotation for human triage.
    disagreement_enabled: bool = False
    disagreement_score_window: float = 0.05
    disagreement_min_shape_gap: int = 1
    #: Two candidates only count as competing views of the *same* table when their
    #: cell contents largely coincide. Without this, a page holding several distinct
    #: tables reads as permanent disagreement.
    disagreement_min_content_overlap: float = 0.60
    #: Require the rival to come from a different extractor. Two candidates from one
    #: extractor on one page are different tables by construction, not a disagreement.
    disagreement_require_distinct_methods: bool = True

    # Cascade escalation on validation failure (memo refinement 1).
    escalate_on_validation_failure: bool = True

    #: Offer accepted tables to the deterministic rule tier as well. The accept
    #: threshold exists to stop *paid, risky* correction, not free correction: a table
    #: can clear 0.80 and still carry a duplicated blank column that a regular
    #: expression removes for nothing. The repair is kept only if it fires, validates,
    #: and does not lower TQI, so the accept tier stays free and stays safe.
    rules_on_accept: bool = True

    #: Monetary cost charged per table for each tier.
    tier_costs: dict = field(
        default_factory=lambda: {
            ACCEPT: 0.00,
            ACCEPT_KEY_VALUE: 0.00,
            RULE_REPAIR: 0.00,
            LOCAL_LLM: 0.00,
            FRONTIER_LLM: 0.08,
            HUMAN_REVIEW: 0.00,
            REJECT: 0.00,
            OCR_REQUIRED: 0.00,
        }
    )

    #: Analyst time charged per table sent to human review, in the same currency.
    human_review_cost: float = 0.50

    def with_thresholds(
        self,
        accept: float | None = None,
        rule: float | None = None,
        local: float | None = None,
    ) -> "RoutingPolicy":
        return replace(
            self,
            accept_threshold=self.accept_threshold if accept is None else accept,
            rule_threshold=self.rule_threshold if rule is None else rule,
            local_threshold=self.local_threshold if local is None else local,
        )

    def cost_of(self, tier: str) -> float:
        if tier == HUMAN_REVIEW:
            return self.human_review_cost
        return self.tier_costs.get(tier, 0.0)


DEFAULT_POLICY = RoutingPolicy()


# ---------------------------------------------------------------------------
# Predicates
# ---------------------------------------------------------------------------


def looks_like_key_value_table(row: dict, policy: RoutingPolicy = DEFAULT_POLICY) -> bool:
    return (
        row.get("key_value_ratio", 0) >= policy.key_value_min_ratio
        and row.get("columns", 0) <= policy.key_value_max_columns
        and row.get("rows", 0) >= policy.key_value_min_rows
    )


def looks_like_non_table(row: dict, policy: RoutingPolicy = DEFAULT_POLICY) -> bool:
    if looks_like_key_value_table(row, policy):
        return False

    # OCR output is noisier by nature; a structurally sound OCR grid is still a table.
    if (
        str(row.get("method", "")).startswith("ocr_")
        and row.get("candidate_score", 0) >= 0.55
        and row.get("row_width_consistency", 0) >= 0.75
        and row.get("empty_cell_ratio", 1) <= 0.35
        and row.get("rows", 0) >= 3
        and row.get("columns", 0) >= 3
    ):
        return False

    if row.get("columns", 0) <= 1:
        return True
    if row.get("numeric_body_ratio", 0) < 0.10 and row.get("candidate_score", 0) < 0.50:
        return True
    if row.get("columns", 0) <= 2 and row.get("numeric_body_ratio", 0) < 0.20:
        return True
    if row.get("rows", 0) > 10 and row.get("numeric_body_ratio", 0) < 0.10:
        return True
    return False


def decide_tier(row: dict, policy: RoutingPolicy = DEFAULT_POLICY) -> tuple[str, str]:
    """Return (tier, human-readable reason) for one scored candidate."""
    score = row.get("candidate_score", 0.0)

    if looks_like_key_value_table(row, policy):
        return (
            ACCEPT_KEY_VALUE,
            f"key_value_ratio={row.get('key_value_ratio', 0):.2f} with "
            f"{row.get('columns', 0)} columns: form-style table, judged on its own terms.",
        )

    if looks_like_non_table(row, policy):
        return (
            REJECT,
            f"Fails table-likeness test (columns={row.get('columns', 0)}, "
            f"numeric_body_ratio={row.get('numeric_body_ratio', 0):.2f}): probably running text.",
        )

    if score >= policy.accept_threshold:
        return (
            ACCEPT,
            f"Candidate Score {score:.3f} >= {policy.accept_threshold:.2f}: structurally sound, "
            "correction could only add risk.",
        )

    if (
        score >= policy.rule_threshold
        and row.get("row_width_consistency", 0) >= policy.rule_min_row_consistency
        and row.get("empty_cell_ratio", 1) <= policy.rule_max_empty_ratio
    ):
        return (
            RULE_REPAIR,
            f"Candidate Score {score:.3f} with intact body "
            f"(consistency={row.get('row_width_consistency', 0):.2f}, "
            f"empty={row.get('empty_cell_ratio', 0):.2f}): deterministic repair is enough.",
        )

    if score >= policy.local_threshold:
        return (
            LOCAL_LLM,
            f"Candidate Score {score:.3f} >= {policy.local_threshold:.2f}: moderate damage, "
            "cheap local model attempted first.",
        )

    return (
        FRONTIER_LLM,
        f"Candidate Score {score:.3f} < {policy.local_threshold:.2f}: severe structural failure "
        "needing the strongest available model.",
    )


# ---------------------------------------------------------------------------
# Disagreement escalation (memo refinement 4)
# ---------------------------------------------------------------------------


def _shape_of(row: dict) -> tuple[int, int]:
    return int(row.get("rows", 0)), int(row.get("columns", 0))


def _cell_bag(table) -> set[str]:
    if not table:
        return set()
    bag = set()
    for row in table:
        for cell in row:
            text = " ".join(str(cell).split()).strip().lower()
            if text:
                bag.add(text)
    return bag


def content_overlap(table_a, table_b) -> float:
    """Jaccard overlap of the two candidates' non-empty cell contents.

    Answers "are these two extractions looking at the same table?" — which must be
    settled before "do they agree about its shape?" can mean anything.
    """
    bag_a, bag_b = _cell_bag(table_a), _cell_bag(table_b)
    if not bag_a or not bag_b:
        return 0.0
    return len(bag_a & bag_b) / len(bag_a | bag_b)


def detect_extractor_disagreement(
    candidates: list[dict], policy: RoutingPolicy = DEFAULT_POLICY
) -> tuple[bool, str]:
    """True when two near-equally-scored extractors disagree about the same table.

    The intuition: when two independent extractors both find the page plausible but
    produce different geometries *for the same content*, at least one is wrong and the
    Candidate Score cannot tell which. That ambiguity is itself evidence of damage,
    and it costs nothing to compute.

    The content-overlap gate is what makes this usable on real pages. A statistical
    report page routinely holds several distinct tables, and comparing candidate 1
    against candidate 2 of the same page would otherwise flag every such page.
    """
    usable = [
        row
        for row in candidates
        if row.get("tier") not in (REJECT,) and row.get("rows", 0) >= 2
    ]
    if len(usable) < 2:
        return False, ""

    usable = sorted(usable, key=lambda r: r.get("candidate_score", 0.0), reverse=True)
    best = usable[0]
    best_shape = _shape_of(best)
    best_table = best.get("table")

    for rival in usable[1:]:
        gap = best.get("candidate_score", 0.0) - rival.get("candidate_score", 0.0)
        if gap > policy.disagreement_score_window:
            break

        if policy.disagreement_require_distinct_methods and rival.get(
            "method"
        ) == best.get("method"):
            continue

        rival_table = rival.get("table")
        overlap = None
        if best_table is not None and rival_table is not None:
            overlap = content_overlap(best_table, rival_table)
            if overlap < policy.disagreement_min_content_overlap:
                continue

        rival_shape = _shape_of(rival)
        shape_gap = max(
            abs(best_shape[0] - rival_shape[0]), abs(best_shape[1] - rival_shape[1])
        )
        if shape_gap >= policy.disagreement_min_shape_gap:
            overlap_note = f", {overlap:.0%} content overlap" if overlap is not None else ""
            return True, (
                f"{best.get('method')} {best_shape[0]}x{best_shape[1]} and "
                f"{rival.get('method')} {rival_shape[0]}x{rival_shape[1]} scored within "
                f"{gap:.3f}{overlap_note} but disagree on shape."
            )
    return False, ""


def escalate_one_tier(tier: str) -> str:
    """Move one step right along the correction ladder; terminal tiers are unchanged."""
    if tier not in CASCADE_LADDER:
        return tier
    index = CASCADE_LADDER.index(tier)
    if index + 1 >= len(CASCADE_LADDER):
        return tier
    return CASCADE_LADDER[index + 1]


def apply_disagreement_escalation(
    selected_tier: str, candidates: list[dict], policy: RoutingPolicy = DEFAULT_POLICY
) -> tuple[str, str]:
    """Detect extractor disagreement and, if enabled, bump one tier.

    Detection always runs so the flag can be reported; only the escalation is gated
    by the policy. An accepted table is never pushed past free rule repair, so
    disagreement can never by itself cause paid model spend.
    """
    if selected_tier in (REJECT, ACCEPT_KEY_VALUE, OCR_REQUIRED):
        return selected_tier, ""

    disagrees, reason = detect_extractor_disagreement(candidates, policy)
    if not disagrees:
        return selected_tier, ""

    if not policy.disagreement_enabled:
        return selected_tier, f"Disagreement flagged (escalation disabled): {reason}"

    if selected_tier == ACCEPT:
        return RULE_REPAIR, f"Disagreement escalation: {reason}"

    return escalate_one_tier(selected_tier), f"Disagreement escalation: {reason}"
