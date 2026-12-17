"""TQ-Cascade: quality-aware, cost-aware LLM post-correction for extracted PDF tables.

Public surface:

    from tqcascade import Cascade, RoutingPolicy, score_table, teds

Modules:
    metrics     TQI / Candidate Score (routing signals) and TEDS / GriTS (evaluation)
    routing     tier definitions, thresholds, disagreement escalation
    validation  ground-truth-free faithfulness checks on a correction
    correctors  rule / local-LLM / frontier-LLM backends
    cascade     the escalation orchestrator
    benchmark   synthetic corruption benchmark with known ground truth
    extract     multi-strategy extraction from real PDFs
"""

from .cascade import Cascade, CascadeConfig, CascadeResult, score_candidate_row
from .correctors import (
    NullCorrector,
    OllamaCorrector,
    OpenAICorrector,
    RuleCorrector,
    ollama_available,
)
from .metrics import (
    candidate_score_for,
    cell_content_f1,
    evaluate_against_truth,
    grits_con,
    numeric_preservation,
    score_table,
    spearman,
    teds,
)
from .routing import (
    ACCEPT,
    ACCEPT_KEY_VALUE,
    FRONTIER_LLM,
    HUMAN_REVIEW,
    LOCAL_LLM,
    OCR_REQUIRED,
    REJECT,
    RULE_REPAIR,
    TIER_LABELS,
    RoutingPolicy,
    decide_tier,
)
from .validation import ValidationConfig, validate_correction

__all__ = [
    "Cascade",
    "CascadeConfig",
    "CascadeResult",
    "score_candidate_row",
    "RuleCorrector",
    "OllamaCorrector",
    "OpenAICorrector",
    "NullCorrector",
    "ollama_available",
    "score_table",
    "candidate_score_for",
    "teds",
    "grits_con",
    "cell_content_f1",
    "numeric_preservation",
    "evaluate_against_truth",
    "spearman",
    "RoutingPolicy",
    "decide_tier",
    "TIER_LABELS",
    "ACCEPT",
    "ACCEPT_KEY_VALUE",
    "RULE_REPAIR",
    "LOCAL_LLM",
    "FRONTIER_LLM",
    "HUMAN_REVIEW",
    "REJECT",
    "OCR_REQUIRED",
    "validate_correction",
    "ValidationConfig",
]
