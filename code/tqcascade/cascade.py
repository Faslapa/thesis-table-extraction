"""The cascade orchestrator.

This is where the memo's first refinement lives: routing assigns a *starting* tier,
not a final one. A tier whose output fails validation escalates to the next tier
rather than falling straight to a human. Only when the ladder is exhausted does a
table become an analyst's problem.

    accept ─────────────────────────────► done (no model ever runs)
    rule ──fail──► local ──fail──► frontier ──fail──► human

Two self-checks decide "fail", and neither needs ground truth:

* faithfulness — the correction must not invent, drop or alter values (validation.py)
* non-regression — the correction must not make the table structurally worse than it
  already was, measured by the same TQI the router used
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .correctors import CorrectionOutcome, NullCorrector, RuleCorrector
from .metrics import candidate_score_for, score_table
from .routing import (
    ACCEPT,
    ACCEPT_KEY_VALUE,
    CASCADE_LADDER,
    FRONTIER_LLM,
    HUMAN_REVIEW,
    LOCAL_LLM,
    OCR_REQUIRED,
    REJECT,
    RULE_REPAIR,
    RoutingPolicy,
    DEFAULT_POLICY,
    apply_disagreement_escalation,
    decide_tier,
)
from .validation import DEFAULT_VALIDATION, ValidationConfig, validate_correction

TERMINAL_TIERS = (ACCEPT, ACCEPT_KEY_VALUE, REJECT, OCR_REQUIRED)


@dataclass
class TierAttempt:
    tier: str
    backend: str
    succeeded: bool
    validation_passed: bool
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str = ""
    latency_seconds: float = 0.0
    cost: float = 0.0
    tqi_before: float = 0.0
    tqi_after: float = 0.0

    def as_dict(self) -> dict:
        return {
            "tier": self.tier,
            "backend": self.backend,
            "succeeded": self.succeeded,
            "validation_passed": self.validation_passed,
            "failures": "; ".join(self.failures),
            "notes": "; ".join(self.notes),
            "error": self.error,
            "latency_seconds": self.latency_seconds,
            "cost": self.cost,
            "tqi_before": self.tqi_before,
            "tqi_after": self.tqi_after,
        }


@dataclass
class CascadeResult:
    initial_tier: str
    final_tier: str
    routing_reason: str
    disagreement_reason: str
    table: list[list[str]]
    source_table: list[list[str]]
    attempts: list[TierAttempt] = field(default_factory=list)
    monetary_cost: float = 0.0
    total_latency: float = 0.0
    corrected: bool = False

    @property
    def escalated(self) -> bool:
        return len(self.attempts) > 1

    @property
    def reached_human(self) -> bool:
        return self.final_tier == HUMAN_REVIEW

    def as_dict(self) -> dict:
        return {
            "initial_tier": self.initial_tier,
            "final_tier": self.final_tier,
            "routing_reason": self.routing_reason,
            "disagreement_reason": self.disagreement_reason,
            "tiers_attempted": " -> ".join(a.tier for a in self.attempts) or "(none)",
            "attempt_count": len(self.attempts),
            "escalated": self.escalated,
            "corrected": self.corrected,
            "reached_human": self.reached_human,
            "monetary_cost": round(self.monetary_cost, 4),
            "total_latency_seconds": round(self.total_latency, 3),
        }


@dataclass
class CascadeConfig:
    policy: RoutingPolicy = DEFAULT_POLICY
    validation: ValidationConfig = DEFAULT_VALIDATION
    #: Reject a correction that lowers TQI by more than this much.
    quality_regression_tolerance: float = 0.02
    require_quality_non_regression: bool = True
    #: A repair tier that changes nothing has not repaired anything.
    escalate_on_noop_repair: bool = True


class Cascade:
    """Runs one table through the correction ladder."""

    def __init__(
        self,
        rule_corrector=None,
        local_corrector=None,
        frontier_corrector=None,
        config: CascadeConfig | None = None,
    ):
        self.config = config or CascadeConfig()
        self.correctors = {
            RULE_REPAIR: rule_corrector or RuleCorrector(),
            LOCAL_LLM: local_corrector or NullCorrector("local_llm"),
            FRONTIER_LLM: frontier_corrector or NullCorrector("frontier_llm"),
        }

    # -- routing ------------------------------------------------------------

    def route(self, candidates: list[dict]) -> tuple[dict, str, str, str]:
        """Choose the best candidate and its starting tier.

        Returns (selected_candidate, tier, routing_reason, disagreement_reason).
        """
        policy = self.config.policy
        scored = []
        for candidate in candidates:
            tier, reason = decide_tier(candidate, policy)
            scored.append({**candidate, "tier": tier, "tier_reason": reason})

        selectable = [c for c in scored if c["tier"] != REJECT]
        pool = selectable or scored
        best = max(pool, key=lambda c: c.get("candidate_score", 0.0))

        tier = best["tier"]
        reason = best["tier_reason"]
        tier_after, disagreement_reason = apply_disagreement_escalation(tier, scored, policy)
        return best, tier_after, reason, disagreement_reason

    # -- correction ladder --------------------------------------------------

    def _evaluate_attempt(
        self, outcome: CorrectionOutcome, source_table, tier: str
    ) -> tuple[bool, list[str], float, float]:
        """Decide whether a correction is acceptable. Returns (ok, failures, tqi_before, tqi_after)."""
        tqi_before = score_table(source_table)["table_quality_index"]

        if not outcome.succeeded:
            return False, [outcome.error or "Backend returned no table."], tqi_before, 0.0

        tqi_after = score_table(outcome.table)["table_quality_index"]

        result = validate_correction(outcome.table, source_table, self.config.validation)
        failures = list(result.failures)

        if (
            self.config.require_quality_non_regression
            and tqi_after < tqi_before - self.config.quality_regression_tolerance
        ):
            failures.append(
                f"Structural quality regressed: TQI {tqi_before:.3f} -> {tqi_after:.3f}."
            )

        if (
            self.config.escalate_on_noop_repair
            and tier == RULE_REPAIR
            and not outcome.notes
        ):
            failures.append("No deterministic rule applied; table is unchanged.")

        return (not failures), failures, tqi_before, tqi_after

    def _try_free_rules(self, result: "CascadeResult", table) -> None:
        """Apply deterministic repair to an accepted table, keeping it only if safe."""
        corrector = self.correctors.get(RULE_REPAIR)
        if corrector is None:
            return
        outcome = corrector.correct(table, context={"tier": ACCEPT})
        if not outcome.succeeded or not outcome.notes:
            return

        ok, failures, tqi_before, tqi_after = self._evaluate_attempt(
            outcome, table, RULE_REPAIR
        )
        result.attempts.append(
            TierAttempt(
                tier=RULE_REPAIR,
                backend=getattr(corrector, "name", "rule"),
                succeeded=True,
                validation_passed=ok,
                failures=failures,
                notes=outcome.notes,
                latency_seconds=outcome.latency_seconds,
                cost=0.0,
                tqi_before=round(tqi_before, 4),
                tqi_after=round(tqi_after, 4),
            )
        )
        result.total_latency += outcome.latency_seconds
        if ok:
            result.table = outcome.table
            result.corrected = True

    def run(self, candidates: list[dict], source_table=None) -> CascadeResult:
        """Route and, if needed, correct one page's table."""
        policy = self.config.policy
        best, tier, reason, disagreement_reason = self.route(candidates)
        table = source_table if source_table is not None else best.get("table", [])

        result = CascadeResult(
            initial_tier=tier,
            final_tier=tier,
            routing_reason=reason,
            disagreement_reason=disagreement_reason,
            table=table,
            source_table=table,
        )

        if tier in TERMINAL_TIERS:
            result.monetary_cost = policy.cost_of(tier)
            # An accepted table may still carry damage a free deterministic rule can
            # remove. Offering it to the rule tier costs nothing and is kept only if
            # a rule actually fired and the result validates.
            if tier == ACCEPT and policy.rules_on_accept:
                self._try_free_rules(result, table)
            return result

        start_index = CASCADE_LADDER.index(tier) if tier in CASCADE_LADDER else 0
        current_table = table

        for ladder_tier in CASCADE_LADDER[start_index:]:
            if ladder_tier == HUMAN_REVIEW:
                result.final_tier = HUMAN_REVIEW
                result.monetary_cost += policy.cost_of(HUMAN_REVIEW)
                return result

            corrector = self.correctors.get(ladder_tier) or NullCorrector(ladder_tier)
            outcome = corrector.correct(current_table, context={"tier": ladder_tier})
            ok, failures, tqi_before, tqi_after = self._evaluate_attempt(
                outcome, current_table, ladder_tier
            )
            cost = policy.cost_of(ladder_tier)

            attempt = TierAttempt(
                tier=ladder_tier,
                backend=getattr(corrector, "name", "unknown"),
                succeeded=outcome.succeeded,
                validation_passed=ok,
                failures=failures,
                notes=outcome.notes,
                error=outcome.error,
                latency_seconds=outcome.latency_seconds,
                cost=cost,
                tqi_before=round(tqi_before, 4),
                tqi_after=round(tqi_after, 4),
            )
            result.attempts.append(attempt)
            result.monetary_cost += cost
            result.total_latency += outcome.latency_seconds

            if ok:
                result.table = outcome.table
                result.final_tier = ladder_tier
                result.corrected = True
                return result

            if not policy.escalate_on_validation_failure:
                result.final_tier = HUMAN_REVIEW
                result.monetary_cost += policy.cost_of(HUMAN_REVIEW)
                return result

            # A rule tier that failed still leaves the table as it was; an LLM tier
            # that failed must not pass its bad output down the ladder either.
            # The next tier always sees the original extraction.

        result.final_tier = HUMAN_REVIEW
        result.monetary_cost += policy.cost_of(HUMAN_REVIEW)
        return result


def score_candidate_row(table, method: str, page: int = 0, table_index: int = 1) -> dict:
    """Build the scored-candidate dict the router expects from a raw table."""
    scores = score_table(table)
    return {
        "page": page,
        "method": method,
        "table_index": table_index,
        **scores,
        "candidate_score": candidate_score_for(scores, method),
        "table": table,
    }
