"""
Per-caller spend tracking and budget enforcement.

Problem: multiple teams share one LLM gateway. Without per-caller tracking,
you have no visibility into who is spending what — and no way to enforce
team budgets or do cost chargeback.

Design:
  - Track tokens and cost per caller_id (team, service, or user)
  - Enforce a configurable hard budget per caller (raises on exceed)
  - Soft budget warning at a configurable threshold
  - Export per-caller cost report for chargeback / dashboards

Usage:
    tracker = SpendTracker()
    tracker.set_budget("team-search", budget_usd=50.0, warn_at=0.8)

    # Record spend after each LLM call
    tracker.record("team-search", model="claude-3-5-sonnet",
                   input_tokens=500, output_tokens=200)

    report = tracker.report("team-search")
    print(report)
    # team-search | spent=$0.0021 | budget=$50.00 | utilization=0.0%

    # Raises BudgetExceededError if over budget
    tracker.check_budget("team-search")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# Approximate cost per 1K tokens — keep in sync with observability/tracker.py
_COST_PER_1K: dict[str, float] = {
    "claude-3-5-sonnet": 0.003,
    "claude-3-haiku": 0.00025,
    "gpt-4o": 0.005,
    "gpt-4o-mini": 0.00015,
    "default": 0.002,
}


class BudgetExceededError(Exception):
    """Raised when a caller has exceeded their configured spend budget."""


@dataclass
class CallerBudget:
    caller_id: str
    budget_usd: float
    warn_threshold: float = 0.8   # warn when budget utilization exceeds this


@dataclass
class CallerSpend:
    caller_id: str
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_requests: int = 0
    requests_by_model: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def avg_cost_per_request(self) -> float:
        return self.total_cost_usd / self.total_requests if self.total_requests else 0.0


class SpendTracker:
    """
    Tracks per-caller token usage and cost. Enforces budget limits.

    Integrates with LLMGateway: call record() after every successful completion,
    check_budget() before routing (or let the gateway call it automatically).
    """

    def __init__(self) -> None:
        self._spend: dict[str, CallerSpend] = {}
        self._budgets: dict[str, CallerBudget] = {}

    def set_budget(
        self,
        caller_id: str,
        budget_usd: float,
        warn_at: float = 0.8,
    ) -> None:
        """Set a hard spend limit for a caller. warn_at triggers a warning log before the limit."""
        self._budgets[caller_id] = CallerBudget(
            caller_id=caller_id,
            budget_usd=budget_usd,
            warn_threshold=warn_at,
        )

    def record(
        self,
        caller_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> CallerSpend:
        """Record spend for a completed LLM call."""
        if caller_id not in self._spend:
            self._spend[caller_id] = CallerSpend(caller_id=caller_id)

        spend = self._spend[caller_id]
        spend.total_requests += 1
        spend.total_input_tokens += input_tokens
        spend.total_output_tokens += output_tokens
        spend.requests_by_model[model] = spend.requests_by_model.get(model, 0) + 1

        rate = _COST_PER_1K.get(model, _COST_PER_1K["default"])
        cost = ((input_tokens + output_tokens) / 1000) * rate
        spend.total_cost_usd += cost

        return spend

    def check_budget(self, caller_id: str) -> Optional[str]:
        """
        Check whether caller is within budget.

        Returns a warning string if approaching limit (>= warn_threshold),
        None if well within budget.
        Raises BudgetExceededError if budget is exceeded.
        """
        budget = self._budgets.get(caller_id)
        if budget is None:
            return None  # no budget set — unlimited

        spend = self._spend.get(caller_id)
        if spend is None:
            return None  # no spend yet

        utilization = spend.total_cost_usd / budget.budget_usd if budget.budget_usd > 0 else 0.0

        if utilization >= 1.0:
            raise BudgetExceededError(
                f"Caller '{caller_id}' has exceeded budget: "
                f"${spend.total_cost_usd:.4f} spent of ${budget.budget_usd:.2f} limit."
            )

        if utilization >= budget.warn_threshold:
            return (
                f"WARNING: '{caller_id}' at {utilization:.0%} of ${budget.budget_usd:.2f} budget "
                f"(${spend.total_cost_usd:.4f} spent)"
            )

        return None

    def get_spend(self, caller_id: str) -> Optional[CallerSpend]:
        return self._spend.get(caller_id)

    def report(self, caller_id: Optional[str] = None) -> str:
        """Human-readable spend report — all callers or one specific caller."""
        if caller_id:
            return self._format_caller(caller_id)
        if not self._spend:
            return "SpendTracker | no spend recorded"
        lines = ["SpendTracker | Per-Caller Cost Report", "─" * 50]
        for cid in sorted(self._spend):
            lines.append(self._format_caller(cid))
        return "\n".join(lines)

    def _format_caller(self, caller_id: str) -> str:
        spend = self._spend.get(caller_id)
        if not spend:
            return f"{caller_id} | no spend recorded"

        budget = self._budgets.get(caller_id)
        budget_str = (
            f"budget=${budget.budget_usd:.2f} | "
            f"utilization={spend.total_cost_usd / budget.budget_usd:.1%}"
            if budget else "no budget set"
        )
        return (
            f"{caller_id} | "
            f"spent=${spend.total_cost_usd:.4f} | {budget_str} | "
            f"requests={spend.total_requests} | "
            f"tokens={spend.total_tokens:,}"
        )

    def all_callers(self) -> list[str]:
        return sorted(self._spend.keys())
