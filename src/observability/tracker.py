"""
Observability tracker — latency, token usage, cost, and error rates per provider.

In production, emit these metrics to CloudWatch/Datadog/Prometheus.
The gateway should never be a black box — every call is measured.
"""

from dataclasses import dataclass, field
from typing import Optional
from ..providers.base import LLMResponse


# Approximate cost per 1K tokens (update with current pricing)
COST_PER_1K_TOKENS: dict[str, float] = {
    "claude-3-5-sonnet": 0.003,
    "claude-3-haiku": 0.00025,
    "gpt-4o": 0.005,
    "gpt-4o-mini": 0.00015,
    "default": 0.002,
}


@dataclass
class ProviderStats:
    provider: str
    total_requests: int = 0
    total_errors: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0

    @property
    def error_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.total_errors / self.total_requests

    @property
    def avg_latency_ms(self) -> float:
        successful = self.total_requests - self.total_errors
        if successful == 0:
            return 0.0
        return self.total_latency_ms / successful

    @property
    def avg_tokens_per_request(self) -> float:
        successful = self.total_requests - self.total_errors
        if successful == 0:
            return 0.0
        return (self.total_input_tokens + self.total_output_tokens) / successful


class ObservabilityTracker:
    """
    Tracks per-provider metrics: latency, tokens, cost, error rates.

    Call record_success() or record_error() after every LLM invocation.
    Use summary() to get a snapshot for dashboards or alerting.
    """

    def __init__(self) -> None:
        self._stats: dict[str, ProviderStats] = {}

    def _get_or_create(self, provider: str) -> ProviderStats:
        if provider not in self._stats:
            self._stats[provider] = ProviderStats(provider=provider)
        return self._stats[provider]

    def record_success(self, response: LLMResponse) -> None:
        stats = self._get_or_create(response.provider)
        stats.total_requests += 1
        stats.total_input_tokens += response.input_tokens
        stats.total_output_tokens += response.output_tokens
        stats.total_latency_ms += response.latency_ms

        rate = COST_PER_1K_TOKENS.get(response.model, COST_PER_1K_TOKENS["default"])
        stats.total_cost_usd += (response.total_tokens / 1000) * rate

    def record_error(self, provider: str) -> None:
        stats = self._get_or_create(provider)
        stats.total_requests += 1
        stats.total_errors += 1

    def get_stats(self, provider: Optional[str] = None) -> dict:
        if provider:
            s = self._stats.get(provider)
            return vars(s) if s else {}
        return {name: vars(s) for name, s in self._stats.items()}

    def summary(self) -> str:
        lines = ["LLM Gateway — Provider Summary", "─" * 50]
        for name, s in self._stats.items():
            lines.append(
                f"  {name}: {s.total_requests} reqs | "
                f"p50={s.avg_latency_ms:.0f}ms | "
                f"err={s.error_rate:.1%} | "
                f"${s.total_cost_usd:.4f}"
            )
        return "\n".join(lines)
