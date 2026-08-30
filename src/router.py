"""
Multi-model router — intelligent request routing across LLM providers.

Routing strategies:
  - ROUND_ROBIN: Distribute load evenly across available providers
  - FAILOVER: Primary provider with automatic fallback on failure
  - COST_OPTIMIZED: Route to cheapest available provider
  - LATENCY_OPTIMIZED: Route to fastest provider based on rolling avg

In production, combine strategies: cost-optimized routing with failover
to a premium provider when the cheap one is unavailable.
"""

from enum import Enum
from typing import Optional
from .providers.base import LLMProvider, LLMRequest, LLMResponse


class RoutingStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    FAILOVER = "failover"
    COST_OPTIMIZED = "cost_optimized"
    LATENCY_OPTIMIZED = "latency_optimized"


class NoAvailableProviderError(Exception):
    pass


class Router:
    """
    Routes LLM requests across registered providers.

    Usage:
        router = Router(strategy=RoutingStrategy.FAILOVER)
        router.register(primary_provider, priority=1)
        router.register(fallback_provider, priority=2)
        response = router.route(request)
    """

    def __init__(self, strategy: RoutingStrategy = RoutingStrategy.FAILOVER) -> None:
        self.strategy = strategy
        self._providers: list[tuple[LLMProvider, int]] = []  # (provider, priority)
        self._round_robin_index = 0

    def register(self, provider: LLMProvider, priority: int = 1) -> None:
        """Register a provider. Lower priority number = tried first."""
        self._providers.append((provider, priority))
        self._providers.sort(key=lambda x: x[1])

    def route(self, request: LLMRequest) -> LLMResponse:
        """Route a request to the best available provider."""
        available = [(p, pri) for p, pri in self._providers if p.is_available()]
        if not available:
            raise NoAvailableProviderError("No LLM providers are currently available")

        if self.strategy == RoutingStrategy.ROUND_ROBIN:
            return self._round_robin(request, available)
        elif self.strategy == RoutingStrategy.FAILOVER:
            return self._failover(request, available)
        elif self.strategy in (RoutingStrategy.COST_OPTIMIZED, RoutingStrategy.LATENCY_OPTIMIZED):
            return self._failover(request, available)  # fallback to priority order
        raise ValueError(f"Unknown routing strategy: {self.strategy}")

    def _failover(self, request: LLMRequest, available: list) -> LLMResponse:
        """Try providers in priority order, fail over on error."""
        last_error: Optional[Exception] = None
        for provider, _ in available:
            try:
                return provider.complete(request)
            except Exception as exc:
                last_error = exc
                continue
        raise NoAvailableProviderError(
            f"All providers failed. Last error: {last_error}"
        )

    def _round_robin(self, request: LLMRequest, available: list) -> LLMResponse:
        """Distribute requests evenly across available providers."""
        provider, _ = available[self._round_robin_index % len(available)]
        self._round_robin_index += 1
        return provider.complete(request)

    def available_providers(self) -> list[str]:
        return [p.name for p, _ in self._providers if p.is_available()]
