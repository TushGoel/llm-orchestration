"""
Mock provider for testing and local development.

Use this to develop and test routing logic without real LLM API calls.
Replace with BedrockProvider or OpenAIProvider in production.
"""

import time
from .base import LLMProvider, LLMRequest, LLMResponse


class MockProvider(LLMProvider):
    """
    Deterministic mock provider — returns predictable responses for testing.

    Args:
        name: Provider identifier.
        latency_ms: Simulated response latency.
        should_fail: If True, raises on every call (simulates outage).
    """

    def __init__(
        self,
        name: str = "mock",
        latency_ms: float = 50.0,
        should_fail: bool = False,
    ) -> None:
        self._name = name
        self._latency_ms = latency_ms
        self._should_fail = should_fail
        self._call_count = 0

    @property
    def name(self) -> str:
        return self._name

    def complete(self, request: LLMRequest) -> LLMResponse:
        if self._should_fail:
            raise RuntimeError(f"Provider '{self._name}' is unavailable")

        time.sleep(self._latency_ms / 1000)
        self._call_count += 1

        response_text = f"[{self._name}] Response to: {request.prompt[:50]}..."
        return LLMResponse(
            content=response_text,
            model=request.model,
            provider=self._name,
            input_tokens=len(request.prompt.split()),
            output_tokens=len(response_text.split()),
            latency_ms=self._latency_ms,
        )

    def is_available(self) -> bool:
        return not self._should_fail

    @property
    def call_count(self) -> int:
        return self._call_count
