"""Abstract provider interface — swap LLM backends without changing application code."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMRequest:
    prompt: str
    model: str
    max_tokens: int = 1024
    temperature: float = 0.0
    system_prompt: Optional[str] = None


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMProvider(ABC):
    """
    Abstract base for all LLM providers.

    Implement this interface to add a new provider (Bedrock, OpenAI,
    Anthropic, Cohere, etc.) without changing routing or observability logic.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier used in routing and observability."""

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send a completion request and return a structured response."""

    @abstractmethod
    def is_available(self) -> bool:
        """Health check — used by router to skip unavailable providers."""

    def supports_model(self, model: str) -> bool:
        """Override to restrict which models this provider handles."""
        return True
