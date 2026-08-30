"""
LLM Gateway — the unified entry point for all LLM requests.

Wires together: routing, RAG context injection, observability, and
audit logging. Application code calls gateway.complete() and gets
back a response without knowing which provider served it.
"""

from typing import Optional
from .providers.base import LLMRequest, LLMResponse
from .router import Router, RoutingStrategy
from .rag.retriever import InMemoryRetriever
from .observability.tracker import ObservabilityTracker
from .cache import SemanticCache


class LLMGateway:
    """
    Production LLM Gateway.

    Features:
    - Multi-provider routing with failover
    - RAG context injection (optional, per-request)
    - Per-provider observability: latency, tokens, cost, error rates
    - Audit trail: every request logged with provider, model, token usage
    - Grounding: system prompt injection to reduce hallucination

    Usage:
        gateway = LLMGateway()
        gateway.register_provider(bedrock_provider, priority=1)
        gateway.register_provider(openai_provider, priority=2)  # fallback

        response = gateway.complete(
            prompt="What caused the deployment failure?",
            model="claude-3-5-sonnet",
            use_rag=True,
        )
    """

    def __init__(
        self,
        strategy: RoutingStrategy = RoutingStrategy.FAILOVER,
        default_system_prompt: Optional[str] = None,
        semantic_cache: Optional[SemanticCache] = None,
    ) -> None:
        self._router = Router(strategy=strategy)
        self._retriever = InMemoryRetriever()
        self._tracker = ObservabilityTracker()
        self._default_system_prompt = default_system_prompt
        self._cache = semantic_cache  # None = caching disabled
        self._audit_log: list[dict] = []

    def register_provider(self, provider, priority: int = 1) -> None:
        self._router.register(provider, priority=priority)

    def add_knowledge(self, doc_id: str, content: str, metadata: dict = None) -> None:
        """Add a document to the RAG knowledge base."""
        from .rag.retriever import Document
        self._retriever.add_document(
            Document(doc_id=doc_id, content=content, metadata=metadata or {})
        )

    def complete(
        self,
        prompt: str,
        model: str = "claude-3-5-sonnet",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
        use_rag: bool = False,
        rag_top_k: int = 3,
    ) -> LLMResponse:
        """
        Complete a prompt using the best available LLM provider.

        Args:
            prompt: The user prompt.
            model: Model identifier — router selects the provider that supports it.
            use_rag: If True, retrieve relevant context and inject into prompt.
            rag_top_k: Number of documents to retrieve.
        """
        final_prompt = prompt

        # Semantic cache: return cached response for near-duplicate prompts
        if self._cache is not None:
            cached = self._cache.get(prompt)
            if cached is not None:
                self._audit_log.append({
                    "provider": "cache",
                    "model": model,
                    "cache_hit": True,
                    "original_prompt": cached.prompt,
                    "similarity_hit": True,
                })
                from .providers.base import LLMResponse
                return LLMResponse(
                    content=cached.response,
                    provider="cache",
                    model=model,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0.0,
                )

        # RAG: retrieve and inject context
        if use_rag and len(self._retriever) > 0:
            context = self._retriever.retrieve(prompt, top_k=rag_top_k)
            if context.documents:
                final_prompt = (
                    f"{context.format_for_prompt()}\n\n"
                    f"Question: {prompt}"
                )

        request = LLMRequest(
            prompt=final_prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system_prompt=system_prompt or self._default_system_prompt,
        )

        try:
            response = self._router.route(request)
            self._tracker.record_success(response)
            # Store in semantic cache for future near-duplicate prompts
            if self._cache is not None:
                self._cache.put(prompt, response.content, model=model)
            self._audit_log.append({
                "provider": response.provider,
                "model": model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
                "rag_used": use_rag,
                "cache_hit": False,
                "success": True,
            })
            return response
        except Exception as exc:
            for provider_name in self._router.available_providers():
                self._tracker.record_error(provider_name)
            self._audit_log.append({"error": str(exc), "success": False})
            raise

    def stats_summary(self) -> str:
        return self._tracker.summary()

    def audit_log(self) -> list[dict]:
        return list(self._audit_log)
