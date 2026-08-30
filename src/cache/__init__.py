"""Semantic cache — skip LLM calls for near-duplicate prompts."""

from .semantic_cache import SemanticCache, CacheEntry, CacheStats

__all__ = ["SemanticCache", "CacheEntry", "CacheStats"]
