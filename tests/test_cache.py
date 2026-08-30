"""Tests for the semantic cache."""

import pytest
from src.cache import SemanticCache, CacheStats


def test_exact_match_is_hit():
    cache = SemanticCache(similarity_threshold=0.90)
    cache.put("What caused the deployment failure?", "Database timeout in us-east-1")
    hit = cache.get("What caused the deployment failure?")
    assert hit is not None
    assert hit.response == "Database timeout in us-east-1"


def test_semantically_similar_prompt_is_hit():
    # threshold=0.60 — "aggressive" semantic cache setting for high-overlap prompts
    cache = SemanticCache(similarity_threshold=0.60)
    cache.put(
        "What caused the deployment failure in production today?",
        "Timeout in the database layer",
    )
    # Same key tokens: deployment, failure, production — high TF-IDF overlap
    hit = cache.get("What caused the deployment failure in production?")
    assert hit is not None


def test_unrelated_prompt_is_miss():
    cache = SemanticCache(similarity_threshold=0.90)
    cache.put("What caused the deployment failure?", "Database timeout")
    miss = cache.get("How do I configure Kubernetes resource limits?")
    assert miss is None


def test_lru_eviction():
    cache = SemanticCache(similarity_threshold=0.99, max_size=3)
    cache.put("prompt-a", "response-a")
    cache.put("prompt-b", "response-b")
    cache.put("prompt-c", "response-c")
    # Access 'a' to make it recently used
    cache.get("prompt-a")
    # Add 'd' — should evict 'b' (oldest unused)
    cache.put("prompt-d", "response-d")
    assert cache.stats.evictions == 1
    assert cache.size() == 3


def test_hit_rate_tracking():
    cache = SemanticCache(similarity_threshold=0.99)
    cache.put("exact prompt", "response")
    cache.get("exact prompt")   # hit
    cache.get("unrelated xyz")  # miss
    assert cache.stats.hits == 1
    assert cache.stats.misses == 1
    assert cache.stats.hit_rate == pytest.approx(0.5)


def test_ttl_expiry():
    import time
    # TTL of 1ms — entry expires before we call get()
    cache = SemanticCache(similarity_threshold=0.99, ttl_seconds=0.001)
    cache.put("old prompt", "old response")
    time.sleep(0.01)  # wait 10x longer than TTL
    hit = cache.get("old prompt")
    assert hit is None


def test_invalid_threshold_raises():
    with pytest.raises(ValueError):
        SemanticCache(similarity_threshold=0.0)
    with pytest.raises(ValueError):
        SemanticCache(similarity_threshold=1.5)


def test_stats_cost_saved():
    cache = SemanticCache(similarity_threshold=0.99)
    cache.put("p", "r")
    cache.get("p")   # hit
    cache.get("p")   # hit
    cache.get("xyz") # miss
    assert cache.stats.hit_rate == pytest.approx(2 / 3)
    assert "API calls saved" in str(cache.stats)
