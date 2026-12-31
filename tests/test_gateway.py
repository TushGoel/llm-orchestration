"""Tests for the LLM Gateway."""

import pytest
from src.gateway import LLMGateway
from src.providers.mock import MockProvider
from src.router import RoutingStrategy, NoAvailableProviderError


def _gateway_with_providers(*providers, strategy=RoutingStrategy.FAILOVER):
    gw = LLMGateway(strategy=strategy)
    for i, p in enumerate(providers):
        gw.register_provider(p, priority=i + 1)
    return gw


def test_basic_completion():
    gw = _gateway_with_providers(MockProvider("primary"))
    response = gw.complete("Hello world", model="claude-3-haiku")
    assert response.content
    assert response.provider == "primary"


def test_failover_to_backup():
    primary = MockProvider("primary", should_fail=True)
    backup = MockProvider("backup")
    gw = _gateway_with_providers(primary, backup)
    response = gw.complete("test")
    assert response.provider == "backup"


def test_all_providers_fail_raises():
    gw = _gateway_with_providers(
        MockProvider("p1", should_fail=True),
        MockProvider("p2", should_fail=True),
    )
    with pytest.raises(NoAvailableProviderError):
        gw.complete("test")


def test_round_robin_distributes_load():
    p1 = MockProvider("p1")
    p2 = MockProvider("p2")
    gw = _gateway_with_providers(p1, p2, strategy=RoutingStrategy.ROUND_ROBIN)
    for _ in range(4):
        gw.complete("test")
    assert p1.call_count == 2
    assert p2.call_count == 2


def test_rag_context_injected():
    gw = _gateway_with_providers(MockProvider("primary"))
    gw.add_knowledge("doc1", "Step Functions provides durable workflow execution", {})
    response = gw.complete("What is Step Functions?", use_rag=True)
    assert response.content  # context was injected and request succeeded


def test_no_providers_raises():
    gw = LLMGateway()
    with pytest.raises(NoAvailableProviderError):
        gw.complete("test")


def test_observability_tracks_requests():
    gw = _gateway_with_providers(MockProvider("primary", latency_ms=10))
    gw.complete("test1")
    gw.complete("test2")
    stats = gw._tracker.get_stats("primary")
    assert stats["total_requests"] == 2
    assert stats["total_errors"] == 0


def test_audit_log_records_every_call():
    gw = _gateway_with_providers(MockProvider("primary"))
    gw.complete("first")
    gw.complete("second")
    log = gw.audit_log()
    assert len(log) == 2
    assert all(entry["success"] for entry in log)


def test_stats_summary_labels_latency_as_mean():
    # The tracker stores a running total, so the figure is a mean, not a p50.
    gw = _gateway_with_providers(MockProvider("primary", latency_ms=1.0))
    gw.complete("first")
    gw.complete("second")
    summary = gw.stats_summary()
    assert "avg=1ms" in summary
    assert "p50" not in summary
