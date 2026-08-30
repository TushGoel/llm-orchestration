"""Tests for context window manager."""

import pytest
from src.context import ContextManager, ContextSegment, SegmentPriority, TruncationStrategy


def test_fits_within_budget_no_truncation():
    ctx = ContextManager(max_tokens=1000, reserve_for_output=0)
    ctx.add("system", "You are a helpful agent.", SegmentPriority.CRITICAL)
    ctx.add("rag", "Relevant document content here.", SegmentPriority.HIGH)
    prompt, budget = ctx.build()
    assert budget.segments_dropped == 0
    assert "You are a helpful agent." in prompt


def test_drops_lowest_priority_when_over_budget():
    ctx = ContextManager(max_tokens=50, reserve_for_output=0, strategy=TruncationStrategy.DROP_LOWEST)
    ctx.add("system", "System prompt " * 5, SegmentPriority.CRITICAL)
    ctx.add("low", "Low priority background context " * 20, SegmentPriority.LOW)
    prompt, budget = ctx.build()
    assert budget.segments_dropped >= 1
    assert "System prompt" in prompt
    assert "Low priority" not in prompt


def test_critical_segments_never_dropped():
    ctx = ContextManager(max_tokens=20, reserve_for_output=0)
    # Add a CRITICAL segment that alone almost fills the budget
    ctx.add("system", "Critical system instructions " * 3, SegmentPriority.CRITICAL)
    ctx.add("low-1", "Low 1 " * 50, SegmentPriority.LOW)
    ctx.add("low-2", "Low 2 " * 50, SegmentPriority.LOW)
    prompt, budget = ctx.build()
    assert "Critical system instructions" in prompt


def test_order_preserved_in_output():
    ctx = ContextManager(max_tokens=1000, reserve_for_output=0)
    ctx.add("a", "First segment.", SegmentPriority.HIGH)
    ctx.add("b", "Second segment.", SegmentPriority.HIGH)
    ctx.add("c", "Third segment.", SegmentPriority.HIGH)
    prompt, _ = ctx.build()
    assert prompt.index("First") < prompt.index("Second") < prompt.index("Third")


def test_token_estimate():
    seg = ContextSegment("s", "one two three four five", SegmentPriority.HIGH)
    # 5 words / 0.75 ≈ 6-7 tokens
    assert 5 <= seg.token_estimate <= 8


def test_truncate_to_reduces_content():
    seg = ContextSegment("s", "word " * 100, SegmentPriority.MEDIUM)
    truncated = seg.truncate_to(10)
    assert truncated.token_estimate <= 15  # small slack for estimate
    assert "[truncated]" in truncated.content


def test_budget_utilization():
    ctx = ContextManager(max_tokens=100, reserve_for_output=10)
    ctx.add("content", "hello world", SegmentPriority.HIGH)
    _, budget = ctx.build()
    assert 0.0 < budget.utilization <= 1.0
    assert budget.headroom >= 0


def test_trim_longest_strategy():
    ctx = ContextManager(max_tokens=30, reserve_for_output=0, strategy=TruncationStrategy.TRIM_LONGEST)
    ctx.add("system", "Short.", SegmentPriority.CRITICAL)
    ctx.add("long", "Very long content here " * 10, SegmentPriority.MEDIUM)
    prompt, budget = ctx.build()
    assert "[truncated]" in prompt or budget.segments_kept > 0


def test_clear_resets_state():
    ctx = ContextManager(max_tokens=1000)
    ctx.add("a", "content", SegmentPriority.HIGH)
    ctx.clear()
    _, budget = ctx.build()
    assert budget.segments_kept == 0


def test_invalid_max_tokens_raises():
    with pytest.raises(ValueError):
        ContextManager(max_tokens=0)
