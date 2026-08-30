"""
Context window manager — fit the most important content within token limits.

Problem: LLMs have a finite context window. In production agent systems,
context grows from: system prompt + RAG documents + conversation history +
tool outputs. When total tokens exceed the model's limit, you need a strategy
to decide what to keep and what to drop.

This module tracks context segments with priorities and applies truncation
strategies to fit within a token budget. The system prompt and recent messages
are never truncated — only lower-priority content is dropped.

Design:
  - Segments have a priority (CRITICAL > HIGH > MEDIUM > LOW)
  - CRITICAL segments (system prompt, latest user message) are never truncated
  - When over budget: drop lowest-priority segments first
  - Within same priority: drop oldest first
  - Token count uses a simple word-based estimate (actual tokenizer optional)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SegmentPriority(int, Enum):
    CRITICAL = 4   # system prompt, current user message — never drop
    HIGH = 3       # recent conversation turns, key RAG results
    MEDIUM = 2     # older conversation turns, secondary RAG results
    LOW = 1        # background context, verbose tool outputs


class TruncationStrategy(str, Enum):
    DROP_LOWEST = "drop_lowest"        # drop whole segments, lowest priority first
    TRIM_LONGEST = "trim_longest"      # trim the longest segment to fit


@dataclass
class ContextSegment:
    name: str
    content: str
    priority: SegmentPriority
    created_at: int = 0                # sequence number for ordering within priority

    @property
    def token_estimate(self) -> int:
        """Approximate token count: ~0.75 words per token (English average)."""
        words = len(self.content.split())
        return max(1, int(words / 0.75))

    def truncate_to(self, max_tokens: int) -> "ContextSegment":
        """Return a copy truncated to approximately max_tokens."""
        if self.token_estimate <= max_tokens:
            return self
        # Estimate words to keep: max_tokens * 0.75 words/token
        max_words = max(1, int(max_tokens * 0.75))
        words = self.content.split()
        truncated = " ".join(words[:max_words]) + " [truncated]"
        return ContextSegment(
            name=self.name,
            content=truncated,
            priority=self.priority,
            created_at=self.created_at,
        )


@dataclass
class ContextBudget:
    used_tokens: int
    total_tokens: int
    segments_kept: int
    segments_dropped: int

    @property
    def utilization(self) -> float:
        return self.used_tokens / self.total_tokens if self.total_tokens > 0 else 0.0

    @property
    def headroom(self) -> int:
        return max(0, self.total_tokens - self.used_tokens)

    def __str__(self) -> str:
        return (
            f"Context: {self.used_tokens}/{self.total_tokens} tokens "
            f"({self.utilization:.0%}) | "
            f"kept={self.segments_kept} dropped={self.segments_dropped} | "
            f"headroom={self.headroom}"
        )


class ContextManager:
    """
    Manages context window segments and enforces a token budget.

    Usage:
        ctx = ContextManager(max_tokens=4096)

        ctx.add("system-prompt", system_prompt, SegmentPriority.CRITICAL)
        ctx.add("rag-result-1", rag_doc_1, SegmentPriority.HIGH)
        ctx.add("rag-result-2", rag_doc_2, SegmentPriority.MEDIUM)
        ctx.add("tool-output", verbose_output, SegmentPriority.LOW)

        prompt, budget = ctx.build()
        # Budget tells you what was kept vs dropped
        print(budget)
        # Context: 3820/4096 tokens (93%) | kept=3 dropped=1 | headroom=276

        response = llm.complete(prompt)
    """

    def __init__(
        self,
        max_tokens: int = 4096,
        strategy: TruncationStrategy = TruncationStrategy.DROP_LOWEST,
        reserve_for_output: int = 512,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.reserve_for_output = reserve_for_output
        self._segments: list[ContextSegment] = []
        self._counter = 0

    @property
    def available_tokens(self) -> int:
        return self.max_tokens - self.reserve_for_output

    def add(
        self,
        name: str,
        content: str,
        priority: SegmentPriority = SegmentPriority.MEDIUM,
    ) -> ContextSegment:
        """Add a segment. Returns the segment (before any truncation)."""
        self._counter += 1
        seg = ContextSegment(
            name=name,
            content=content,
            priority=priority,
            created_at=self._counter,
        )
        self._segments.append(seg)
        return seg

    def total_tokens(self) -> int:
        return sum(s.token_estimate for s in self._segments)

    def build(self) -> tuple[str, ContextBudget]:
        """
        Assemble the final prompt, applying truncation if needed.

        Returns:
            (prompt_text, ContextBudget) — the assembled context and budget stats.
        """
        budget = self.available_tokens
        kept, dropped = self._fit_to_budget(budget)

        prompt = "\n\n".join(s.content for s in kept)
        return prompt, ContextBudget(
            used_tokens=sum(s.token_estimate for s in kept),
            total_tokens=self.max_tokens,
            segments_kept=len(kept),
            segments_dropped=len(dropped),
        )

    def clear(self) -> None:
        self._segments.clear()
        self._counter = 0

    def _fit_to_budget(
        self, budget: int
    ) -> tuple[list[ContextSegment], list[ContextSegment]]:
        if self.strategy == TruncationStrategy.DROP_LOWEST:
            return self._drop_lowest(budget)
        return self._trim_longest(budget)

    def _drop_lowest(
        self, budget: int
    ) -> tuple[list[ContextSegment], list[ContextSegment]]:
        # Sort: highest priority first; within same priority, newest first
        sorted_segs = sorted(
            self._segments,
            key=lambda s: (s.priority, s.created_at),
            reverse=True,
        )
        kept: list[ContextSegment] = []
        dropped: list[ContextSegment] = []
        used = 0

        for seg in sorted_segs:
            if seg.priority == SegmentPriority.CRITICAL:
                kept.append(seg)
                used += seg.token_estimate
            elif used + seg.token_estimate <= budget:
                kept.append(seg)
                used += seg.token_estimate
            else:
                dropped.append(seg)

        # Restore original order for the prompt
        kept_names = {id(s) for s in kept}
        kept_ordered = [s for s in self._segments if id(s) in kept_names]
        return kept_ordered, dropped

    def _trim_longest(
        self, budget: int
    ) -> tuple[list[ContextSegment], list[ContextSegment]]:
        segs = list(self._segments)
        while sum(s.token_estimate for s in segs) > budget:
            # Find the longest non-CRITICAL segment
            candidates = [(i, s) for i, s in enumerate(segs) if s.priority != SegmentPriority.CRITICAL]
            if not candidates:
                break
            longest_idx = max(candidates, key=lambda x: x[1].token_estimate)[0]
            seg = segs[longest_idx]
            target = budget - sum(s.token_estimate for i, s in enumerate(segs) if i != longest_idx)
            if target <= 0:
                segs.pop(longest_idx)
            else:
                segs[longest_idx] = seg.truncate_to(target)
        return segs, []
