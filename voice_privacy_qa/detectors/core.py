"""Shared detection primitives, context and candidate types for PII detectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from voice_privacy_qa.models import Finding, RedactionConfig, Word
from voice_privacy_qa.normalize_vi import NumericRun


@dataclass(frozen=True)
class DetectionContext:
    """Precomputed shared context passed to all entity detectors."""

    words: Sequence[Word]
    tokens: tuple[str, ...]
    raw_tokens: tuple[str, ...]
    numeric_runs: tuple[NumericRun, ...]
    config: RedactionConfig


@dataclass(frozen=True)
class _Candidate:
    finding: Finding
    priority: int
    secret_value: str = ""  # kept in-memory only for anti-leak verification, never exported


class Detector(Protocol):
    name: str
    entity: str

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        ...


def _has_context_phrase(
    ctx: DetectionContext,
    start_idx: int,
    end_idx: int,
    phrases: tuple[tuple[str, ...], ...],
    *,
    look_after: int = 2,
) -> bool:
    """Check whether any cue phrase appears in the local time/word window around a span."""
    words = ctx.words
    tokens = ctx.tokens
    n = len(tokens)
    cfg = ctx.config

    span_start_t = words[start_idx].start
    span_end_t = words[end_idx].end

    left_lo = max(0, start_idx - cfg.context_window_words)
    left_tokens = [
        tokens[k]
        for k in range(left_lo, start_idx)
        if (span_start_t - words[k].end) <= cfg.context_window_seconds
    ]

    right_hi = min(n, end_idx + 1 + look_after)
    right_tokens = [
        tokens[k]
        for k in range(end_idx + 1, right_hi)
        if (words[k].start - span_end_t) <= 1.5
    ]

    for segment in (left_tokens, right_tokens):
        seg_len = len(segment)
        for phrase in phrases:
            plen = len(phrase)
            if plen > seg_len:
                continue
            for pos in range(seg_len - plen + 1):
                if tuple(segment[pos : pos + plen]) == phrase:
                    return True
    return False
