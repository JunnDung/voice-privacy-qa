"""Typed evaluation models for labeled QA replay cases."""

from __future__ import annotations

from dataclasses import dataclass

from voice_privacy_qa.models import Word


@dataclass(frozen=True)
class GroundTruthSpan:
    """Independent audio ground-truth sensitive interval (seconds)."""

    start: float
    end: float
    kind: str


@dataclass(frozen=True)
class EvalCase:
    """One labeled QA evaluation recording (timestamped words + independent GT spans)."""

    case_id: str
    category: str
    speaker_id: str
    split: str  # "dev" or "test"
    duration: float
    words: tuple[Word, ...]
    ground_truth: tuple[GroundTruthSpan, ...]
    synthetic: bool | None = True
