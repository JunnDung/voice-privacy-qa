"""Core data structures, configuration, and timestamp validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Sequence


class MaskMode(str, Enum):
    """Supported destructive sample-replacement masking modes."""

    SILENCE = "silence"
    BEEP = "beep"
    COMFORT_NOISE = "comfort_noise"

    @classmethod
    def parse(cls, value: str) -> "MaskMode":
        normalized = value.strip().lower().replace("-", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(f"Unsupported mask mode {value!r}; choose from: {valid}") from exc


VALID_ACTIONS = frozenset({"mask", "mask_and_review", "review", "ignore"})
DEFAULT_ENTITIES = ("phone", "cccd", "email", "payment_card", "otp", "bank_account")
EXTENDED_ENTITIES = ("dob", "person_name", "address")
ALL_ENTITIES = DEFAULT_ENTITIES
ALL_INCLUDING_EXTENDED_ENTITIES = DEFAULT_ENTITIES + EXTENDED_ENTITIES


def _finite(name: str, value: Any) -> float:
    """Coerce a numeric field to float, rejecting bool/NaN/inf early."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r}).")
    return float(value)


@dataclass(frozen=True)
class Word:
    """Single word token with start/end timestamps in seconds."""

    text: str
    start: float
    end: float
    confidence: float | None = None


@dataclass(frozen=True)
class Finding:
    """Privacy-safe detection finding (never stores raw text or PII values)."""

    start: float
    end: float
    kind: str
    action: str
    id: str = ""
    detector: str = "vietnamese_rules"
    score: float = 1.0
    min_word_confidence: float | None = None
    token_count: int = 0
    digit_count: int = 0
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTIONS:
            raise ValueError(f"Invalid finding action: {self.action!r}")
        _finite("start", self.start)
        _finite("end", self.end)
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid finding interval: [{self.start}, {self.end}]")
        if self.score is not None:
            _finite("score", self.score)
        if self.min_word_confidence is not None:
            _finite("min_word_confidence", self.min_word_confidence)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize only privacy-safe metadata (never raw text or PII digits)."""
        data: dict[str, Any] = {
            "id": self.id,
            "start": round(float(self.start), 6),
            "end": round(float(self.end), 6),
            "kind": self.kind,
            "action": self.action,
            "detector": self.detector,
            "score": round(float(self.score), 4),
            "min_word_confidence": (
                None
                if self.min_word_confidence is None
                else round(float(self.min_word_confidence), 4)
            ),
            "token_count": int(self.token_count),
            "digit_count": int(self.digit_count),
            "reasons": list(self.reasons),
        }
        return data


@dataclass(frozen=True)
class ReviewDecision:
    """Human reviewer decision for Stage 2 final redaction."""

    start: float
    end: float
    kind: str = "manual"
    decision: str = "mask"
    finding_id: str | None = None
    mask_mode: str | None = None
    pad_before: float | None = None
    pad_after: float | None = None
    note_code: str | None = None

    def __post_init__(self) -> None:
        if self.decision not in ("mask", "unmask"):
            raise ValueError(f"Invalid review decision: {self.decision!r}")
        _finite("start", self.start)
        _finite("end", self.end)
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid review interval: [{self.start}, {self.end}]")
        if self.mask_mode is not None:
            MaskMode.parse(self.mask_mode)
        for name in ("pad_before", "pad_after"):
            value = getattr(self, name)
            if value is not None and _finite(name, value) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RedactionConfig:
    """Configuration for detection, masking, and QA review generation."""

    entities: tuple[str, ...] = DEFAULT_ENTITIES
    max_gap: float = 0.50
    review_join_gap: float = 1.20
    low_confidence_threshold: float = 0.70
    pad_before: float = 0.18
    pad_after: float = 0.18
    mask_mode: MaskMode = MaskMode.SILENCE
    beep_freq_hz: float = 1000.0
    beep_dbfs: float = -18.0
    noise_dbfs: float | None = None
    fade_ms: float = 0.0
    snap_to_silence: bool = False
    max_snap_ms: float = 120.0
    include_landline: bool = True
    allow_hesitation_bridge: bool = True
    allow_asr_corruption_recovery: bool = True
    context_window_words: int = 6
    context_window_seconds: float = 3.5

    def __post_init__(self) -> None:
        for name in (
            "max_gap", "review_join_gap", "low_confidence_threshold", "pad_before",
            "pad_after", "fade_ms", "max_snap_ms", "beep_freq_hz", "beep_dbfs",
            "context_window_seconds",
        ):
            _finite(name, getattr(self, name))
        if type(self.context_window_words) is not int or self.context_window_words <= 0:
            raise ValueError("context_window_words must be a positive integer")
        if self.noise_dbfs is not None:
            _finite("noise_dbfs", self.noise_dbfs)
        if self.max_gap < 0:
            raise ValueError("max_gap must be >= 0")
        if self.review_join_gap < self.max_gap:
            raise ValueError("review_join_gap must be >= max_gap")
        if not (0.0 <= self.low_confidence_threshold <= 1.0):
            raise ValueError("low_confidence_threshold must be in [0, 1]")
        if self.pad_before < 0 or self.pad_after < 0:
            raise ValueError("pad_before and pad_after must be >= 0")
        if self.fade_ms < 0:
            raise ValueError("fade_ms must be >= 0")
        if self.max_snap_ms < 0:
            raise ValueError("max_snap_ms must be >= 0")
        if self.beep_freq_hz <= 0:
            raise ValueError("beep_freq_hz must be > 0")
        if self.beep_dbfs > 0:
            raise ValueError("beep_dbfs must be <= 0")
        if self.noise_dbfs is not None and self.noise_dbfs > 0:
            raise ValueError("noise_dbfs must be <= 0")
        if self.context_window_seconds < 0:
            raise ValueError("context_window_seconds must be >= 0")


def validate_words(
    words: Sequence[Word],
    duration: float,
    tolerance: float = 0.05,
) -> None:
    """Fail-closed validation of word timestamps against audio duration."""
    if duration < 0 or not math.isfinite(duration):
        raise ValueError("Audio duration must be a finite non-negative number.")

    prev_start: float | None = None
    for idx, word in enumerate(words):
        if not isinstance(word.text, str):
            raise ValueError(f"Word at index {idx} has non-string text.")
        if not (math.isfinite(word.start) and math.isfinite(word.end)):
            raise ValueError(f"Non-finite timestamp at word index {idx}.")
        if not (0.0 <= word.start <= word.end <= duration + tolerance):
            raise ValueError(
                f"Out-of-bounds or inverted timestamp at word index {idx}: "
                f"[{word.start}, {word.end}] for duration {duration:.3f}s."
            )
        if word.confidence is not None:
            if not math.isfinite(word.confidence) or not (0.0 <= word.confidence <= 1.0):
                raise ValueError(
                    f"Invalid confidence at word index {idx}: {word.confidence!r}"
                )
        if prev_start is not None and word.start < prev_start:
            raise ValueError(f"Unordered timestamps at word index {idx}.")
        prev_start = word.start


def sanitize_asr_words(
    words: Sequence[Word],
    duration: float,
) -> tuple[list[Word], list[str]]:
    """Normalize minor live-ASR timestamp quirks without leaking word text.

    Real ASR engines occasionally emit tiny boundary overflows, 1ms inversions,
    or slightly out-of-order words across chunk boundaries. This sanitizer
    repairs harmless numeric jitter and emits privacy-safe warning codes.
    """
    cleaned: list[Word] = []
    warnings: list[str] = []
    clamped_count = 0
    inverted_count = 0
    reordered_count = 0

    for word in words:
        start = float(word.start)
        end = float(word.end)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError("ASR produced non-finite timestamps.")

        orig_start, orig_end = start, end
        start = max(0.0, min(duration, start))
        end = max(0.0, min(duration, end))
        if start != orig_start or end != orig_end:
            clamped_count += 1

        if end < start:
            end = start
            inverted_count += 1

        conf = word.confidence
        if conf is not None:
            if not math.isfinite(conf):
                conf = None
            else:
                conf = max(0.0, min(1.0, float(conf)))

        cleaned.append(Word(text=word.text, start=start, end=end, confidence=conf))

    # Ensure monotonic start times (stable sort preserves original order on ties)
    if any(a.start > b.start for a, b in zip(cleaned, cleaned[1:])):
        cleaned.sort(key=lambda w: (w.start, w.end))
        reordered_count = 1

    if clamped_count:
        warnings.append(f"asr_timestamps_clamped:{clamped_count}")
    if inverted_count:
        warnings.append(f"asr_timestamps_inverted_repaired:{inverted_count}")
    if reordered_count:
        warnings.append("asr_timestamps_reordered")

    return cleaned, warnings


def parse_words_json(raw_json: str) -> list[Word]:
    """Load Word objects from a JSON list with strict schema validation."""
    import json

    data = json.loads(raw_json)
    if not isinstance(data, list):
        raise ValueError("Word replay JSON must be a list of objects.")

    words: list[Word] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Word entry at index {idx} must be a JSON object.")
        if "text" not in item or "start" not in item or "end" not in item:
            raise ValueError(
                f"Word entry at index {idx} must contain 'text', 'start', and 'end'."
            )
        if not isinstance(item["text"], str):
            raise ValueError(f"Word entry at index {idx} has non-string text.")
        conf = item.get("confidence")
        try:
            start = _finite(f"Word entry at index {idx} 'start'", item["start"])
            end = _finite(f"Word entry at index {idx} 'end'", item["end"])
            confidence = None if conf is None else _finite(
                f"Word entry at index {idx} 'confidence'", conf
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        words.append(
            Word(
                text=item["text"],
                start=start,
                end=end,
                confidence=confidence,
            )
        )
    return words
