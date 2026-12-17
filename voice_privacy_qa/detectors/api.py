"""Public detection API, detector registry and raw-digits baseline."""

from __future__ import annotations

import re
from typing import Any, Sequence

from voice_privacy_qa.detectors.cards import (
    ContextGatedBankAccountDetector,
    ContextGatedOTPDetector,
    PaymentCardDetector,
    VietnameseCCCDDetector,
)
from voice_privacy_qa.detectors.core import (
    _Candidate,
    DetectionContext,
    Detector,
)
from voice_privacy_qa.detectors.email import SpokenEmailDetector
from voice_privacy_qa.detectors.names import (
    VietnameseAddressCueDetector,
    VietnameseDOBDetector,
    VietnamesePersonNameCueDetector,
)
from voice_privacy_qa.detectors.phone import VietnamesePhoneDetector, _is_valid_vn_phone
from voice_privacy_qa.models import (
    DEFAULT_ENTITIES,
    Finding,
    RedactionConfig,
    Word,
)
from voice_privacy_qa.normalize_vi import (
    clean_numeric_token,
    clean_token,
    expand_compound_words,
    extract_numeric_runs,
)


DETECTOR_REGISTRY: dict[str, Detector] = {
    "phone": VietnamesePhoneDetector(),
    "cccd": VietnameseCCCDDetector(),
    "email": SpokenEmailDetector(),
    "payment_card": PaymentCardDetector(),
    "otp": ContextGatedOTPDetector(),
    "bank_account": ContextGatedBankAccountDetector(),
    "dob": VietnameseDOBDetector(),
    "person_name": VietnamesePersonNameCueDetector(),
    "address": VietnameseAddressCueDetector(),
}


def _action_rank(action: str) -> int:
    return {"mask": 3, "mask_and_review": 2, "review": 1, "ignore": 0}.get(action, 0)


def _overlaps(a: Finding, b: Finding) -> bool:
    return a.start < b.end and b.start < a.end or (a.start == b.start and a.end == b.end)


def _resolve_candidates(candidates: list[_Candidate]) -> tuple[list[Finding], list[str]]:
    """Resolve overlapping candidates by priority & action strength, assigning stable IDs."""
    # Higher priority and stronger action win when spans overlap.
    ordered = sorted(
        candidates,
        key=lambda c: (
            _action_rank(c.finding.action),
            c.priority,
            c.finding.score,
            c.finding.end - c.finding.start,
        ),
        reverse=True,
    )

    accepted: list[_Candidate] = []
    for cand in ordered:
        conflict = next((a for a in accepted if _overlaps(a.finding, cand.finding)), None)
        if conflict is not None:
            continue
        accepted.append(cand)

    accepted.sort(key=lambda c: (c.finding.start, c.finding.end, c.finding.kind))

    findings: list[Finding] = []
    secrets: list[str] = []
    for idx, cand in enumerate(accepted, start=1):
        f = cand.finding
        findings.append(
            Finding(
                id=f"F{idx:03d}",
                start=f.start,
                end=f.end,
                kind=f.kind,
                action=f.action,
                detector=f.detector,
                score=f.score,
                min_word_confidence=f.min_word_confidence,
                token_count=f.token_count,
                digit_count=f.digit_count,
                reasons=f.reasons,
            )
        )
        if cand.secret_value:
            secrets.append(cand.secret_value)

    return findings, secrets


def detect_findings_with_secrets(
    words: Sequence[Word],
    config: RedactionConfig | None = None,
) -> tuple[list[Finding], list[str]]:
    """Run configured detectors and also return in-memory secret strings for anti-leak checks.

    The returned secret list MUST ONLY be passed to `assert_privacy_safe_payload`
    in memory and discarded immediately; never persist or log it.
    """
    cfg = config or RedactionConfig()
    if not words:
        return [], []

    expanded_words = expand_compound_words(words)
    tokens = tuple(clean_token(w.text) for w in expanded_words)
    raw_tokens = tuple(clean_numeric_token(w.text) for w in expanded_words)
    runs = tuple(
        extract_numeric_runs(
            expanded_words,
            max_gap=cfg.max_gap,
            allow_hesitation_bridge=cfg.allow_hesitation_bridge,
        )
    )
    ctx = DetectionContext(
        words=expanded_words,
        tokens=tokens,
        raw_tokens=raw_tokens,
        numeric_runs=runs,
        config=cfg,
    )

    candidates: list[_Candidate] = []
    for entity in cfg.entities:
        detector = DETECTOR_REGISTRY.get(entity)
        if detector is None:
            valid = ", ".join(sorted(DETECTOR_REGISTRY))
            raise ValueError(f"Unknown entity detector {entity!r}; available: {valid}")
        candidates.extend(detector.detect(ctx))

    return _resolve_candidates(candidates)


def detect_findings(
    words: Sequence[Word],
    config: RedactionConfig | None = None,
) -> list[Finding]:
    """Run configured Vietnamese PII detectors and return typed Finding objects."""
    findings, _secrets = detect_findings_with_secrets(words, config=config)
    return findings


def detect(
    words: Sequence[Word],
    max_gap: float = 0.50,
    *,
    entities: Sequence[str] = DEFAULT_ENTITIES,
    config: RedactionConfig | None = None,
) -> list[dict[str, Any]]:
    """Backwards-compatible public detection API returning privacy-safe dicts."""
    if config is None:
        config = RedactionConfig(entities=tuple(entities), max_gap=max_gap)
    findings = detect_findings(words, config=config)
    return [f.to_public_dict() for f in findings]


def detect_raw_digits_baseline(
    words: Sequence[Word],
    *,
    max_gap: float = 0.50,
    low_confidence_threshold: float = 0.70,
    include_landline: bool = True,
) -> list[Finding]:
    """Simple ASCII-digits-only baseline detector for head-to-head QA comparison.

    Does NOT understand Vietnamese spoken digit words, compounds, or shorthands.
    Used in `qa_eval` to measure concrete gains of Vietnamese spoken normalization.
    """
    raw_re = re.compile(r"\+?[0-9][0-9()./ -]*")
    active: list[tuple[str, Word, bool]] = []
    findings: list[Finding] = []

    def flush() -> None:
        if not active:
            return
        number = "".join(d for d, _, _ in active)
        start, end = active[0][1].start, active[-1][1].end
        confs = [w.confidence for _, w, _ in active]
        min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
        had_plus = any(p for _, _, p in active)
        kind, reason = _is_valid_vn_phone(
            number,
            had_plus=had_plus,
            has_phone_ctx=False,
            include_landline=include_landline,
        )
        if kind is not None and reason is not None:
            warn = min_c is None or min_c < low_confidence_threshold
            findings.append(
                Finding(
                    id=f"B{len(findings) + 1:03d}",
                    start=start,
                    end=end,
                    kind=kind,
                    action="mask_and_review" if warn else "mask",
                    detector="raw_digits_baseline",
                    score=0.85 if not warn else 0.70,
                    min_word_confidence=min_c,
                    token_count=len(active),
                    digit_count=len(number),
                    reasons=(reason, "raw_digits_only")
                    + (("low_asr_confidence",) if warn else ()),
                )
            )
        active.clear()

    for word in words:
        raw = clean_numeric_token(word.text)
        m = raw_re.fullmatch(raw)
        d = re.sub(r"[^0-9]", "", raw) if m else None
        if active and (not d or word.start - active[-1][1].end > max_gap):
            flush()
        if d:
            active.append((d, word, raw.startswith("+")))
    flush()
    return findings
