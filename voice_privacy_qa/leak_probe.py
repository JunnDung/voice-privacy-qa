"""Offline ASR round-trip leak probe for finalized redacted WAV files.

Related-work basis: audio de-identification (Cohn et al., 2019), Trustera
(Gouvea et al., 2023) and ASR-based intelligibility evaluation of speech
anonymizers (Menestrel et al., 2026) treat a second ASR pass as an automatic
proxy for residual audible content. This module re-runs the project's own
detectors on words transcribed from the *final* WAV and reports only aggregate
counts, kinds and timestamps — never transcript text, never matched values.

The probe is a smoke alarm before the human blind listening audit, not a
replacement for it: a clear probe does not prove that no audible PII remains.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from voice_privacy_qa.asr import transcribe_local_detailed
from voice_privacy_qa.audio import read_pcm16_wav
from voice_privacy_qa.detectors import detect_findings_with_secrets
from voice_privacy_qa.models import RedactionConfig, Word
from voice_privacy_qa.privacy_guard import assert_privacy_safe_payload

PROBE_SCHEMA = "vpqa.leak-probe.1"
MASK_SUGGESTION_ACTIONS = frozenset({"mask", "mask_and_review"})
REVIEW_ONLY_ACTION = "review"

_PROBE_NOTE = (
    "ASR round-trip proxy only; not a human listening test and not proof that "
    "no audible PII remains."
)


def probe_words(
    words: Sequence[Word],
    *,
    config: RedactionConfig | None = None,
    source: str = "timestamp_replay",
    audio_sha256: str | None = None,
    asr_warnings: Sequence[str] = (),
    model_dir_name: str | None = None,
    audit_sha256_verified: bool | None = None,
) -> dict[str, Any]:
    """Re-run the detectors on words transcribed from the finalized audio.

    Returns a privacy-safe report: only counts, entity kinds and timestamps of
    residual findings are exported. Matched secret values stay in memory and
    are used solely to confirm they never appear in the serialized payload.
    """
    cfg = config or RedactionConfig()
    findings, secrets = detect_findings_with_secrets(words, config=cfg)
    mask_suggested = [f for f in findings if f.action in MASK_SUGGESTION_ACTIONS]
    review_suggested = [f for f in findings if f.action == REVIEW_ONLY_ACTION]

    if mask_suggested:
        state = "probe_residual_pii_suspected"
    elif review_suggested:
        state = "probe_needs_review"
    else:
        state = "probe_clear"

    flagged = mask_suggested + review_suggested
    by_kind = Counter(f.kind for f in flagged)
    result: dict[str, Any] = {
        "schema_version": PROBE_SCHEMA,
        "state": state,
        "source": source,
        "audio_sha256": audio_sha256,
        "audit_sha256_verified": audit_sha256_verified,
        "model_dir_name": model_dir_name,
        "asr_warnings": list(asr_warnings),
        "entities_enabled": list(cfg.entities),
        "word_count": len(words),
        "residual_mask_suggestions": len(mask_suggested),
        "residual_review_suggestions": len(review_suggested),
        "residual_by_kind": dict(sorted(by_kind.items())),
        "residual_spans": [
            {
                "kind": f.kind,
                "start": round(float(f.start), 4),
                "end": round(float(f.end), 4),
                "action": f.action,
            }
            for f in flagged
        ],
        "interpretation": _PROBE_NOTE,
    }
    assert_privacy_safe_payload(result, forbidden_values=secrets)
    return result


def probe_final_audio(
    final_wav: Path,
    *,
    model_dir: Path | None = None,
    words: Sequence[Word] | None = None,
    config: RedactionConfig | None = None,
    language: str = "vi",
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
) -> dict[str, Any]:
    """Run the leak probe on a finalized WAV.

    Provide either a local CTranslate2 Whisper directory (``model_dir``) for a
    real offline ASR round trip, or pre-computed replay ``words`` (no model
    required, used by tests and by callers that already own a transcript).
    """
    wav = read_pcm16_wav(final_wav)
    if words is not None:
        result = probe_words(
            words,
            config=config,
            source="timestamp_replay",
            audio_sha256=wav.sha256,
        )
    else:
        if model_dir is None:
            raise ValueError("Provide a local model directory or replay words.")
        asr = transcribe_local_detailed(
            final_wav,
            model_dir,
            language=language,
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
            audio_duration=wav.duration,
        )
        result = probe_words(
            list(asr.words),
            config=config,
            source="local_asr",
            audio_sha256=wav.sha256,
            asr_warnings=asr.warnings,
            model_dir_name=asr.model_dir_name,
        )
    result["duration_sec"] = round(wav.duration, 4)
    return result
