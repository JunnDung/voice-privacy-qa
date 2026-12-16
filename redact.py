"""Voice Privacy QA: offline-first Vietnamese audio PII redaction and QA toolkit.

This top-level module provides backwards-compatible access to the v0.1 API
(`Word`, `digits`, `detect`, `mask_pcm16`, `transcribe_local`, `main`) backed by
the modular `voice_privacy_qa` package.
"""

from voice_privacy_qa.asr import transcribe_local
from voice_privacy_qa.audio import mask_pcm16
from voice_privacy_qa.cli import main
from voice_privacy_qa.detectors import detect, detect_findings
from voice_privacy_qa.models import MaskMode, RedactionConfig, ReviewDecision, Word
from voice_privacy_qa.normalize_vi import BASE_DIGITS as DIGITS, digits

__all__ = [
    "DIGITS",
    "MaskMode",
    "RedactionConfig",
    "ReviewDecision",
    "Word",
    "detect",
    "detect_findings",
    "digits",
    "main",
    "mask_pcm16",
    "transcribe_local",
]

if __name__ == "__main__":
    raise SystemExit(main())
