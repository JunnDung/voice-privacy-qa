"""Voice Privacy QA: offline-first Vietnamese audio PII redaction and QA toolkit."""

from voice_privacy_qa.audio import (
    AudioVerification,
    analyze_audio_masking,
    inspect_wav,
    mask_pcm16,
    read_pcm16_wav,
    write_pcm16_wav,
)
from voice_privacy_qa.detectors import detect, detect_findings, detect_findings_with_secrets
from voice_privacy_qa.leak_probe import probe_final_audio, probe_words
from voice_privacy_qa.models import (
    Finding,
    MaskMode,
    RedactionConfig,
    ReviewDecision,
    Word,
    sanitize_asr_words,
    validate_words,
)
from voice_privacy_qa.privacy_guard import PrivacyLeakError, assert_privacy_safe_payload

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "AudioVerification",
    "Finding",
    "MaskMode",
    "PrivacyLeakError",
    "RedactionConfig",
    "ReviewDecision",
    "Word",
    "analyze_audio_masking",
    "assert_privacy_safe_payload",
    "detect",
    "detect_findings",
    "detect_findings_with_secrets",
    "inspect_wav",
    "mask_pcm16",
    "probe_final_audio",
    "probe_words",
    "read_pcm16_wav",
    "sanitize_asr_words",
    "validate_words",
    "write_pcm16_wav",
]
