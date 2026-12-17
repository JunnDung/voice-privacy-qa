"""Vietnamese PII detectors package (split from the former monolithic module)."""

from __future__ import annotations

from voice_privacy_qa.detectors.api import (
    DETECTOR_REGISTRY,
    _resolve_candidates as _resolve_candidates,
    detect,
    detect_findings,
    detect_findings_with_secrets,
    detect_raw_digits_baseline,
)
from voice_privacy_qa.detectors.cards import (
    ContextGatedBankAccountDetector,
    ContextGatedOTPDetector,
    PaymentCardDetector,
    VietnameseCCCDDetector,
    luhn_check,
)
from voice_privacy_qa.detectors.core import DetectionContext, Detector
from voice_privacy_qa.detectors.email import SpokenEmailDetector
from voice_privacy_qa.detectors.names import (
    VietnameseAddressCueDetector,
    VietnameseDOBDetector,
    VietnamesePersonNameCueDetector,
)
from voice_privacy_qa.detectors.phone import VietnamesePhoneDetector, _is_valid_vn_phone as _is_valid_vn_phone

__all__ = [
    "DETECTOR_REGISTRY",
    "DetectionContext",
    "Detector",
    "ContextGatedBankAccountDetector",
    "ContextGatedOTPDetector",
    "PaymentCardDetector",
    "SpokenEmailDetector",
    "VietnameseAddressCueDetector",
    "VietnameseCCCDDetector",
    "VietnameseDOBDetector",
    "VietnamesePersonNameCueDetector",
    "VietnamesePhoneDetector",
    "detect",
    "detect_findings",
    "detect_findings_with_secrets",
    "detect_raw_digits_baseline",
    "luhn_check",
]
