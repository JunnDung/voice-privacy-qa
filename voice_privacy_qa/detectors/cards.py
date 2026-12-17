"""Payment card, CCCD, OTP and bank account detectors."""

from __future__ import annotations

import re

from voice_privacy_qa.detectors.core import (
    _Candidate,
    DetectionContext,
    _has_context_phrase,
)
from voice_privacy_qa.detectors.phone import CORRUPTION_BRIDGE_STOP_WORDS, _needs_review_from_run
from voice_privacy_qa.models import Finding


DOB_SLASH_DATE_RE = re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")

# Official 63 Vietnamese province/city codes for 12-digit CCCD (Circular 07/2016/TT-BCA).
VN_CCCD_PROVINCE_CODES = frozenset(
    {
        "001", "002", "004", "006", "008", "010", "011", "012", "014", "015",
        "017", "019", "020", "022", "024", "025", "026", "027", "030", "031",
        "033", "034", "035", "036", "037", "038", "040", "042", "044", "045",
        "046", "048", "049", "051", "052", "054", "056", "058", "060", "062",
        "064", "066", "067", "068", "070", "072", "074", "075", "077", "079",
        "080", "082", "083", "084", "086", "087", "089", "091", "092", "093",
        "094", "095", "096",
    }
)


CCCD_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("căn", "cước", "công", "dân"),
    ("căn", "cước"),
    ("chứng", "minh", "nhân", "dân"),
    ("chứng", "minh", "thư"),
    ("chứng", "minh"),
    ("định", "danh"),
    ("cccd",),
    ("cmnd",),
)

CARD_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("số", "thẻ"),
    ("thẻ", "ngân", "hàng"),
    ("thẻ", "tín", "dụng"),
    ("thẻ", "ghi", "nợ"),
    ("thẻ", "atm"),
    ("visa",),
    ("mastercard",),
    ("master",),
    ("napas",),
    ("jcb",),
)

OTP_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("mã", "otp"),
    ("mã", "xác", "thực"),
    ("mã", "xác", "nhận"),
    ("mã", "xác", "minh"),
    ("mã", "bảo", "mật"),
    ("mã", "kích", "hoạt"),
    ("mã", "khôi", "phục"),
    ("mã", "đặt", "lại"),
    ("mã", "đăng", "nhập"),
    ("mã", "pin"),
    ("mật", "khẩu"),
    ("smart", "otp"),
    ("otp",),
    ("passcode",),
    ("cvv",),
    ("cvc",),
)

BANK_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("số", "tài", "khoản"),
    ("tài", "khoản", "ngân", "hàng"),
    ("tài", "khoản", "thụ", "hưởng"),
    ("chuyển", "khoản"),
    ("chuyển", "tiền"),
    ("stk",),
    ("iban",),
    ("ngân", "hàng"),
    # Bank-name cues so "vietcombank 0011001234567" is caught without "số tài khoản".
    ("vietcombank",), ("techcombank",), ("vietinbank",), ("bidv",), ("agribank",),
    ("mbbank",), ("tpbank",), ("vpbank",), ("sacombank",), ("hdbank",), ("vib",),
    ("seabank",), ("shinhan",), ("msb",), ("ocb",), ("lpbank",), ("namabank",),
    ("pvcombank",), ("abbank",), ("eximbank",), ("kienlongbank",), ("bacabank",),
    ("acb",),
)

def luhn_check(digits_str: str) -> bool:
    """Return True if digits_str satisfies the Luhn checksum."""
    if not digits_str or not digits_str.isdigit():
        return False
    total = 0
    reverse_digits = digits_str[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return (total % 10) == 0


def _card_network(digits_str: str) -> str | None:
    length = len(digits_str)
    if digits_str.startswith("9704") and length in (16, 19):
        return "napas"
    if digits_str.startswith("4") and length in (13, 16, 19):
        return "visa"
    if length == 16:
        p2 = int(digits_str[:2])
        p4 = int(digits_str[:4])
        if 51 <= p2 <= 55 or 2221 <= p4 <= 2720:
            return "mastercard"
        if 3528 <= p4 <= 3589:
            return "jcb"
    if length == 15 and digits_str[:2] in ("34", "37"):
        return "amex"
    return None


class VietnameseCCCDDetector:
    name = "vietnamese_cccd"
    entity = "cccd"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        cfg = ctx.config

        for run in ctx.numeric_runs:
            d = run.digits
            has_ctx = _has_context_phrase(ctx, run.start_idx, run.end_idx, CCCD_CONTEXT_PHRASES)

            # Modern 12-digit Vietnamese CCCD: PPP + G + YY + NNNNNN
            if len(d) == 12 and d[:3] in VN_CCCD_PROVINCE_CODES and d[3] in "012345":
                needs_review, extra_reasons = _needs_review_from_run(
                    run, cfg.low_confidence_threshold
                )
                reasons = ["valid_vn_cccd_structure"]
                if has_ctx:
                    reasons.append("context_cccd_cue")
                if run.has_compound:
                    reasons.append("spoken_compound_number")
                reasons.extend(extra_reasons)

                if has_ctx and d[3] in "0123":
                    action = "mask_and_review" if needs_review else "mask"
                    score = 0.95 if not needs_review else 0.80
                elif d[3] in "0123":
                    # High-specificity structural match without context: mask + flag for QA
                    action = "mask_and_review"
                    score = 0.78
                    reasons.append("no_context_cue_verify")
                else:
                    action = "review"
                    score = 0.55
                    reasons.append("future_century_code_verify")

                out.append(
                    _Candidate(
                        finding=Finding(
                            start=run.start,
                            end=run.end,
                            kind="cccd",
                            action=action,
                            detector=self.name,
                            score=score,
                            min_word_confidence=run.min_confidence,
                            token_count=run.token_count,
                            digit_count=12,
                            reasons=tuple(reasons),
                        ),
                        priority=90,
                        secret_value=d,
                    )
                )
            # Legacy 9-digit CMND (context-gated to prevent false positives)
            elif len(d) == 9 and has_ctx:
                needs_review, extra_reasons = _needs_review_from_run(
                    run, cfg.low_confidence_threshold
                )
                reasons = ["context_legacy_cmnd", "context_cccd_cue"] + extra_reasons
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=run.start,
                            end=run.end,
                            kind="cccd",
                            action="mask_and_review",
                            detector=self.name,
                            score=0.82 if not needs_review else 0.72,
                            min_word_confidence=run.min_confidence,
                            token_count=run.token_count,
                            digit_count=9,
                            reasons=tuple(reasons),
                        ),
                        priority=85,
                        secret_value=d,
                    )
                )

        # Single-token ASR corruption recovery for 12-digit CCCD with valid province+gender prefix
        if cfg.allow_asr_corruption_recovery:
            runs = ctx.numeric_runs
            for idx in range(len(runs) - 1):
                r1, r2 = runs[idx], runs[idx + 1]
                if r2.start_idx != r1.end_idx + 2:
                    continue
                mid = r1.end_idx + 1
                mid_tok = ctx.tokens[mid]
                if not mid_tok or len(mid_tok) > 7 or mid_tok in CORRUPTION_BRIDGE_STOP_WORDS:
                    continue
                if (ctx.words[mid].start - r1.end) > cfg.max_gap or (r2.start - ctx.words[mid].end) > cfg.max_gap:
                    continue
                if (
                    len(r1.digits) + 1 + len(r2.digits) == 12
                    and len(r1.digits) >= 4
                    and r1.digits[:3] in VN_CCCD_PROVINCE_CODES
                    and r1.digits[3] in "0123"
                ):
                    has_ctx = _has_context_phrase(ctx, r1.start_idx, r2.end_idx, CCCD_CONTEXT_PHRASES)
                    confs = [ctx.words[k].confidence for k in range(r1.start_idx, r2.end_idx + 1)]
                    min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                    reasons = ["valid_vn_cccd_prefix", "asr_single_token_corruption_recovered"]
                    if has_ctx:
                        reasons.append("context_cccd_cue")
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=r1.start,
                                end=r2.end,
                                kind="cccd",
                                action="mask_and_review",
                                detector=self.name,
                                score=0.80 if has_ctx else 0.72,
                                min_word_confidence=min_c,
                                token_count=r2.end_idx - r1.start_idx + 1,
                                digit_count=12,
                                reasons=tuple(reasons),
                            ),
                            priority=86,
                            secret_value=r1.digits + r2.digits,
                        )
                    )

        return out


class PaymentCardDetector:
    name = "payment_card"
    entity = "payment_card"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        cfg = ctx.config

        for run in ctx.numeric_runs:
            d = run.digits
            if not (13 <= len(d) <= 19):
                continue
            network = _card_network(d)
            if network is None:
                continue
            has_ctx = _has_context_phrase(ctx, run.start_idx, run.end_idx, CARD_CONTEXT_PHRASES)
            passes_luhn = luhn_check(d)

            if not passes_luhn and not (network == "napas" and has_ctx):
                if network == "napas":
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=run.start,
                                end=run.end,
                                kind="payment_card",
                                action="review",
                                detector=self.name,
                                score=0.60,
                                min_word_confidence=run.min_confidence,
                                token_count=run.token_count,
                                digit_count=len(d),
                                reasons=("napas_prefix_non_luhn",),
                            ),
                            priority=70,
                            secret_value=d,
                        )
                    )
                elif has_ctx:
                    # Card-network prefix + explicit card cue but Luhn failed (often one
                    # ASR-misread digit): flag for human review instead of silently dropping.
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=run.start,
                                end=run.end,
                                kind="payment_card",
                                action="review",
                                detector=self.name,
                                score=0.62,
                                min_word_confidence=run.min_confidence,
                                token_count=run.token_count,
                                digit_count=len(d),
                                reasons=("card_prefix_context_non_luhn", "context_card_cue"),
                            ),
                            priority=70,
                            secret_value=d,
                        )
                    )
                continue

            needs_review, extra_reasons = _needs_review_from_run(
                run, cfg.low_confidence_threshold
            )
            reasons = [f"card_network_{network}"]
            if passes_luhn:
                reasons.append("luhn_valid")
            else:
                reasons.append("napas_context_non_luhn")
                needs_review = True
            if has_ctx:
                reasons.append("context_card_cue")
            reasons.extend(extra_reasons)

            action = "mask_and_review" if (needs_review or not has_ctx and len(d) != 16) else "mask"
            score = 0.96 if (passes_luhn and has_ctx) else 0.88
            out.append(
                _Candidate(
                    finding=Finding(
                        start=run.start,
                        end=run.end,
                        kind="payment_card",
                        action=action,
                        detector=self.name,
                        score=score,
                        min_word_confidence=run.min_confidence,
                        token_count=run.token_count,
                        digit_count=len(d),
                        reasons=tuple(reasons),
                    ),
                    priority=98,
                    secret_value=d,
                )
            )
        return out

class ContextGatedOTPDetector:
    name = "context_otp"
    entity = "otp"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        cfg = ctx.config
        for run in ctx.numeric_runs:
            if not (4 <= len(run.digits) <= 8):
                continue
            if not _has_context_phrase(ctx, run.start_idx, run.end_idx, OTP_CONTEXT_PHRASES, look_after=1):
                continue
            needs_review, extra_reasons = _needs_review_from_run(
                run, cfg.low_confidence_threshold
            )
            reasons = ["context_otp_cue"] + extra_reasons
            out.append(
                _Candidate(
                    finding=Finding(
                        start=run.start,
                        end=run.end,
                        kind="otp",
                        action="mask_and_review" if needs_review else "mask",
                        detector=self.name,
                        score=0.90 if not needs_review else 0.76,
                        min_word_confidence=run.min_confidence,
                        token_count=run.token_count,
                        digit_count=len(run.digits),
                        reasons=tuple(reasons),
                    ),
                    priority=88,
                    secret_value=run.digits,
                )
            )
        return out


class ContextGatedBankAccountDetector:
    name = "context_bank_account"
    entity = "bank_account"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        cfg = ctx.config
        for run in ctx.numeric_runs:
            if not (8 <= len(run.digits) <= 16):
                continue
            if not _has_context_phrase(ctx, run.start_idx, run.end_idx, BANK_CONTEXT_PHRASES, look_after=1):
                continue
            needs_review, extra_reasons = _needs_review_from_run(
                run, cfg.low_confidence_threshold
            )
            reasons = ["context_bank_cue"] + extra_reasons
            out.append(
                _Candidate(
                    finding=Finding(
                        start=run.start,
                        end=run.end,
                        kind="bank_account",
                        action="mask_and_review" if needs_review else "mask",
                        detector=self.name,
                        score=0.88 if not needs_review else 0.74,
                        min_word_confidence=run.min_confidence,
                        token_count=run.token_count,
                        digit_count=len(run.digits),
                        reasons=tuple(reasons),
                    ),
                    priority=82,
                    secret_value=run.digits,
                )
            )
        return out
