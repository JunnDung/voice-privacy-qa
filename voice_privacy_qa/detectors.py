"""Modular, context-aware Vietnamese PII detectors for timestamped word streams.

Architecture inspired by Microsoft Presidio (composable per-entity detectors
with context cues and confidence scoring), tailored specifically for spoken
Vietnamese ASR outputs and zero-PII metadata reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Protocol, Sequence

from voice_privacy_qa.models import (
    DEFAULT_ENTITIES,
    Finding,
    RedactionConfig,
    Word,
)
from voice_privacy_qa.normalize_vi import (
    NumericRun,
    STANDALONE_VARIANT_DIGITS,
    clean_numeric_token,
    clean_token,
    expand_compound_words,
    extract_numeric_runs,
)

# Common single-syllable Vietnamese Whisper ASR phonetic confusions inside numeric runs.
ASR_DIGIT_CONFUSIONS: dict[str, str] = {
    "chính": "9",
    "bồn": "4",
    "tắm": "8",
    "bãi": "7",
    "bãy": "7",
    "mọt": "1",
    "xáu": "6",
    "sấu": "6",
    "nằm": "5",
    "hài": "2",
}

CORRUPTION_BRIDGE_STOP_WORDS = frozenset(
    {
        "và", "hoặc", "hay", "là", "của", "tới", "đến", "đồng", "vnđ", "vnd",
        "ngày", "tháng", "năm", "giờ", "phút", "tổng", "mã", "số", "nhưng",
        "rồi", "còn", "với", "cho", "từ", "trên", "dưới", "trong", "vào",
        "giao", "nhận", "hoàn", "đặt", "xong", "được", "nhé", "nha", "ạ",
    }
)

DOB_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("ngày", "tháng", "năm", "sinh"),
    ("ngày", "sinh"),
    ("sinh", "ngày"),
    ("sinh", "năm"),
    ("năm", "sinh"),
    ("dob",),
)

NAME_INTRO_PHRASES: tuple[tuple[str, ...], ...] = (
    ("họ", "và", "tên", "là"),
    ("họ", "và", "tên"),
    ("họ", "tên", "là"),
    ("họ", "tên"),
    ("tên", "đầy", "đủ", "là"),
    ("tên", "tôi", "là"),
    ("tên", "em", "là"),
    ("tên", "anh", "là"),
    ("tên", "chị", "là"),
    ("em", "tên", "là"),
    ("tôi", "tên", "là"),
    ("anh", "tên", "là"),
    ("chị", "tên", "là"),
)

NAME_TERMINATOR_WORDS = frozenset(
    {
        "ạ", "nhé", "nha", "nhá", "địa", "chỉ", "số", "điện", "thoại", "sđt",
        "sinh", "năm", "ngày", "email", "mail", "ở", "tại", "làm", "gọi",
        "đang", "muốn", "cần", "hỏi", "đặt", "mua", "chuyển", "với", "và",
        "hoặc", "nhưng", "vì", "nên", "của", "cho", "từ", "đến", "tới",
        "căn", "cước", "cccd", "cmnd", "thẻ", "tài", "khoản", "mã", "otp",
    }
)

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

# Vietnamese phone regexes (full numeric run only).
VN_MOBILE_RE = re.compile(r"(?:0|84|0084)[35789][0-9]{8}\Z")
VN_MOBILE_PLUS_ZERO_RE = re.compile(r"840[35789][0-9]{8}\Z")
VN_LANDLINE_RE = re.compile(r"(?:0|84|0084)2[0-9]{9}\Z")
VN_MISSING_ZERO_MOBILE_RE = re.compile(r"[35789][0-9]{8}\Z")

WRITTEN_EMAIL_RE = re.compile(
    r"^[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)+$",
    re.IGNORECASE,
)

# Context cues (multi-word tuples and single words)
PHONE_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("số", "điện", "thoại"),
    ("điện", "thoại"),
    ("số", "máy"),
    ("di", "động"),
    ("số", "zalo"),
    ("liên", "hệ"),
    ("gọi", "số"),
    ("sđt",),
    ("sdt",),
    ("zalo",),
    ("hotline",),
    ("phone",),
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
    ("mã", "bảo", "mật"),
    ("mã", "pin"),
    ("mật", "khẩu"),
    ("otp",),
    ("passcode",),
    ("cvv",),
    ("cvc",),
)

BANK_CONTEXT_PHRASES: tuple[tuple[str, ...], ...] = (
    ("số", "tài", "khoản"),
    ("tài", "khoản", "ngân", "hàng"),
    ("chuyển", "khoản"),
    ("stk",),
    ("iban",),
)

EMAIL_STOP_WORDS = frozenset(
    {
        "email", "mail", "gmail", "là", "của", "tôi", "em", "anh", "chị",
        "mình", "gửi", "vào", "về", "cho", "tới", "qua", "nhé", "nha", "ạ",
        "địa", "chỉ", "tài", "khoản", "liên", "hệ", "nhập", "viết", "đọc",
        "và", "hoặc", "hay", "có", "được", "rồi", "nhập", "dùng", "sử",
        "dụng", "bằng", "theo", "nhận", "hóa", "đơn", "báo", "cáo", "ở",
        "tại", "đây", "nhé", "nhá", "vâng", "dạ", "ok", "okay", "với",
    }
)

EMAIL_TLDS = frozenset(
    {
        "com", "vn", "net", "org", "edu", "gov", "io", "co", "ai", "dev",
        "info", "biz", "me", "app", "xyz", "uk", "us", "jp", "sg", "au",
    }
)

EMAIL_KNOWN_DOMAINS = frozenset(
    {
        "gmail", "yahoo", "outlook", "hotmail", "icloud", "proton", "protonmail",
        "live", "msn", "zoho", "fpt", "vnpt", "viettel", "vnu", "hust",
        "company", "example", "test", "work", "mail",
    }
)

EMAIL_DOT_WORDS = frozenset({"chấm", "dot", "."})
EMAIL_AT_SINGLE = frozenset({"acòng", "acong", "amóc", "amoc", "@"})
EMAIL_AT_PAIRS = frozenset({("a", "còng"), ("a", "móc"), ("a", "vòng"), ("a", "còn")})
EMAIL_LOCAL_CONNECTOR_SINGLE = frozenset({"chấm", "dot", "gạch", "underscore", "dash", "-", "_", "."})
EMAIL_LOCAL_CONNECTOR_PAIRS = frozenset({("gạch", "dưới"), ("gạch", "ngang")})

ASCII_WORD_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
EMAIL_LOCAL_WORD_RE = re.compile(r"^[\w][\w._-]*$", re.UNICODE)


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


def _is_valid_vn_phone(
    digits_str: str,
    *,
    had_plus: bool,
    has_phone_ctx: bool,
    include_landline: bool,
) -> tuple[str | None, str | None]:
    """Classify a full numeric string as VN mobile, landline, or None."""
    if VN_MOBILE_RE.fullmatch(digits_str):
        return "phone", "exact_vn_mobile"
    if (had_plus or has_phone_ctx) and VN_MOBILE_PLUS_ZERO_RE.fullmatch(digits_str):
        return "phone", "exact_vn_mobile_intl_trunk_zero"
    if include_landline and VN_LANDLINE_RE.fullmatch(digits_str):
        return "phone_landline", "exact_vn_landline"
    return None, None


def _try_partition_adjacent_phones(
    run: NumericRun,
    words: Sequence[Word],
    *,
    has_phone_ctx: bool,
    include_landline: bool,
) -> list[tuple[int, int, str, str, str]] | None:
    """Partition a long run at atom boundaries ONLY if every piece is a valid VN phone."""
    if len(run.digits) < 20:
        return None
    atoms = [a for a in run.atoms if a.digits]
    if len(atoms) < 2:
        return None

    m = len(atoms)
    memo: dict[int, list[tuple[int, int, str, str, str]] | None] = {}

    def solve(pos: int) -> list[tuple[int, int, str, str, str]] | None:
        if pos == m:
            return []
        if pos in memo:
            return memo[pos]
        acc = ""
        for end in range(pos, m):
            acc += atoms[end].digits
            if len(acc) > 14:
                break
            kind, reason = _is_valid_vn_phone(
                acc,
                had_plus=atoms[pos].had_plus,
                has_phone_ctx=has_phone_ctx,
                include_landline=include_landline,
            )
            if kind is not None and reason is not None:
                rest = solve(end + 1)
                if rest is not None:
                    res = [(atoms[pos].start_idx, atoms[end].end_idx, kind, reason, acc)] + rest
                    memo[pos] = res
                    return res
        memo[pos] = None
        return None

    parts = solve(0)
    if parts and len(parts) >= 2:
        return parts
    return None


def _needs_review_from_run(run: NumericRun, threshold: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if run.min_confidence is None or run.min_confidence < threshold:
        reasons.append("low_asr_confidence")
    if run.has_hesitation_bridge:
        reasons.append("hesitation_bridged")
    if run.has_ambiguous_compound:
        reasons.append("ambiguous_spoken_compound")
    return bool(reasons), reasons


class VietnamesePhoneDetector:
    name = "vietnamese_phone"
    entity = "phone"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        cfg = ctx.config
        matched_run_indices: set[int] = set()

        for run_idx, run in enumerate(ctx.numeric_runs):
            has_ctx = _has_context_phrase(ctx, run.start_idx, run.end_idx, PHONE_CONTEXT_PHRASES)
            kind, primary_reason = _is_valid_vn_phone(
                run.digits,
                had_plus=run.had_plus,
                has_phone_ctx=has_ctx,
                include_landline=cfg.include_landline,
            )
            if kind is not None and primary_reason is not None:
                matched_run_indices.add(run_idx)
                needs_review, extra_reasons = _needs_review_from_run(
                    run, cfg.low_confidence_threshold
                )
                reasons = [primary_reason]
                if run.has_compound:
                    reasons.append("spoken_compound_number")
                if run.has_repeat_shorthand:
                    reasons.append("spoken_repeat_shorthand")
                if has_ctx:
                    reasons.append("context_phone_cue")
                reasons.extend(extra_reasons)

                score = 0.96 if has_ctx else 0.92
                if needs_review:
                    score = min(score, 0.78)
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=run.start,
                            end=run.end,
                            kind=kind,
                            action="mask_and_review" if needs_review else "mask",
                            detector=self.name,
                            score=score,
                            min_word_confidence=run.min_confidence,
                            token_count=run.token_count,
                            digit_count=len(run.digits),
                            reasons=tuple(reasons),
                        ),
                        priority=100,
                        secret_value=run.digits,
                    )
                )
                continue

            # Back-to-back phone numbers spoken without pause or separator word
            parts = _try_partition_adjacent_phones(
                run,
                ctx.words,
                has_phone_ctx=has_ctx,
                include_landline=cfg.include_landline,
            )
            if parts is not None:
                matched_run_indices.add(run_idx)
                for s_idx, e_idx, p_kind, p_reason, p_digits in parts:
                    confs = [ctx.words[k].confidence for k in range(s_idx, e_idx + 1)]
                    min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                    reasons = [p_reason, "adjacent_phone_split"]
                    if min_c is None or min_c < cfg.low_confidence_threshold:
                        reasons.append("low_asr_confidence")
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=ctx.words[s_idx].start,
                                end=ctx.words[e_idx].end,
                                kind=p_kind,
                                action="mask_and_review",
                                detector=self.name,
                                score=0.84,
                                min_word_confidence=min_c,
                                token_count=e_idx - s_idx + 1,
                                digit_count=len(p_digits),
                                reasons=tuple(reasons),
                            ),
                            priority=95,
                            secret_value=p_digits,
                        )
                    )
                continue

            # Near-miss numeric spans that could be ASR-dropped/inserted phone numbers
            if len(run.digits) in (9, 10, 11, 12) and run.digits.startswith(("0", "84")):
                reasons = ["ambiguous_phone_length_or_prefix"]
                if has_ctx:
                    reasons.append("context_phone_cue")
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=run.start,
                            end=run.end,
                            kind="ambiguous_numeric_span",
                            action="review",
                            detector=self.name,
                            score=0.60 if has_ctx else 0.45,
                            min_word_confidence=run.min_confidence,
                            token_count=run.token_count,
                            digit_count=len(run.digits),
                            reasons=tuple(reasons),
                        ),
                        priority=20,
                        secret_value=run.digits,
                    )
                )
            elif has_ctx and VN_MISSING_ZERO_MOBILE_RE.fullmatch(run.digits):
                # Speaker or ASR dropped leading "0" right after "số điện thoại là..."
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=run.start,
                            end=run.end,
                            kind="ambiguous_numeric_span",
                            action="review",
                            detector=self.name,
                            score=0.68,
                            min_word_confidence=run.min_confidence,
                            token_count=run.token_count,
                            digit_count=len(run.digits),
                            reasons=("context_phone_missing_leading_zero", "context_phone_cue"),
                        ),
                        priority=25,
                        secret_value=run.digits,
                    )
                )

        # Breath-pause split recovery AND 1-token ASR corruption recovery
        runs = ctx.numeric_runs
        for idx in range(len(runs) - 1):
            if idx in matched_run_indices or (idx + 1) in matched_run_indices:
                continue
            r1, r2 = runs[idx], runs[idx + 1]

            # Case 1: Adjacent in word stream with breath pause (max_gap < gap <= review_join_gap)
            if r2.start_idx == r1.end_idx + 1:
                gap = r2.start - r1.end
                if not (cfg.max_gap < gap <= cfg.review_join_gap):
                    continue
                combined = r1.digits + r2.digits
                has_ctx = _has_context_phrase(ctx, r1.start_idx, r2.end_idx, PHONE_CONTEXT_PHRASES)
                c_kind, c_reason = _is_valid_vn_phone(
                    combined,
                    had_plus=r1.had_plus,
                    has_phone_ctx=has_ctx,
                    include_landline=cfg.include_landline,
                )
                if c_kind is not None and c_reason is not None:
                    min_c = (
                        None
                        if (r1.min_confidence is None or r2.min_confidence is None)
                        else min(r1.min_confidence, r2.min_confidence)
                    )
                    reasons = [c_reason, "pause_split_phone_candidate"]
                    if has_ctx:
                        reasons.append("context_phone_cue")
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=r1.start,
                                end=r2.end,
                                kind="split_phone_candidate",
                                action="review",
                                detector=self.name,
                                score=0.70 if has_ctx else 0.58,
                                min_word_confidence=min_c,
                                token_count=r2.end_idx - r1.start_idx + 1,
                                digit_count=len(combined),
                                reasons=tuple(reasons),
                            ),
                            priority=40,
                            secret_value=combined,
                        )
                    )
                continue

            # Case 2: Single-token ASR substitution corruption inside a spoken phone number
            # e.g., "không chín tám bảy sáu năm bồn ba hai một" ("bốn" misheard as "bồn")
            if cfg.allow_asr_corruption_recovery and r2.start_idx == r1.end_idx + 2:
                mid = r1.end_idx + 1
                mid_tok = ctx.tokens[mid]
                if not mid_tok or len(mid_tok) > 7 or mid_tok in CORRUPTION_BRIDGE_STOP_WORDS:
                    continue
                if (ctx.words[mid].start - r1.end) > cfg.max_gap or (r2.start - ctx.words[mid].end) > cfg.max_gap:
                    continue

                total_len = len(r1.digits) + 1 + len(r2.digits)
                known_digit = ASR_DIGIT_CONFUSIONS.get(mid_tok)
                has_ctx = _has_context_phrase(ctx, r1.start_idx, r2.end_idx, PHONE_CONTEXT_PHRASES)

                # If known phonetic confusion, verify exact reconstructed VN phone
                if known_digit is not None:
                    reconstructed = r1.digits + known_digit + r2.digits
                    rk, rr = _is_valid_vn_phone(
                        reconstructed,
                        had_plus=r1.had_plus,
                        has_phone_ctx=has_ctx,
                        include_landline=cfg.include_landline,
                    )
                    if rk is not None and rr is not None:
                        matched_run_indices.add(idx)
                        matched_run_indices.add(idx + 1)
                        confs = [ctx.words[k].confidence for k in range(r1.start_idx, r2.end_idx + 1)]
                        min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                        reasons = [rr, "asr_phonetic_confusion_recovered"]
                        if has_ctx:
                            reasons.append("context_phone_cue")
                        out.append(
                            _Candidate(
                                finding=Finding(
                                    start=r1.start,
                                    end=r2.end,
                                    kind=rk,
                                    action="mask_and_review",
                                    detector=self.name,
                                    score=0.84 if has_ctx else 0.78,
                                    min_word_confidence=min_c,
                                    token_count=r2.end_idx - r1.start_idx + 1,
                                    digit_count=total_len,
                                    reasons=tuple(reasons),
                                ),
                                priority=92,
                                secret_value=reconstructed,
                            )
                        )
                        continue

                # General single-token corruption with intact valid prefix
                valid_mobile_prefix = (
                    total_len == 10
                    and len(r1.digits) >= 2
                    and r1.digits[0] == "0"
                    and r1.digits[1] in "35789"
                )
                valid_intl_prefix = (
                    total_len == 11
                    and len(r1.digits) >= 3
                    and r1.digits.startswith("84")
                    and r1.digits[2] in "35789"
                )
                valid_landline_prefix = (
                    cfg.include_landline
                    and total_len == 11
                    and len(r1.digits) >= 2
                    and r1.digits.startswith("02")
                )
                weak_zero_prefix = total_len == 10 and r1.digits == "0" and len(r2.digits) == 8

                if valid_mobile_prefix or valid_intl_prefix or valid_landline_prefix:
                    matched_run_indices.add(idx)
                    matched_run_indices.add(idx + 1)
                    confs = [ctx.words[k].confidence for k in range(r1.start_idx, r2.end_idx + 1)]
                    min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                    c_kind = "phone_landline" if valid_landline_prefix else "phone"
                    reasons = ["asr_single_token_corruption_recovered"]
                    if has_ctx:
                        reasons.append("context_phone_cue")
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=r1.start,
                                end=r2.end,
                                kind=c_kind,
                                action="mask_and_review",
                                detector=self.name,
                                score=0.80 if has_ctx else 0.74,
                                min_word_confidence=min_c,
                                token_count=r2.end_idx - r1.start_idx + 1,
                                digit_count=total_len,
                                reasons=tuple(reasons),
                            ),
                            priority=89,
                            secret_value=r1.digits + r2.digits,
                        )
                    )
                elif weak_zero_prefix:
                    confs = [ctx.words[k].confidence for k in range(r1.start_idx, r2.end_idx + 1)]
                    min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                    out.append(
                        _Candidate(
                            finding=Finding(
                                start=r1.start,
                                end=r2.end,
                                kind="ambiguous_numeric_span",
                                action="mask_and_review" if has_ctx else "review",
                                detector=self.name,
                                score=0.72 if has_ctx else 0.56,
                                min_word_confidence=min_c,
                                token_count=r2.end_idx - r1.start_idx + 1,
                                digit_count=total_len,
                                reasons=("asr_single_token_corruption_candidate",)
                                + (("context_phone_cue",) if has_ctx else ()),
                            ),
                            priority=45,
                            secret_value=r1.digits + r2.digits,
                        )
                    )

        return out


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


class SpokenEmailDetector:
    name = "vietnamese_email"
    entity = "email"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        words = ctx.words
        tokens = ctx.tokens
        raw_tokens = ctx.raw_tokens
        cfg = ctx.config
        n = len(words)
        email_gap = max(cfg.max_gap, 0.85)
        used_indices: set[int] = set()

        # Pass 1: Direct written email tokens (e.g. "sample@example.org")
        for i, raw in enumerate(raw_tokens):
            if "@" in raw and WRITTEN_EMAIL_RE.fullmatch(raw):
                used_indices.add(i)
                conf = words[i].confidence
                low_conf = conf is None or conf < cfg.low_confidence_threshold
                reasons = ["written_email_token"]
                if low_conf:
                    reasons.append("low_asr_confidence")
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=words[i].start,
                            end=words[i].end,
                            kind="email",
                            action="mask_and_review" if low_conf else "mask",
                            detector=self.name,
                            score=0.95 if not low_conf else 0.78,
                            min_word_confidence=conf,
                            token_count=1,
                            digit_count=sum(ch.isdigit() for ch in raw),
                            reasons=tuple(reasons),
                        ),
                        priority=96,
                        secret_value=raw,
                    )
                )

        # Pass 2: Vietnamese spoken/spelled emails anchored at "a còng" / "a móc" / "at" / "@"
        i = 0
        while i < n:
            if i in used_indices:
                i += 1
                continue

            at_start: int | None = None
            at_end: int | None = None
            at_is_weak = False

            if (
                i + 1 < n
                and (tokens[i], tokens[i + 1]) in EMAIL_AT_PAIRS
                and (words[i + 1].start - words[i].end) <= email_gap
            ):
                at_start, at_end = i, i + 1
            elif tokens[i] in EMAIL_AT_SINGLE:
                at_start, at_end = i, i
            elif tokens[i] == "at":
                at_start, at_end = i, i
                at_is_weak = True

            if at_start is None or at_end is None:
                i += 1
                continue

            # Parse domain + TLD to the right of @
            right_end = self._scan_domain_right(words, tokens, raw_tokens, at_end, email_gap, at_is_weak)
            if right_end is None:
                i += 1
                continue

            # Parse local-part to the left of @
            left_start = self._scan_local_left(words, tokens, raw_tokens, at_start, email_gap, used_indices)
            if left_start is None:
                i = right_end + 1
                continue

            for k in range(left_start, right_end + 1):
                used_indices.add(k)

            confs = [words[k].confidence for k in range(left_start, right_end + 1)]
            min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
            low_conf = min_c is None or min_c < cfg.low_confidence_threshold
            reasons = ["spoken_vn_email"]
            if low_conf:
                reasons.append("low_asr_confidence")

            # Build normalized secret marker only for in-memory anti-leak check
            secret_marker = " ".join(tokens[left_start : right_end + 1])
            out.append(
                _Candidate(
                    finding=Finding(
                        start=words[left_start].start,
                        end=words[right_end].end,
                        kind="email",
                        action="mask_and_review" if low_conf else "mask",
                        detector=self.name,
                        score=0.90 if not low_conf else 0.76,
                        min_word_confidence=min_c,
                        token_count=right_end - left_start + 1,
                        digit_count=sum(
                            1 for k in range(left_start, right_end + 1)
                            if tokens[k].isdigit() or tokens[k] in STANDALONE_VARIANT_DIGITS
                        ),
                        reasons=tuple(reasons),
                    ),
                    priority=94,
                    secret_value=secret_marker,
                )
            )
            i = right_end + 1

        return out

    @staticmethod
    def _scan_domain_right(
        words: Sequence[Word],
        tokens: Sequence[str],
        raw_tokens: Sequence[str],
        at_end: int,
        email_gap: float,
        at_is_weak: bool,
    ) -> int | None:
        n = len(words)
        j = at_end + 1
        if j >= n or (words[j].start - words[at_end].end) > email_gap:
            return None

        # Case A: ASR already joined domain+TLD in one token, e.g. "a còng gmail.com"
        raw_j = raw_tokens[j]
        if "." in raw_j:
            parts = [p for p in raw_j.split(".") if p]
            if len(parts) >= 2 and parts[-1] in EMAIL_TLDS and all(
                ASCII_WORD_RE.fullmatch(p) for p in parts
            ):
                if at_is_weak and parts[0] not in EMAIL_KNOWN_DOMAINS:
                    return None
                return j

        # Case B: spoken "gmail chấm com [chấm vn]"
        dom = tokens[j]
        if not ASCII_WORD_RE.fullmatch(dom):
            return None
        if at_is_weak and dom not in EMAIL_KNOWN_DOMAINS:
            return None

        k = j + 1
        last_valid_end: int | None = None
        while k + 1 < n:
            if (words[k].start - words[k - 1].end) > email_gap:
                break
            if tokens[k] not in EMAIL_DOT_WORDS:
                break
            if (words[k + 1].start - words[k].end) > email_gap:
                break
            part = tokens[k + 1]
            if part in EMAIL_TLDS:
                last_valid_end = k + 1
                k += 2
                continue
            if ASCII_WORD_RE.fullmatch(part) and len(part) <= 24:
                # subdomain like "hcmut chấm edu chấm vn"
                k += 2
                continue
            break

        return last_valid_end

    @staticmethod
    def _scan_local_left(
        words: Sequence[Word],
        tokens: Sequence[str],
        raw_tokens: Sequence[str],
        at_start: int,
        email_gap: float,
        used_indices: set[int],
    ) -> int | None:
        left: int | None = None
        cursor = at_start - 1
        steps = 0

        while cursor >= 0 and steps < 20:
            if cursor in used_indices:
                break
            next_idx = at_start if left is None else left
            if (words[next_idx].start - words[cursor].end) > email_gap:
                break

            tok = tokens[cursor]
            if tok in EMAIL_STOP_WORDS:
                break

            # Two-word local connector ("gạch dưới", "gạch ngang")
            if (
                cursor - 1 >= 0
                and (tokens[cursor - 1], tok) in EMAIL_LOCAL_CONNECTOR_PAIRS
                and (words[cursor].start - words[cursor - 1].end) <= email_gap
            ):
                if left is None:
                    break
                left = cursor - 1
                cursor -= 2
                steps += 2
                continue

            if tok in EMAIL_LOCAL_CONNECTOR_SINGLE:
                if left is None:
                    break
                left = cursor
                cursor -= 1
                steps += 1
                continue

            is_local_part = (
                bool(EMAIL_LOCAL_WORD_RE.fullmatch(tok))
                or tok in STANDALONE_VARIANT_DIGITS
                or bool(re.fullmatch(r"[0-9]+", raw_tokens[cursor]))
            )
            if not is_local_part:
                break

            # If we already have a multi-character non-spelled username token (e.g. "nguyenvana"),
            # avoid swallowing a normal unrelated English word before it unless bridged by a connector
            # or digits/single letters.
            if (
                left is not None
                and len(tok) > 1
                and tok not in STANDALONE_VARIANT_DIGITS
                and not tok.isdigit()
                and len(tokens[left]) > 1
                and tokens[left] not in EMAIL_LOCAL_CONNECTOR_SINGLE
                and tokens[left] not in STANDALONE_VARIANT_DIGITS
                and not tokens[left].isdigit()
            ):
                # Allow short typical Vietnamese surname/given-name parts (<= 7 chars)
                # like "minh tran" or "nguyen van a", up to 3 words.
                if len(tok) > 8 or steps >= 4:
                    break

            left = cursor
            cursor -= 1
            steps += 1

        # Trim any leading connector that has nothing before it
        while left is not None and left < at_start and tokens[left] in EMAIL_LOCAL_CONNECTOR_SINGLE:
            left += 1
        if left is not None and left >= at_start:
            return None
        return left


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


class VietnameseDOBDetector:
    """Opt-in context-gated Vietnamese Date of Birth detector."""

    name = "vietnamese_dob"
    entity = "dob"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        words = ctx.words
        tokens = ctx.tokens
        raw_tokens = ctx.raw_tokens
        cfg = ctx.config
        n = len(words)
        date_gap = max(cfg.max_gap, 0.75)

        i = 0
        while i < n:
            matched_cue_len = 0
            for phrase in DOB_CONTEXT_PHRASES:
                plen = len(phrase)
                if i + plen <= n and tuple(tokens[i : i + plen]) == phrase:
                    matched_cue_len = plen
                    break
            if matched_cue_len == 0:
                i += 1
                continue

            cue_end = i + matched_cue_len - 1
            # Allow optional filler words ("của", "tôi", "em", "anh", "chị", "là") after cue
            j = cue_end + 1
            while (
                j < n
                and (words[j].start - words[j - 1].end) <= date_gap
                and tokens[j] in ("của", "tôi", "em", "anh", "chị", "là", "vào")
            ):
                j += 1

            if j >= n or (words[j].start - words[j - 1].end) > date_gap:
                i = cue_end + 1
                continue

            # Collect contiguous date-bearing tokens (digits, spoken digits, tháng, năm, slash dates)
            span_start = j
            span_end: int | None = None
            digit_tokens = 0
            k = j
            while k < n and (k == j or (words[k].start - words[k - 1].end) <= date_gap):
                tk = tokens[k]
                rk = raw_tokens[k]
                if DOB_SLASH_DATE_RE.fullmatch(rk) or rk.isdigit():
                    digit_tokens += 1
                    span_end = k
                    k += 1
                    continue
                if tk in STANDALONE_VARIANT_DIGITS or tk in ("mười", "mươi", "trăm", "linh", "lẻ"):
                    digit_tokens += 1
                    span_end = k
                    k += 1
                    continue
                if tk in ("ngày", "tháng", "năm", "/", "-") and span_end is not None:
                    # Peek ahead for numeric continuation
                    if k + 1 < n and (words[k + 1].start - words[k].end) <= date_gap:
                        nt = tokens[k + 1]
                        nr = raw_tokens[k + 1]
                        if (
                            nt in STANDALONE_VARIANT_DIGITS
                            or nt in ("mười", "mươi", "trăm")
                            or nr.isdigit()
                            or DOB_SLASH_DATE_RE.fullmatch(nr)
                        ):
                            k += 1
                            continue
                break

            if span_end is not None and digit_tokens >= 1:
                confs = [words[m].confidence for m in range(span_start, span_end + 1)]
                min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                low_conf = min_c is None or min_c < cfg.low_confidence_threshold
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=words[span_start].start,
                            end=words[span_end].end,
                            kind="dob",
                            action="mask_and_review" if (low_conf or digit_tokens < 2) else "mask",
                            detector=self.name,
                            score=0.86 if not low_conf else 0.74,
                            min_word_confidence=min_c,
                            token_count=span_end - span_start + 1,
                            digit_count=digit_tokens,
                            reasons=("context_dob_cue",)
                            + (("low_asr_confidence",) if low_conf else ()),
                        ),
                        priority=80,
                        secret_value=" ".join(tokens[span_start : span_end + 1]),
                    )
                )
                i = span_end + 1
            else:
                i = cue_end + 1
        return out


class VietnamesePersonNameCueDetector:
    """Opt-in review-only Vietnamese self-introduction person name detector.

    Flags 2-4 tokens immediately following explicit introduction phrases like
    'họ và tên là ...' or 'em tên là ...' with action='review' for human QA.
    """

    name = "vietnamese_person_name_cue"
    entity = "person_name"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        words = ctx.words
        tokens = ctx.tokens
        cfg = ctx.config
        n = len(words)
        name_gap = max(cfg.max_gap, 0.55)

        i = 0
        while i < n:
            matched_len = 0
            for phrase in NAME_INTRO_PHRASES:
                plen = len(phrase)
                if i + plen <= n and tuple(tokens[i : i + plen]) == phrase:
                    matched_len = plen
                    break
            if matched_len == 0:
                i += 1
                continue

            cue_end = i + matched_len - 1
            j = cue_end + 1
            if j >= n or (words[j].start - words[cue_end].end) > name_gap:
                i = cue_end + 1
                continue

            span_start = j
            span_end = j - 1
            k = j
            while k < n and (k - j) < 4:
                if k > j and (words[k].start - words[k - 1].end) > name_gap:
                    break
                tk = tokens[k]
                if not tk or tk in NAME_TERMINATOR_WORDS or any(ch.isdigit() for ch in tk):
                    break
                if not tk.isalpha():
                    break
                span_end = k
                # Stop after sentence-ending punctuation on the raw word
                if words[k].text.rstrip().endswith((".", ",", ";", "!", "?")):
                    break
                k += 1

            count = span_end - span_start + 1
            if 2 <= count <= 4:
                confs = [words[m].confidence for m in range(span_start, span_end + 1)]
                min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=words[span_start].start,
                            end=words[span_end].end,
                            kind="person_name",
                            action="review",
                            detector=self.name,
                            score=0.65,
                            min_word_confidence=min_c,
                            token_count=count,
                            digit_count=0,
                            reasons=("context_person_name_intro", "heuristic_requires_human_review"),
                        ),
                        priority=55,
                        secret_value=" ".join(tokens[span_start : span_end + 1]),
                    )
                )
                i = span_end + 1
            else:
                i = cue_end + 1
        return out


DETECTOR_REGISTRY: dict[str, Detector] = {
    "phone": VietnamesePhoneDetector(),
    "cccd": VietnameseCCCDDetector(),
    "email": SpokenEmailDetector(),
    "payment_card": PaymentCardDetector(),
    "otp": ContextGatedOTPDetector(),
    "bank_account": ContextGatedBankAccountDetector(),
    "dob": VietnameseDOBDetector(),
    "person_name": VietnamesePersonNameCueDetector(),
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
