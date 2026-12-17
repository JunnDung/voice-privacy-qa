"""Vietnamese phone number detector (mobile, landline, written forms)."""

from __future__ import annotations

import re
from typing import Sequence

from voice_privacy_qa.detectors.core import (
    _Candidate,
    DetectionContext,
    _has_context_phrase,
)
from voice_privacy_qa.models import Finding, Word
from voice_privacy_qa.normalize_vi import NumericRun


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


VN_MOBILE_RE = re.compile(r"(?:0|84|0084)[35789][0-9]{8}\Z")
VN_MOBILE_PLUS_ZERO_RE = re.compile(r"840[35789][0-9]{8}\Z")
VN_LANDLINE_RE = re.compile(r"(?:0|84|0084)2[0-9]{9}\Z")
VN_MISSING_ZERO_MOBILE_RE = re.compile(r"[35789][0-9]{8}\Z")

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
