"""Vietnamese date-of-birth, person-name and address cue detectors (review-first)."""

from __future__ import annotations

import re

from voice_privacy_qa.detectors.core import (
    _Candidate,
    DetectionContext,
)
from voice_privacy_qa.models import Finding
from voice_privacy_qa.normalize_vi import STANDALONE_VARIANT_DIGITS


DOB_SLASH_DATE_RE = re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")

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


ADDRESS_CUE_PHRASES: tuple[tuple[str, ...], ...] = (
    ("địa", "chỉ"),
    ("nơi", "ở"),
    ("chỗ", "ở"),
    ("nhà", "ở"),
)

ADDRESS_FILLER_WORDS = frozenset(
    {
        "của", "tôi", "em", "anh", "chị", "mình", "là", "ở", "tại",
        "hiện", "đang", "nhà", "vẫn", "thì", "cũng",
    }
)

ADDRESS_TERMINATOR_WORDS = frozenset(
    {
        "ạ", "nhé", "nha", "nhá", "nhỉ", "vâng", "dạ", "cảm", "cám", "ơn", "ok", "okay",
        "điện", "thoại", "sđt", "sdt", "email", "mail", "căn", "cước", "cccd", "cmnd",
        "sinh", "mã", "thẻ", "tài", "khoản", "otp", "gọi", "liên", "hệ", "zalo",
        "và", "hoặc", "nhưng", "vì", "nên", "để", "cho", "vào", "tới",
    }
)


class VietnameseAddressCueDetector:
    """Opt-in review-only Vietnamese address detector after explicit cues.

    Free-form addresses are long, heterogeneous spans, so this detector never
    auto-masks: it flags the token span following cues like "địa chỉ là ..."
    with action='review' for human QA (consistent with the documented limits).
    """

    name = "vietnamese_address_cue"
    entity = "address"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        out: list[_Candidate] = []
        words = ctx.words
        tokens = ctx.tokens
        raw_tokens = ctx.raw_tokens
        cfg = ctx.config
        n = len(words)
        addr_gap = max(cfg.max_gap, 0.60)

        i = 0
        while i < n:
            matched_len = 0
            for phrase in ADDRESS_CUE_PHRASES:
                plen = len(phrase)
                if i + plen <= n and tuple(tokens[i : i + plen]) == phrase:
                    matched_len = plen
                    break
            if matched_len == 0:
                i += 1
                continue

            cue_end = i + matched_len - 1
            j = cue_end + 1
            while (
                j < n
                and (words[j].start - words[j - 1].end) <= addr_gap
                and tokens[j] in ADDRESS_FILLER_WORDS
            ):
                j += 1
            if j >= n or (words[j].start - words[j - 1].end) > addr_gap:
                i = cue_end + 1
                continue

            span_start = j
            span_end = j - 1
            alpha_tokens = 0
            k = j
            while k < n and (k - span_start) < 16:
                if k > span_start and (words[k].start - words[k - 1].end) > addr_gap:
                    break
                tk = tokens[k]
                if not tk or tk in ADDRESS_TERMINATOR_WORDS:
                    break
                if not (tk.isalpha() or any(ch.isdigit() for ch in tk)):
                    break
                span_end = k
                if tk.isalpha() and len(tk) >= 2:
                    alpha_tokens += 1
                if words[k].text.rstrip().endswith((".", ",", ";", "!", "?")):
                    break
                k += 1

            count = span_end - span_start + 1
            if count >= 2 and alpha_tokens >= 1:
                confs = [words[m].confidence for m in range(span_start, span_end + 1)]
                min_c = None if any(c is None for c in confs) else min(c for c in confs if c is not None)
                out.append(
                    _Candidate(
                        finding=Finding(
                            start=words[span_start].start,
                            end=words[span_end].end,
                            kind="address",
                            action="review",
                            detector=self.name,
                            score=0.60,
                            min_word_confidence=min_c,
                            token_count=count,
                            digit_count=sum(
                                1 for m in range(span_start, span_end + 1)
                                if any(ch.isdigit() for ch in raw_tokens[m])
                            ),
                            reasons=("context_address_cue", "heuristic_requires_human_review"),
                        ),
                        priority=50,
                        secret_value=" ".join(tokens[span_start : span_end + 1]),
                    )
                )
                i = span_end + 1
            else:
                i = cue_end + 1
        return out
