"""Spoken/written email address detector."""

from __future__ import annotations

import re

from typing import Sequence

from voice_privacy_qa.detectors.core import _Candidate, DetectionContext
from voice_privacy_qa.models import Finding, Word
from voice_privacy_qa.normalize_vi import STANDALONE_VARIANT_DIGITS


WRITTEN_EMAIL_RE = re.compile(
    r"^[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)+$",
    re.IGNORECASE,
)

EMAIL_STOP_WORDS = frozenset(
    {
        "email", "mail", "gmail", "là", "của", "tôi", "em", "anh", "chị",
        "mình", "gửi", "vào", "về", "cho", "tới", "qua", "nhé", "nha", "ạ",
        "địa", "chỉ", "tài", "khoản", "liên", "hệ", "nhập", "viết", "đọc",
        "và", "hoặc", "hay", "có", "được", "rồi", "dùng", "sử",
        "dụng", "bằng", "theo", "nhận", "hóa", "đơn", "báo", "cáo", "ở",
        "tại", "đây", "nhá", "vâng", "dạ", "ok", "okay", "với",
    }
)

EMAIL_TLDS = frozenset(
    {
        "com", "vn", "net", "org", "edu", "gov", "io", "co", "ai", "dev",
        "info", "biz", "me", "app", "xyz", "uk", "us", "jp", "sg", "au",
        "online", "site", "tech", "store", "shop", "pro", "asia", "tv", "cc",
        "id", "vip", "top", "link", "blog", "cloud", "digital", "network",
        "global", "mobi", "name", "email", "live", "icu", "club", "space",
        "website", "media", "news", "group", "team", "world", "today", "life",
        "center", "academy", "school", "care", "finance", "capital", "market",
        "legal", "software", "page", "host", "press", "wiki", "zone",
    }
)

EMAIL_KNOWN_DOMAINS = frozenset(
    {
        "gmail", "yahoo", "outlook", "hotmail", "icloud", "proton", "protonmail",
        "live", "msn", "zoho", "fpt", "vnpt", "viettel", "vnu", "hust",
        "company", "example", "test", "work", "mail",
        "yandex", "gmx", "fastmail", "tutanota",
        # Vietnamese universities / institutions frequently spoken in emails.
        "hcmut", "neu", "ueh", "ftu", "rmit", "vinuni", "vku", "ptit", "utc",
        "dut", "hcmue", "sgu", "tdtu", "buh", "hvnh", "haui", "hnue",
    }
)

EMAIL_DOT_WORDS = frozenset({"chấm", "dot", "."})
EMAIL_AT_SINGLE = frozenset({"acòng", "acong", "amóc", "amoc", "@"})
EMAIL_AT_PAIRS = frozenset({("a", "còng"), ("a", "móc"), ("a", "vòng"), ("a", "còn")})
EMAIL_LOCAL_CONNECTOR_SINGLE = frozenset({"chấm", "dot", "gạch", "underscore", "dash", "-", "_", "."})
EMAIL_LOCAL_CONNECTOR_PAIRS = frozenset({("gạch", "dưới"), ("gạch", "ngang")})

ASCII_WORD_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
EMAIL_LOCAL_WORD_RE = re.compile(r"^[\w][\w._-]*$", re.UNICODE)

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
