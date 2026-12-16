"""Vietnamese spoken-form & number normalizer for timestamped word streams.

Handles:
- Standard single spoken digits and regional/ASR variants:
  không/linh/lẻ, một/mốt, hai, ba, bốn/tư, năm/lăm/nhăm, sáu, bảy/bẩy, tám, chín
- Compound Vietnamese tens and hundreds commonly used when reading phone/ID blocks:
  mười lăm (15), sáu mươi lăm (65), hai mươi mốt (21), ba trăm linh năm (305),
  hai trăm lẻ một (201), ba trăm bốn lăm (345), hai trăm rưỡi (250), ba trăm (300)
- Spoken repeated-digit shorthands:
  đôi/đúp/kép/double X (XX), tam hoa/triple X (XXX), tứ quý X (XXXX),
  ngũ quý X (XXXXX), hai/ba/bốn/năm số/con X
- Spoken international prefix: cộng tám tư / dấu cộng 84 -> +84
- Mid-run separators (chấm, gạch ngang, phẩy, -, ., /) and optional hesitation fillers
- Context exclusions preventing Vietnamese homonyms (thứ hai, chị Linh, anh Tư,
  sinh năm 1995) from corrupting adjacent phone/ID runs.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Sequence

from voice_privacy_qa.models import Word

BASE_DIGITS: dict[str, str] = {
    "không": "0",
    "một": "1",
    "hai": "2",
    "ba": "3",
    "bốn": "4",
    "năm": "5",
    "sáu": "6",
    "bảy": "7",
    "tám": "8",
    "chín": "9",
}

STANDALONE_VARIANT_DIGITS: dict[str, str] = {
    **BASE_DIGITS,
    "mốt": "1",
    "tư": "4",
    "lăm": "5",
    "nhăm": "5",
    "bẩy": "7",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

# "linh" and "lẻ" represent zero only inside an already-started run or compound hundred
# so personal names like "chị Linh" or "bán lẻ" never corrupt a following phone number.
MID_RUN_ZERO_WORDS = frozenset({"linh", "lẻ"})

UNIT_NONZERO_DIGITS: dict[str, str] = {
    k: v for k, v in STANDALONE_VARIANT_DIGITS.items() if v != "0"
}

TENS_DIGIT_WORDS: dict[str, str] = {
    "hai": "2",
    "ba": "3",
    "bốn": "4",
    "tư": "4",
    "năm": "5",
    "sáu": "6",
    "bảy": "7",
    "bẩy": "7",
    "tám": "8",
    "chín": "9",
}

REPEAT_COUNT_WORDS: dict[str, int] = {
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "sáu": 6,
}

PAIR_REPEAT_WORDS = frozenset({"đôi", "đúp", "kép", "double"})
TRIPLE_REPEAT_WORDS = frozenset({"triple"})

HONORIFIC_WORDS = frozenset(
    {"anh", "chị", "cô", "chú", "bác", "ông", "bà", "em", "bạn", "bé", "thầy"}
)
DAY_OF_WEEK_WORDS = frozenset({"hai", "ba", "tư", "bốn", "năm", "sáu", "bảy", "bẩy"})
NAME_HOMONYM_DIGITS = frozenset(
    {"linh", "tư", "năm", "sáu", "bảy", "bẩy", "tám", "chín", "hai", "ba", "bốn", "một"}
)

SINGLE_SEPARATORS = frozenset({"chấm", "phẩy", "gạch", "cách", "-", ".", "/"})
HESITATION_FILLERS = frozenset({"ờ", "à", "ừ", "ừm", "ơ", "uh", "um", "erm"})

RAW_NUMERIC_RE = re.compile(r"\(?[+]?\(?[0-9][0-9()./ -]*")
YEAR_RE = re.compile(r"(?:19|20)[0-9]{2}")

NEXT_COMPOUND_HEADS = frozenset({"trăm", "mươi", "chục", "số", "con"})

STRIP_CHARS = " \t\r\n.,:;!?\"'()[]{}“”‘’…"

PREFIX_COLON_RE = re.compile(r"^([^\s:@]+)[:=](.+)$")
INLINE_WORD_SEP_RE = re.compile(r"[-/;,]+")


def expand_compound_words(words: Sequence[Word]) -> list[Word]:
    """Split merged ASR/transcript tokens while preserving monotonic timestamps.

    Examples:
    - "sđt:0987654321"      -> ["sđt", "0987654321"]
    - "email:a@example.org"  -> ["email", "a@example.org"]
    - "không-chín-tám"      -> ["không", "chín", "tám"]
    - "0987,654,321"        -> ["0987", "654", "321"]
    Pure phone numbers ("0987-654-321", "+84.987.654.321") and written emails
    ("a-b@example.org") stay intact.
    """
    expanded: list[Word] = []
    for word in words:
        nfc = unicodedata.normalize("NFC", word.text).strip()
        if not nfc:
            expanded.append(word)
            continue

        parts: list[str] | None = None

        # 1. Key-value prefix like "sđt:0987654321", "otp:482916", "email:a@example.org"
        # Preserve the full [word.start, word.end] acoustic interval on the payload
        # (rhs) so merged-word splitting never clips leading audio of the PII.
        m_colon = PREFIX_COLON_RE.fullmatch(nfc)
        if m_colon and not nfc.lower().startswith(("http:", "https:")):
            lhs, rhs = m_colon.group(1).strip(), m_colon.group(2).strip()
            if lhs and rhs:
                expanded.append(Word(text=lhs, start=word.start, end=word.start, confidence=word.confidence))
                expanded.append(Word(text=rhs, start=word.start, end=word.end, confidence=word.confidence))
                continue

        # 2. Inline comma/semicolon/hyphen/slash joined spoken words (not raw phone / email)
        if parts is None and "@" not in nfc:
            cleaned_num = clean_numeric_token(nfc)
            if not RAW_NUMERIC_RE.fullmatch(cleaned_num):
                if any(sep in nfc for sep in ("-", "/", ";", ",")):
                    cand = [p.strip() for p in INLINE_WORD_SEP_RE.split(nfc) if p.strip()]
                    if len(cand) >= 2:
                        # Only split if at least one piece looks numeric/spoken-digit or '@'
                        if any(
                            clean_token(p) in STANDALONE_VARIANT_DIGITS
                            or clean_token(p) in MID_RUN_ZERO_WORDS
                            or clean_token(p) in ("cộng", "mười", "mươi", "trăm", "a", "còng", "móc", "chấm")
                            or bool(RAW_NUMERIC_RE.fullmatch(clean_numeric_token(p)))
                            for p in cand
                        ):
                            parts = cand

        if not parts or len(parts) == 1:
            expanded.append(word)
            continue

        # Proportional timestamp interpolation across [word.start, word.end]
        total_chars = sum(max(1, len(p)) for p in parts)
        span = max(0.0, word.end - word.start)
        cursor = word.start
        for idx, piece in enumerate(parts):
            weight = max(1, len(piece)) / total_chars
            sub_start = cursor
            sub_end = word.end if idx == len(parts) - 1 else min(word.end, cursor + span * weight)
            expanded.append(Word(text=piece, start=sub_start, end=sub_end, confidence=word.confidence))
            cursor = sub_end

    return expanded


@dataclass(frozen=True)
class NumericAtom:
    """One normalized digit-producing (or bridging) unit in a numeric run."""

    digits: str
    start_idx: int
    end_idx: int  # inclusive word index
    kind: str
    had_plus: bool = False
    ambiguous: bool = False


@dataclass(frozen=True)
class NumericRun:
    """Contiguous sequence of numeric atoms bounded by non-digits or pauses."""

    atoms: tuple[NumericAtom, ...]
    digits: str
    start_idx: int
    end_idx: int  # inclusive word index
    start: float
    end: float
    had_plus: bool
    has_spoken_words: bool
    has_compound: bool
    has_repeat_shorthand: bool
    has_hesitation_bridge: bool
    has_ambiguous_compound: bool
    min_confidence: float | None

    @property
    def token_count(self) -> int:
        return self.end_idx - self.start_idx + 1


def clean_token(text: str) -> str:
    """Unicode-NFC normalize, lowercase, and strip outer punctuation."""
    return unicodedata.normalize("NFC", text).lower().strip(STRIP_CHARS)


def clean_numeric_token(text: str) -> str:
    """Strip outer whitespace/sentence punctuation while keeping leading '+'."""
    return unicodedata.normalize("NFC", text).lower().strip(" \t\r\n.,:;!?\"'[]{}“”‘’…")


def digits(text: str) -> str | None:
    """Backwards-compatible single-token digit normalizer."""
    tok = clean_numeric_token(text)
    if tok in STANDALONE_VARIANT_DIGITS:
        return STANDALONE_VARIANT_DIGITS[tok]
    if tok in MID_RUN_ZERO_WORDS:
        return "0"
    if not RAW_NUMERIC_RE.fullmatch(tok):
        return None
    return re.sub(r"[^0-9]", "", tok)


def _within_gap(words: Sequence[Word], left_idx: int, right_idx: int, max_gap: float) -> bool:
    return (words[right_idx].start - words[left_idx].end) <= max_gap


def _single_digit_value(tok: str, *, allow_mid_zero: bool = True) -> str | None:
    if tok in STANDALONE_VARIANT_DIGITS:
        return STANDALONE_VARIANT_DIGITS[tok]
    if allow_mid_zero and tok in MID_RUN_ZERO_WORDS:
        return "0"
    if len(tok) == 1 and tok.isdigit():
        return tok
    return None


def _build_excluded_indices(words: Sequence[Word], tokens: Sequence[str], max_gap: float) -> set[int]:
    """Identify indices where Vietnamese homonyms are clearly non-numeric context."""
    excluded: set[int] = set()
    n = len(tokens)
    for i, tok in enumerate(tokens):
        # 1. "thứ hai", "thứ tư", "thứ năm", etc. (days of week / ordinals)
        if tok == "thứ" and i + 1 < n and _within_gap(words, i, i + 1, max_gap):
            if tokens[i + 1] in DAY_OF_WEEK_WORDS:
                excluded.add(i + 1)

        # 2. Honorific + personal name homonym ("chị Linh", "anh Tư", "cô Bảy")
        # Only exclude when NOT followed immediately by another spoken digit word,
        # unless the next token is already a multi-digit phone-like numeric block.
        if tok in HONORIFIC_WORDS and i + 1 < n and _within_gap(words, i, i + 1, max_gap):
            nxt = tokens[i + 1]
            if nxt in NAME_HOMONYM_DIGITS:
                if i + 2 >= n:
                    excluded.add(i + 1)
                else:
                    nxt2 = clean_numeric_token(words[i + 2].text)
                    nxt2_is_multi_raw = bool(RAW_NUMERIC_RE.fullmatch(nxt2)) and len(
                        re.sub(r"[^0-9]", "", nxt2)
                    ) >= 3
                    nxt2_is_spoken = tokens[i + 2] in STANDALONE_VARIANT_DIGITS
                    if nxt2_is_multi_raw or not nxt2_is_spoken:
                        excluded.add(i + 1)

        # 3. "năm" as calendar "year" ("sinh năm 1995", "năm 2026")
        if tok == "năm":
            if i > 0 and tokens[i - 1] == "sinh" and _within_gap(words, i - 1, i, max_gap):
                excluded.add(i)
            elif i + 1 < n and _within_gap(words, i, i + 1, max_gap):
                nxt_raw = clean_numeric_token(words[i + 1].text)
                if YEAR_RE.fullmatch(nxt_raw):
                    excluded.add(i)
                elif len(re.sub(r"[^0-9]", "", nxt_raw)) >= 9 and RAW_NUMERIC_RE.fullmatch(nxt_raw):
                    # e.g., "... năm 0987654321" where 'năm' ended the previous phrase
                    excluded.add(i)

        # 4. Negation/question particle "không" immediately before a multi-digit token
        # already beginning with '0' or '+84' (e.g., "được không 0987 654 321").
        if tok == "không" and i + 1 < n and _within_gap(words, i, i + 1, max_gap):
            nxt_raw = clean_numeric_token(words[i + 1].text)
            if RAW_NUMERIC_RE.fullmatch(nxt_raw):
                nxt_digits = re.sub(r"[^0-9]", "", nxt_raw)
                if len(nxt_digits) >= 2 and (nxt_digits.startswith("0") or nxt_raw.startswith("+84")):
                    excluded.add(i)

    return excluded


def _try_parse_atom(
    words: Sequence[Word],
    tokens: Sequence[str],
    raw_tokens: Sequence[str],
    i: int,
    *,
    max_gap: float,
    in_active_run: bool,
    excluded: set[int],
) -> NumericAtom | None:
    """Parse one numeric atom starting at index i, or return None."""
    n = len(words)
    if i >= n or i in excluded:
        return None

    tok = tokens[i]
    raw = raw_tokens[i]

    # 1. Spoken international prefix: "dấu cộng ..." or "cộng ..." or "plus ..."
    plus_end: int | None = None
    if tok == "dấu" and i + 1 < n and tokens[i + 1] == "cộng" and _within_gap(words, i, i + 1, max_gap):
        plus_end = i + 1
    elif tok in ("cộng", "plus"):
        plus_end = i

    if plus_end is not None:
        j = plus_end + 1
        if j < n and _within_gap(words, plus_end, j, max_gap):
            # "cộng 84" or "cộng 84987654321"
            if RAW_NUMERIC_RE.fullmatch(raw_tokens[j]):
                ds = re.sub(r"[^0-9]", "", raw_tokens[j])
                if ds.startswith("84"):
                    return NumericAtom(ds, i, j, "country_plus", had_plus=True)
            # "cộng tám tư" / "cộng tám bốn"
            if tokens[j] == "tám" and j + 1 < n and _within_gap(words, j, j + 1, max_gap):
                if tokens[j + 1] in ("tư", "bốn"):
                    return NumericAtom("84", i, j + 1, "country_plus", had_plus=True)
                if (
                    tokens[j + 1] == "mươi"
                    and j + 2 < n
                    and _within_gap(words, j + 1, j + 2, max_gap)
                    and tokens[j + 2] in ("tư", "bốn")
                ):
                    return NumericAtom("84", i, j + 2, "country_plus", had_plus=True)

    # 2. Spoken "zê rô" -> "0"
    if tok == "zê" and i + 1 < n and tokens[i + 1] == "rô" and _within_gap(words, i, i + 1, max_gap):
        return NumericAtom("0", i, i + 1, "spoken_digit")

    # 3. Repeated-digit shorthands
    # 3a. "tam hoa X", "tứ quý X", "ngũ quý X"
    if i + 2 < n and _within_gap(words, i, i + 1, max_gap) and _within_gap(words, i + 1, i + 2, max_gap):
        pair = (tok, tokens[i + 1])
        repeat_n = {("tam", "hoa"): 3, ("tứ", "quý"): 4, ("ngũ", "quý"): 5}.get(pair)
        if repeat_n is not None and (i + 2) not in excluded:
            d = _single_digit_value(tokens[i + 2], allow_mid_zero=True)
            if d is not None:
                return NumericAtom(d * repeat_n, i, i + 2, "repeat_shorthand")

    # 3b. "đôi X", "đúp X", "kép X", "double X", "triple X"
    if i + 1 < n and _within_gap(words, i, i + 1, max_gap) and (i + 1) not in excluded:
        if tok in PAIR_REPEAT_WORDS:
            d = _single_digit_value(tokens[i + 1], allow_mid_zero=True)
            if d is not None:
                return NumericAtom(d * 2, i, i + 1, "repeat_shorthand")
        if tok in TRIPLE_REPEAT_WORDS:
            d = _single_digit_value(tokens[i + 1], allow_mid_zero=True)
            if d is not None:
                return NumericAtom(d * 3, i, i + 1, "repeat_shorthand")

    # 3c. "hai/ba/bốn/năm/sáu" + "số|con" + <digit>
    if (
        tok in REPEAT_COUNT_WORDS
        and i + 2 < n
        and tokens[i + 1] in ("số", "con")
        and _within_gap(words, i, i + 1, max_gap)
        and _within_gap(words, i + 1, i + 2, max_gap)
        and (i + 2) not in excluded
    ):
        d = _single_digit_value(tokens[i + 2], allow_mid_zero=True)
        if d is not None:
            return NumericAtom(d * REPEAT_COUNT_WORDS[tok], i, i + 2, "repeat_shorthand")

    # 4. Compound hundreds: "<1..9> trăm ..."
    if (
        tok in UNIT_NONZERO_DIGITS
        and i + 1 < n
        and tokens[i + 1] == "trăm"
        and _within_gap(words, i, i + 1, max_gap)
    ):
        h = UNIT_NONZERO_DIGITS[tok]
        j = i + 2
        if j < n and _within_gap(words, i + 1, j, max_gap) and j not in excluded:
            tj = tokens[j]
            # "<h> trăm rưỡi" -> "<h>50"
            if tj == "rưỡi":
                return NumericAtom(f"{h}50", i, j, "compound")
            # "<h> trăm linh/lẻ/không <1..9>" -> "<h>0<u>"
            if tj in ("linh", "lẻ", "không"):
                if (
                    j + 1 < n
                    and _within_gap(words, j, j + 1, max_gap)
                    and (j + 1) not in excluded
                    and tokens[j + 1] in UNIT_NONZERO_DIGITS
                ):
                    return NumericAtom(f"{h}0{UNIT_NONZERO_DIGITS[tokens[j + 1]]}", i, j + 1, "compound")
            # "<h> trăm mười [<1..9>]" -> "<h>1<u>" or "<h>10"
            if tj == "mười":
                if (
                    j + 1 < n
                    and _within_gap(words, j, j + 1, max_gap)
                    and (j + 1) not in excluded
                    and tokens[j + 1] in UNIT_NONZERO_DIGITS
                    and (j + 2 >= n or tokens[j + 2] not in NEXT_COMPOUND_HEADS)
                ):
                    return NumericAtom(f"{h}1{UNIT_NONZERO_DIGITS[tokens[j + 1]]}", i, j + 1, "compound")
                return NumericAtom(f"{h}10", i, j, "compound")
            # "<h> trăm <2..9> mươi [<1..9>]" -> "<h><t><u>" or "<h><t>0"
            if (
                tj in TENS_DIGIT_WORDS
                and j + 1 < n
                and tokens[j + 1] == "mươi"
                and _within_gap(words, j, j + 1, max_gap)
            ):
                t_dig = TENS_DIGIT_WORDS[tj]
                if (
                    j + 2 < n
                    and _within_gap(words, j + 1, j + 2, max_gap)
                    and (j + 2) not in excluded
                    and tokens[j + 2] in UNIT_NONZERO_DIGITS
                    and (j + 3 >= n or tokens[j + 3] not in NEXT_COMPOUND_HEADS)
                ):
                    return NumericAtom(
                        f"{h}{t_dig}{UNIT_NONZERO_DIGITS[tokens[j + 2]]}",
                        i,
                        j + 2,
                        "compound",
                    )
                return NumericAtom(f"{h}{t_dig}0", i, j + 1, "compound")
            # Colloquial "<h> trăm <1..9> <1..9>" (e.g., "ba trăm bốn lăm" -> 345)
            if (
                tj in UNIT_NONZERO_DIGITS
                and j + 1 < n
                and _within_gap(words, j, j + 1, max_gap)
                and (j + 1) not in excluded
                and tokens[j + 1] in UNIT_NONZERO_DIGITS
            ):
                # Make sure tokens[j+1] isn't starting a NEW hundred/ten block like "sáu trăm"
                after_next = tokens[j + 2] if j + 2 < n else ""
                if after_next not in ("trăm", "mươi", "chục"):
                    return NumericAtom(
                        f"{h}{UNIT_NONZERO_DIGITS[tj]}{UNIT_NONZERO_DIGITS[tokens[j + 1]]}",
                        i,
                        j + 1,
                        "compound",
                    )
            # Shortened "<h> trăm <1..9>" (e.g., "ba trăm mốt" -> 310, "ba trăm tư" -> 340)
            if tj in UNIT_NONZERO_DIGITS:
                after_j = tokens[j + 1] if j + 1 < n else ""
                if after_j not in ("trăm", "mươi", "chục", "số", "con"):
                    return NumericAtom(
                        f"{h}{UNIT_NONZERO_DIGITS[tj]}0",
                        i,
                        j,
                        "compound",
                        ambiguous=True,
                    )
        return NumericAtom(f"{h}00", i, i + 1, "compound")

    # 5. Compound tens: "mười [<1..9>]", "<2..9> mươi [<1..9>]", "<1..9> chục"
    if tok == "mười":
        if (
            i + 1 < n
            and _within_gap(words, i, i + 1, max_gap)
            and (i + 1) not in excluded
            and tokens[i + 1] in UNIT_NONZERO_DIGITS
            and (i + 2 >= n or tokens[i + 2] not in NEXT_COMPOUND_HEADS)
        ):
            return NumericAtom(f"1{UNIT_NONZERO_DIGITS[tokens[i + 1]]}", i, i + 1, "compound")
        return NumericAtom("10", i, i, "compound")

    if (
        tok in TENS_DIGIT_WORDS
        and i + 1 < n
        and tokens[i + 1] == "mươi"
        and _within_gap(words, i, i + 1, max_gap)
    ):
        t_dig = TENS_DIGIT_WORDS[tok]
        if (
            i + 2 < n
            and _within_gap(words, i + 1, i + 2, max_gap)
            and (i + 2) not in excluded
            and tokens[i + 2] in UNIT_NONZERO_DIGITS
            and (i + 3 >= n or tokens[i + 3] not in NEXT_COMPOUND_HEADS)
        ):
            return NumericAtom(
                f"{t_dig}{UNIT_NONZERO_DIGITS[tokens[i + 2]]}", i, i + 2, "compound"
            )
        return NumericAtom(f"{t_dig}0", i, i + 1, "compound")

    if (
        in_active_run
        and tok in UNIT_NONZERO_DIGITS
        and i + 1 < n
        and tokens[i + 1] == "chục"
        and _within_gap(words, i, i + 1, max_gap)
    ):
        return NumericAtom(f"{UNIT_NONZERO_DIGITS[tok]}0", i, i + 1, "compound")

    # 6. Raw numeric token ("0987", "+84", "(098)", "0987.654.321", "+84(0)987654321")
    if RAW_NUMERIC_RE.fullmatch(raw):
        cleaned_digits = re.sub(r"[^0-9]", "", raw)
        if cleaned_digits:
            return NumericAtom(
                cleaned_digits,
                i,
                i,
                "raw_digits",
                had_plus="+" in raw,
            )

    # 7. Single spoken digit
    if tok in STANDALONE_VARIANT_DIGITS:
        return NumericAtom(STANDALONE_VARIANT_DIGITS[tok], i, i, "spoken_digit")

    if in_active_run and tok in MID_RUN_ZERO_WORDS:
        return NumericAtom("0", i, i, "spoken_digit")

    return None


def _try_parse_bridge(
    words: Sequence[Word],
    tokens: Sequence[str],
    raw_tokens: Sequence[str],
    i: int,
    *,
    max_gap: float,
    allow_hesitation_bridge: bool,
    excluded: set[int],
) -> NumericAtom | None:
    """Parse an in-run separator or hesitation filler ONLY if followed by a valid atom."""
    n = len(words)
    if i >= n:
        return None
    tok = tokens[i]

    # Two-word separators: "gạch ngang", "khoảng trắng"
    bridge_end: int | None = None
    bridge_kind: str | None = None
    if (
        i + 1 < n
        and ((tok == "gạch" and tokens[i + 1] == "ngang") or (tok == "khoảng" and tokens[i + 1] == "trắng"))
        and _within_gap(words, i, i + 1, max_gap)
    ):
        bridge_end = i + 1
        bridge_kind = "separator"
    elif tok in SINGLE_SEPARATORS:
        bridge_end = i
        bridge_kind = "separator"
    elif allow_hesitation_bridge and tok in HESITATION_FILLERS:
        bridge_end = i
        bridge_kind = "hesitation"

    if bridge_end is None or bridge_kind is None:
        return None

    nxt = bridge_end + 1
    if nxt >= n or not _within_gap(words, bridge_end, nxt, max_gap):
        return None

    # Only bridge if the very next token actually parses as a digit-bearing atom.
    peek = _try_parse_atom(
        words,
        tokens,
        raw_tokens,
        nxt,
        max_gap=max_gap,
        in_active_run=True,
        excluded=excluded,
    )
    if peek is None:
        return None
    return NumericAtom(
        digits="",
        start_idx=i,
        end_idx=bridge_end,
        kind=bridge_kind,
        ambiguous=(bridge_kind == "hesitation"),
    )


def _finalize_run(words: Sequence[Word], atoms: list[NumericAtom]) -> NumericRun:
    start_idx = atoms[0].start_idx
    end_idx = atoms[-1].end_idx
    confidences = [words[k].confidence for k in range(start_idx, end_idx + 1)]
    min_conf: float | None = None if any(c is None for c in confidences) else min(
        c for c in confidences if c is not None
    )
    return NumericRun(
        atoms=tuple(atoms),
        digits="".join(a.digits for a in atoms),
        start_idx=start_idx,
        end_idx=end_idx,
        start=words[start_idx].start,
        end=words[end_idx].end,
        had_plus=any(a.had_plus for a in atoms),
        has_spoken_words=any(
            a.kind in ("spoken_digit", "compound", "repeat_shorthand", "country_plus")
            for a in atoms
        ),
        has_compound=any(a.kind == "compound" for a in atoms),
        has_repeat_shorthand=any(a.kind == "repeat_shorthand" for a in atoms),
        has_hesitation_bridge=any(a.kind == "hesitation" for a in atoms),
        has_ambiguous_compound=any(a.ambiguous for a in atoms),
        min_confidence=min_conf,
    )


def extract_numeric_runs(
    words: Sequence[Word],
    *,
    max_gap: float = 0.50,
    allow_hesitation_bridge: bool = True,
) -> list[NumericRun]:
    """Extract contiguous normalized Vietnamese numeric runs from timestamped words."""
    if not words:
        return []

    tokens = [clean_token(w.text) for w in words]
    raw_tokens = [clean_numeric_token(w.text) for w in words]
    excluded = _build_excluded_indices(words, tokens, max_gap)

    runs: list[NumericRun] = []
    active: list[NumericAtom] = []

    def flush() -> None:
        # Drop any trailing bridge atoms (defensive)
        while active and not active[-1].digits:
            active.pop()
        if active:
            runs.append(_finalize_run(words, active))
            active.clear()

    i = 0
    n = len(words)
    while i < n:
        if active and not _within_gap(words, active[-1].end_idx, i, max_gap):
            flush()

        atom = _try_parse_atom(
            words,
            tokens,
            raw_tokens,
            i,
            max_gap=max_gap,
            in_active_run=bool(active),
            excluded=excluded,
        )
        if atom is not None:
            active.append(atom)
            i = atom.end_idx + 1
            continue

        if active:
            bridge = _try_parse_bridge(
                words,
                tokens,
                raw_tokens,
                i,
                max_gap=max_gap,
                allow_hesitation_bridge=allow_hesitation_bridge,
                excluded=excluded,
            )
            if bridge is not None:
                active.append(bridge)
                i = bridge.end_idx + 1
                continue
            flush()

        i += 1

    flush()
    return runs
