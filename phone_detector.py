"""Paired phone-candidate detectors over the same validated ASR words.

Both variants share timing, phone shape and review policy. Only vi_normalized
interprets Vietnamese number words. Recognized values stay inside this module.
"""
import math
import re
import unicodedata

VARIANTS = ("digits_only", "vi_normalized")
_DIGITS = dict(zip("không một hai ba bốn năm sáu bảy tám chín".split(), "0123456789"))
_DIGITS.update({"mốt": "1", "tư": "4", "lăm": "5", "bẩy": "7"})
_GRAMMAR = {"mười", "mươi", "trăm", "linh", "lẻ"}
_PHONE = re.compile(r"(?:0|84)[35789][0-9]{8}")
# Keep alphanumeric IDs intact. Slashes and colons separate dates and times.
_LEXEME = re.compile(r"\w+|[^\w\s.,()‐‑–—-]")
_NON_PHONE = re.compile(
    r"(?:^| )(?:mã(?: số)?(?: đơn hàng| đơn| hóa đơn| giao dịch| vận đơn| xác nhận| otp)?"
    r"|số (?:đơn hàng|hóa đơn|tài khoản|căn cước)|giá(?: tiền)?|tổng tiền)"
    r"(?: của (?:tôi|bạn|anh|chị))?(?: là)?(?: :)?$"
)
_MONEY = {"đ", "₫", "đồng", "vnđ", "vnd", "nghìn", "ngàn", "triệu", "tỷ"}


def _single(piece):
    return len(piece) == 1 and piece.isascii() and piece.isdigit()


def _grouped(pieces):
    """Read individual digits, explicit tens and hundreds; never guess a missing digit."""
    def get(i):
        return pieces[i] if i < len(pieces) else ""

    out = []
    i = 0
    while i < len(pieces):
        unit = pieces[i]
        if _single(unit) and get(i + 1) == "trăm":
            out.append(unit)
            i += 2
            if get(i) in ("linh", "lẻ"):
                if not _single(get(i + 1)):
                    return None
                out.append("0" + get(i + 1))
                i += 2
                continue
            if get(i) != "mười" and get(i + 1) != "mươi":
                out.append("00")
                continue
            unit = get(i)
        if unit == "mười":
            out.append("1")
            i += 1
        elif _single(unit) and get(i + 1) == "mươi":
            out.append(unit)
            i += 2
        elif unit.isascii() and unit.isdigit():
            out.append(unit)
            i += 1
            continue
        else:
            return None  # An isolated multiplier is not a digit.
        # "chín mươi tám mươi" is two tens groups, not 98 followed by a stray suffix.
        if _single(get(i)) and get(i + 1) not in ("mươi", "trăm"):
            out.append(get(i))
            i += 1
        else:
            out.append("0")
    return "".join(out)


def _candidate(run, before, after):
    plus = run[0][0] == "+"
    number = _grouped([piece for piece, _ in run[int(plus):]])
    if not number or not 9 <= len(number) <= 12 or not number.startswith(("0", "84")):
        return None

    # Ambiguous or explicitly non-phone contexts require listening, not silence.
    # A match never implies that the rest of the clip is safe.
    phone = (_PHONE.fullmatch(number) and (not plus or number.startswith("84"))
             and not _NON_PHONE.search(" ".join(before)) and after not in _MONEY)
    action = "review"
    if phone:
        unsure = any(w.confidence is None or w.confidence < .70 for _, w in run)
        action = "mask_and_review" if unsure else "mask"
    return {"start": run[0][1].start, "end": max(w.end for _, w in run),
            "kind": "phone" if phone else "ambiguous_numeric_span", "action": action}


def detect_variant(words, *, variant, max_gap=.50):
    """Return time-only findings for digits_only or vi_normalized, in input order.

    A timed chunk may contain multiple syllables. Use actual word boundaries,
    not guessed subword times. A gap over max_gap always ends the active run.
    """
    if variant not in VARIANTS:
        raise ValueError("Unknown phone detector variant.")
    if not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError("Expected a nonnegative finite time gap.")

    vi = variant == "vi_normalized"
    results, run, before = [], [], []

    def flush(after=""):
        if run:
            finding = _candidate(run, before, after)
            if finding:
                results.append(finding)
            run.clear()
            before.clear()

    last = None
    for word in words:
        if last is not None and word.start - last.end > max_gap + 1e-9:
            flush()
            before.clear()
        text = unicodedata.normalize("NFC", word.text.casefold())
        for token in _LEXEME.findall(text):
            piece = _DIGITS.get(token, token) if vi else token
            if piece == "+" or (vi and piece == "cộng"):
                flush()
                run.append(("+", word))
            elif (piece.isascii() and piece.isdigit()) or (vi and piece in _GRAMMAR):
                run.append((piece, word))
            else:
                flush(piece)
                before.append(piece)
                before = before[-8:]
            last = word
    flush()
    return results
