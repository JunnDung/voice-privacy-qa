"""Defense-in-depth anti-leakage guard and atomic file I/O.

Voice Privacy QA treats 'never export raw transcripts or PII values in reports,
logs, labels, or UI exports' as an enforced runtime invariant, not a convention.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

SAFE_NOTE_CODE_RE = re.compile(r"^[a-z0-9_.-]{1,64}$")
LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{7,}(?!\d)")
EMAIL_LIKE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Keys that must never appear in exported reports, decisions, or audit files.
FORBIDDEN_KEYS = frozenset(
    {
        "text",
        "transcript",
        "raw_text",
        "value",
        "matched_text",
        "matched_value",
        "number",
        "phone_number",
        "email_address",
        "words",
        "tokens",
        "snippet",
        "context_text",
        "utterance",
    }
)

# Keys allowed to hold hex digests / structured timestamps / synthetic corpus IDs.
ALLOWLISTED_HASH_KEYS = frozenset(
    {
        "input_sha256",
        "output_sha256",
        "audio_sha256",
        "decisions_sha256",
        "report_sha256",
        "review_plan_sha256",
        "preview_sha256",
        "approval_sha256",
        "sha256",
        "generated_at_utc",
        "created_at_utc",
        "case_id",
        "speaker_id",
    }
)


class PrivacyLeakError(RuntimeError):
    """Raised when an export payload violates anti-PII serialization invariants."""


def validate_note_code(code: str | None) -> str | None:
    """Validate that reviewer note codes are controlled enum-like tags, not free text."""
    if code is None:
        return None
    if not SAFE_NOTE_CODE_RE.fullmatch(code):
        raise PrivacyLeakError(
            "Reviewer note_code must match ^[a-z0-9_.-]{1,64}$ "
            "(free-text notes are disabled to prevent accidental PII entry)."
        )
    return code


def _assert_text_safe(
    text: str,
    *,
    path: str,
    parent_key: str,
    forbidden: Sequence[str],
) -> None:
    """Reject emails, long digit runs and matched secrets in one exported string."""
    if parent_key in ALLOWLISTED_HASH_KEYS:
        return
    if EMAIL_LIKE_RE.search(text):
        raise PrivacyLeakError(f"Email-like value detected in export payload at {path}.")
    if LONG_DIGITS_RE.search(text):
        raise PrivacyLeakError(
            f"Long numeric sequence (>=7 digits) detected in export payload at {path}."
        )
    lowered = text.lower()
    for secret in forbidden:
        if secret in lowered:
            raise PrivacyLeakError(
                f"Detected sensitive value leaked into export payload at {path}."
            )


def assert_privacy_safe_payload(
    payload: Any,
    *,
    forbidden_values: Sequence[str] = (),
    _path: str = "$",
    _parent_key: str = "",
) -> None:
    """Recursively verify that an export payload contains no transcript or PII leaks.

    Both dictionary keys and string values are scanned; keys are never allowed
    to carry emails, long digit runs or matched secrets either.
    """
    normalized_forbidden = [v.lower() for v in forbidden_values if v and len(v) >= 4]

    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if key_lower in FORBIDDEN_KEYS:
                raise PrivacyLeakError(
                    f"Forbidden PII-bearing key {key_str!r} found at {_path}."
                )
            _assert_text_safe(
                key_str,
                path=f"{_path}.<key>",
                parent_key=key_lower,
                forbidden=normalized_forbidden,
            )
            assert_privacy_safe_payload(
                value,
                forbidden_values=normalized_forbidden,
                _path=f"{_path}.{key_str}",
                _parent_key=key_lower,
            )
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            assert_privacy_safe_payload(
                item,
                forbidden_values=normalized_forbidden,
                _path=f"{_path}[{idx}]",
                _parent_key=_parent_key,
            )
    elif isinstance(payload, (str, bytes)):
        if isinstance(payload, bytes):
            try:
                payload = payload.decode("utf-8")
            except UnicodeDecodeError:
                # Opaque binary carries no JSON-serializable PII string, but never
                # let it bypass the guard silently.
                raise PrivacyLeakError(f"Binary value in export payload at {_path}.") from None
        _assert_text_safe(
            payload,
            path=_path,
            parent_key=_parent_key,
            forbidden=normalized_forbidden,
        )


def assert_distinct_paths(paths: Sequence[Path]) -> None:
    """Ensure all input/output paths resolve to distinct locations."""
    resolved = [p.resolve() for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            "Input, word data, audio output, labels, UI, and report must use separate paths."
        )


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to disk without leaving partial files on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text to disk."""
    atomic_write_bytes(path, content.encode(encoding))
