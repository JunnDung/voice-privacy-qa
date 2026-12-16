"""Validate local evaluation manifests without opening referenced recordings."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any

from voice_privacy_qa.models import ALL_INCLUDING_EXTENDED_ENTITIES

CORPUS_SCHEMA = "vpqa.corpus.1"
ROLES = ("synthetic", "public_speech_control", "consented_targeted")
SPLITS = ("train", "dev", "test")
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_SPAN_KINDS = (*ALL_INCLUDING_EXTENDED_ENTITIES, "phone_landline")
_PSEUDONYM = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}", re.ASCII)
_SHA256 = re.compile(r"[a-fA-F0-9]{64}", re.ASCII)
_FIELDS = {"case_id", "speaker_id", "split", "role", "duration", "words", "ground_truth"}
_ROLE_FIELDS = {
    "synthetic": set(),
    "public_speech_control": {"rights_reviewed", "negative_screened"},
    "consented_targeted": {"rights_reviewed", "fictitious_identifiers_only"},
}


class CorpusInputError(ValueError):
    """Safe input diagnostic without filenames, private IDs or utterances."""

    def __init__(self, code: str, row: int | None = None, hint: str = "") -> None:
        where = f" (manifest row {row})" if row is not None else ""
        super().__init__(f"{code}{where}" + (f": {hint}" if hint else ""))


@dataclass(frozen=True)
class EvaluatedManifest:
    rows: list[dict[str, Any]]
    summary: dict[str, Any]

    def select(self, role: str | None, split: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        present_roles = {r["role"] for r in self.rows}
        if role is None:
            if len(present_roles) != 1:
                raise CorpusInputError("select_role", hint="Use --role so evidence cohorts are never pooled.")
            role = next(iter(present_roles))
        split = split or "test"
        selected = [r for r in self.rows if r["role"] == role and r["split"] == split]
        if not selected:
            raise CorpusInputError("empty_selection", hint="Choose an existing --role and --split.")
        return selected, {
            "preflight": "validated_metadata", "role": role, "split": split,
            "audio_read": False, "rights_or_identity_verified": False,
            "selected_cases": len(selected), "manifest_case_count": len(self.rows),
        }


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CorpusInputError("duplicate_json_field")
        result[key] = value
    return result


def _reject_nonfinite_json(_constant: str) -> None:
    raise CorpusInputError("nonfinite_json_number")


def load_local_json(path: Path) -> Any:
    if path.suffix.lower() != ".json":
        raise CorpusInputError("expected_json_file")
    try:
        with path.open("rb") as inp:
            raw = inp.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise CorpusInputError("manifest_too_large")
        return json.loads(
            raw.decode("utf-8-sig"), object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CorpusInputError("unreadable_manifest", hint="Use a valid, local UTF-8 JSON manifest.") from exc


def _normalized_pseudonym(value: Any, code: str, row: int) -> str:
    if not isinstance(value, str):
        raise CorpusInputError(code, row)
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    if not _PSEUDONYM.fullmatch(normalized):
        raise CorpusInputError(code, row)
    return normalized


def _seconds(value: Any, code: str, row: int) -> float:
    try:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise CorpusInputError(code, row)
        return float(value) or 0.0
    except OverflowError as exc:
        raise CorpusInputError(code, row) from exc


def _intervals(row: dict[str, Any], idx: int) -> tuple[float, list[tuple[str, float, float]]]:
    duration = _seconds(row["duration"], "invalid_duration", idx)
    if not 0 < duration <= 24 * 60 * 60:
        raise CorpusInputError("invalid_duration", idx)
    words = row["words"]
    if not isinstance(words, list):
        raise CorpusInputError("invalid_words", idx)
    timed: list[tuple[str, float, float]] = []
    previous = 0.0
    for word in words:
        if (
            not isinstance(word, dict)
            or not {"text", "start", "end"} <= word.keys()
            or word.keys() - {"text", "start", "end", "confidence"}
            or not isinstance(word["text"], str)
            or not 0 < len(word["text"].strip()) <= 512
        ):
            raise CorpusInputError("invalid_word_schema", idx)
        lo = _seconds(word["start"], "invalid_word_interval", idx)
        hi = _seconds(word["end"], "invalid_word_interval", idx)
        if not previous <= lo <= hi <= duration:
            raise CorpusInputError("invalid_word_interval", idx)
        conf = word.get("confidence")
        if conf is not None and _seconds(conf, "invalid_word_confidence", idx) > 1:
            raise CorpusInputError("invalid_word_confidence", idx)
        folded = " ".join(unicodedata.normalize("NFKC", word["text"]).casefold().split())
        timed.append((folded, lo, hi))
        previous = lo
    spans = row["ground_truth"]
    if not isinstance(spans, list):
        raise CorpusInputError("invalid_ground_truth", idx)
    intervals = []
    for span in spans:
        if not isinstance(span, dict) or set(span) != {"start", "end", "kind"} or span["kind"] not in _SPAN_KINDS:
            raise CorpusInputError("invalid_span_schema", idx)
        lo = _seconds(span["start"], "invalid_span_interval", idx)
        hi = _seconds(span["end"], "invalid_span_interval", idx)
        if not lo < hi <= duration:
            raise CorpusInputError("invalid_span_interval", idx)
        intervals.append((lo, hi))
    intervals.sort()
    if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
        raise CorpusInputError("overlapping_ground_truth", idx, "Merge duplicated annotation coverage first.")
    return duration, timed


def validate_manifest(data: Any) -> EvaluatedManifest:
    if not isinstance(data, dict) or set(data) != {"schema_version", "cases"} or data["schema_version"] != CORPUS_SCHEMA:
        raise CorpusInputError("expected_versioned_manifest", hint=f"Use schema_version {CORPUS_SCHEMA}.")
    if not isinstance(data["cases"], list) or not data["cases"]:
        raise CorpusInputError("empty_manifest", hint="Provide at least one case.")
    case_ids: set[str] = set()
    speaker_split: dict[str, str] = {}
    source_hashes: set[str] = set()
    replays: set[str] = set()
    buckets: dict[str, dict[str, dict[str, Any]]] = {}
    speakers: dict[tuple[str, str], set[str]] = {}
    checked: list[dict[str, Any]] = []
    total_seconds = 0.0

    for idx, row in enumerate(data["cases"], start=1):
        if not isinstance(row, dict) or not _FIELDS <= row.keys():
            raise CorpusInputError("missing_case_fields", idx)
        role, split = row["role"], row["split"]
        if role not in ROLES or split not in SPLITS:
            raise CorpusInputError("invalid_role_or_split", idx)
        if row.keys() - (_FIELDS | _ROLE_FIELDS[role] | {"source_pcm_sha256"}):
            raise CorpusInputError("unexpected_case_field", idx)
        case_id = _normalized_pseudonym(row["case_id"], "invalid_case_id", idx)
        speaker = _normalized_pseudonym(row["speaker_id"], "invalid_speaker_slot", idx)
        if case_id in case_ids:
            raise CorpusInputError("duplicate_case_id", idx)
        case_ids.add(case_id)
        if speaker_split.setdefault(speaker, split) != split:
            raise CorpusInputError("speaker_across_splits", idx)

        if role != "synthetic" and row.get("rights_reviewed") is not True:
            raise CorpusInputError("rights_not_attested", idx, "Record a local rights or consent review.")
        if role != "synthetic" or "source_pcm_sha256" in row:
            source_digest = row.get("source_pcm_sha256")
            if not isinstance(source_digest, str) or not _SHA256.fullmatch(source_digest):
                raise CorpusInputError("missing_pcm_digest", idx, "Provide a 64-character local PCM SHA-256.")
            source_digest = source_digest.lower()
            if source_digest in source_hashes:
                raise CorpusInputError("duplicate_pcm_digest", idx)
            source_hashes.add(source_digest)

        duration, timed = _intervals(row, idx)
        if role == "public_speech_control":
            if row.get("negative_screened") is not True:
                raise CorpusInputError("public_control_not_screened", idx)
            if row["ground_truth"]:
                raise CorpusInputError("public_control_positive", idx)
        if role == "consented_targeted" and row.get("fictitious_identifiers_only") is not True:
            raise CorpusInputError("targeted_not_fictitious", idx)
        if timed:
            content = json.dumps(timed, ensure_ascii=True, separators=(",", ":")).encode("ascii")
            fingerprint = hashlib.sha256(content).hexdigest()
            if fingerprint in replays:
                raise CorpusInputError("duplicate_timed_replay", idx)
            replays.add(fingerprint)

        checked.append({**row, "case_id": case_id, "speaker_id": speaker, "duration": duration})
        bucket = buckets.setdefault(role, {}).setdefault(split, {
            "cases": 0, "seconds": 0.0, "positive_cases": 0, "negative_cases": 0, "annotated_spans": 0,
        })
        bucket["cases"] += 1
        bucket["seconds"] += duration
        n_spans = len(row["ground_truth"])
        bucket["positive_cases" if n_spans else "negative_cases"] += 1
        bucket["annotated_spans"] += n_spans
        speakers.setdefault((role, split), set()).add(speaker)
        total_seconds += duration

    for (role, split), speaker_slots in speakers.items():
        buckets[role][split]["speaker_slots"] = len(speaker_slots)
        buckets[role][split]["seconds"] = round(buckets[role][split]["seconds"], 3)
    return EvaluatedManifest(checked, {
        "schema_version": "vpqa.corpus-check.1",
        "preflight": "validated_metadata",
        "audio_read": False,
        "real_speech_measured": False,
        "rights_or_identity_verified": False,
        "case_count": len(checked),
        "speaker_slots": len(speaker_split),
        "seconds": round(total_seconds, 3),
        "by_role": buckets,
    })
