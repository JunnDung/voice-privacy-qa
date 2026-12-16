"""Blind QA from two timestamp-only forms and a private coordinator key.

The CLI reads JSON only, and cannot verify playback, consent or independence.
The speaker, audio, target annotations and condition must not enter answer forms.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import random
import re
import secrets
import unicodedata
from typing import Any

KEY_SCHEMA = "vpqa.blind-key.1"
ANSWER_SCHEMA = "vpqa.blind-answers.1"
_CODE = re.compile(r"[a-z]{12}", re.ASCII)
_STATES = ("digit", "uncertain", "ordinary_loss")
_CLUSTER = re.compile(r"[a-z][a-z0-9_-]{1,31}", re.ASCII)
_BOOTSTRAP_DRAWS = 4_000
_BOOTSTRAP_SEED = 20261216
_MIN_CLUSTERS = 20  # Project safeguard, not a guarantee of nominal coverage.


class BlindAuditError(ValueError):
    """Controlled diagnostic only; never print submitted values."""


@dataclass(frozen=True)
class Clip:
    rate: int
    frames: int
    digits: tuple[tuple[int, int], ...]
    ordinary: tuple[tuple[int, int], ...]
    speaker_cluster: str | None = None


@dataclass(frozen=True)
class BlindKey:
    evidence: str
    clips: tuple[Clip, ...]
    a: dict[str, int]
    b: dict[str, int]


def _ranges(raw: Any, total: int) -> tuple[tuple[int, int], ...]:
    if not isinstance(raw, list):
        raise BlindAuditError("invalid_truth")
    ranges: list[tuple[int, int]] = []
    for pair in raw:
        if (
            not isinstance(pair, list) or len(pair) != 2
            or not all(type(n) is int for n in pair)
            or not 0 <= pair[0] < pair[1] <= total
        ):
            raise BlindAuditError("invalid_truth: use integer [start, exclusive_end] frames")
        ranges.append((pair[0], pair[1]))
    return tuple(sorted(ranges))


def read_key(payload: Any) -> BlindKey:
    if not isinstance(payload, dict) or payload.get("schema") != KEY_SCHEMA:
        raise BlindAuditError("invalid_blind_key_schema")
    mode = payload.get("evidence")
    fields = {"schema", "evidence", "clips"}
    if mode == "consented_targeted":
        if payload.get("consent_for_blind_listening") is not True:
            raise BlindAuditError("consent_required: coordinator must confirm permission for the blind listeners")
        fields.add("consent_for_blind_listening")
    elif mode != "synthetic_practice":
        raise BlindAuditError("invalid_evidence_mode")
    if set(payload) != fields or not isinstance(payload["clips"], list) or not payload["clips"]:
        raise BlindAuditError("invalid_blind_key_schema")

    a, b, seen = {}, {}, set()
    clips: list[Clip] = []
    fields = {"a_code", "b_code", "rate", "frames", "digit_spans", "ordinary_spans"}
    for row in payload["clips"]:
        if not isinstance(row, dict) or not fields <= row.keys() or row.keys() - (fields | {"speaker_cluster"}):
            raise BlindAuditError("invalid_clip_schema")
        cluster = row.get("speaker_cluster")
        if cluster is not None:
            if not isinstance(cluster, str):
                raise BlindAuditError("invalid_speaker_cluster")
            cluster = unicodedata.normalize("NFKC", cluster).strip().casefold()
            if not _CLUSTER.fullmatch(cluster):
                raise BlindAuditError("invalid_speaker_cluster: use a short, private pseudonym")
        rate, total = row["rate"], row["frames"]
        if type(rate) is not int or not 0 < rate <= 768000 or type(total) is not int or not 0 < total <= rate * 86400:
            raise BlindAuditError("invalid_clip_layout")
        for field, assignment in (("a_code", a), ("b_code", b)):
            code = row[field]
            if not isinstance(code, str) or not _CODE.fullmatch(code):
                raise BlindAuditError("invalid_blind_code: use 12 lowercase letters")
            if code in seen:
                raise BlindAuditError("duplicate_blind_code")
            seen.add(code)
            assignment[code] = len(clips)

        digits = _ranges(row["digit_spans"], total)
        ordinary = _ranges(row["ordinary_spans"], total)
        together = sorted((*digits, *ordinary))
        if any(right[0] < left[1] for left, right in zip(together, together[1:])):
            raise BlindAuditError("overlapping_truth")
        clips.append(Clip(rate, total, digits, ordinary, cluster))
    return BlindKey(mode, tuple(clips), a, b)


def answer_template(key: BlindKey, listener: str) -> dict[str, Any]:
    if listener not in ("A", "B"):
        raise BlindAuditError("unknown_listener_slot")
    ids = list(key.a if listener == "A" else key.b)
    secrets.SystemRandom().shuffle(ids)
    return {"schema": ANSWER_SCHEMA, "answers": [
        {"clip": code, "complete": False, "events": []} for code in ids
    ]}


@dataclass
class Observations:
    digit: set[tuple[int, int]]
    uncertain: set[tuple[int, int]]
    ordinary: set[tuple[int, int]]
    negative: set[int]
    outside: set[int]


def _read_answers(key: BlindKey, payload: Any, assigned: dict[str, int]) -> Observations:
    if (
        not isinstance(payload, dict) or set(payload) != {"schema", "answers"}
        or payload["schema"] != ANSWER_SCHEMA or not isinstance(payload["answers"], list)
    ):
        raise BlindAuditError("invalid_answer_schema")
    seen: set[str] = set()
    obs = Observations(set(), set(), set(), set(), set())
    for row in payload["answers"]:
        if not isinstance(row, dict) or set(row) != {"clip", "complete", "events"}:
            raise BlindAuditError("invalid_answer_row")
        code = row["clip"]
        if not isinstance(code, str) or code not in assigned or code in seen:
            raise BlindAuditError("unknown_or_duplicate_clip")
        if row["complete"] is not True or not isinstance(row["events"], list):
            raise BlindAuditError("incomplete_clip")
        seen.add(code)
        case = assigned[code]
        clip = key.clips[case]
        for event in row["events"]:
            if not isinstance(event, dict) or set(event) != {"time", "kind"} or event["kind"] not in _STATES:
                raise BlindAuditError("invalid_event: use only time and one permitted marker type")
            time = event["time"]
            if type(time) not in (int, float):
                raise BlindAuditError("event_outside_audio: use a numeric timestamp within the clip")
            frame = Decimal(str(time)) * clip.rate
            if not frame.is_finite() or not 0 <= frame < clip.frames:
                raise BlindAuditError("event_outside_audio")
            frame_index = int(frame)
            kind = event["kind"]
            ranges = clip.ordinary if kind == "ordinary_loss" else clip.digits
            marked = next((i for i, (lo, hi) in enumerate(ranges) if lo <= frame_index < hi), None)
            if marked is not None:
                hits = obs.ordinary if kind == "ordinary_loss" else obs.uncertain if kind == "uncertain" else obs.digit
                hits.add((case, marked))
            elif kind == "digit":
                (obs.outside if clip.digits else obs.negative).add(case)
    if seen != assigned.keys():
        raise BlindAuditError("missing_clip_answers")
    obs.uncertain -= obs.digit
    return obs


def _pair(a: set, b: set, count: int) -> dict[str, int]:
    return {
        "denominator": count,
        "listener_a_reported": len(a),
        "listener_b_reported": len(b),
        "either_reported": len(a | b),
        "both_reported": len(a & b),
    }


def _digit_span_uncertainty(
    clips: tuple[Clip, ...], reported_by_either: set[tuple[int, int]],
) -> dict[str, Any]:
    """Conditional, exploratory percentile interval with one draw per speaker cluster.

    The estimand is a span-weighted ratio of totals for this fixed listener pair.
    Resampling the group totals retains within-speaker and within-clip dependence.
    A declared cluster is not evidence that speaker membership or independence was verified.
    """
    hit_counts = Counter(case for case, _ in reported_by_either)
    groups: dict[str, tuple[int, int]] = {}
    denominator = missing = included_clips = 0
    for case, clip in enumerate(clips):
        n = len(clip.digits)
        if not n:
            continue
        denominator += n
        included_clips += 1
        if clip.speaker_cluster is None:
            missing += 1
            continue
        group_hits, group_spans = groups.get(clip.speaker_cluster, (0, 0))
        groups[clip.speaker_cluster] = group_hits + hit_counts[case], group_spans + n

    numerator = len(reported_by_either)
    result: dict[str, Any] = {
        "method": "percentile_bootstrap_speaker_cluster",
        "sampling_unit": "declared_speaker_cluster",
        "estimate_unit": "annotated_digit_span",
        "conditional_on_fixed_listener_pair": True,
        "speaker_membership_verified": False,
        "target_clip_count": included_clips,
        "target_clips_without_cluster": missing,
        "declared_cluster_count": len(groups),
        "minimum_clusters": _MIN_CLUSTERS,
        "numerator": numerator,
        "denominator": denominator,
        "point_rate": round(numerator / denominator, 6) if denominator else None,
        "confidence_level": 0.95,
        "interval_95": None,
        "bootstrap_draws": 0,
    }
    if not denominator:
        result["status"] = "no_target_spans"
    elif missing:
        result["status"] = "missing_speaker_clusters"
    elif len(groups) < _MIN_CLUSTERS:
        result["status"] = "insufficient_speaker_clusters"
    elif numerator in (0, denominator):
        result["status"] = "degenerate_observations"
    else:
        # Sort totals, not private pseudonyms, so seed/output stay stable under
        # key ordering or relabeling with equivalent group assignments.
        pools = sorted(groups.values())
        if all(hits * denominator == numerator * count for hits, count in pools):
            result["status"] = "degenerate_observations"
            return result

        draws: list[float] = []
        sample = random.Random(_BOOTSTRAP_SEED).choices
        for _ in range(_BOOTSTRAP_DRAWS):
            hits = spans = 0
            for h, n in sample(pools, k=len(pools)):
                hits += h
                spans += n
            draws.append(hits / spans)  # Every eligible cluster has >= 1 span.
        draws.sort()
        lower = draws[int(len(draws) * 0.025)]
        upper = draws[int(len(draws) * 0.975)]
        result.update(bootstrap_draws=len(draws), bootstrap_seed=_BOOTSTRAP_SEED)
        if round(lower, 6) == round(upper, 6):
            result["status"] = "degenerate_bootstrap_interval"
        else:
            result["status"] = "exploratory_interval"
            result["interval_95"] = [round(lower, 6), round(upper, 6)]
    return result


def score_blind_observations(key: BlindKey, sheet_a: Any, sheet_b: Any) -> dict[str, Any]:
    a, b = _read_answers(key, sheet_a, key.a), _read_answers(key, sheet_b, key.b)
    digits = _pair(a.digit, b.digit, sum(len(c.digits) for c in key.clips))
    digits.update(listener_a_uncertain=len(a.uncertain), listener_b_uncertain=len(b.uncertain))
    negative_count = sum(not c.digits for c in key.clips)
    return {
        "schema": "vpqa.blind-results.1",
        "scope": "synthetic_practice_only" if key.evidence == "synthetic_practice"
        else "submitted_blind_observations_unverified",
        "audio_read": False,
        "real_speech_measured": False,
        "consent_verified": False,
        "listener_independence_verified": False,
        "clip_count": len(key.clips),
        "digit_spans": digits,
        "digit_span_uncertainty": _digit_span_uncertainty(key.clips, a.digit | b.digit),
        "ordinary_spans": _pair(a.ordinary, b.ordinary, sum(len(c.ordinary) for c in key.clips)),
        "negative_controls": {
            "denominator": negative_count,
            "listener_a_digit_reported": len(a.negative),
            "listener_b_digit_reported": len(b.negative),
            "either_digit_reported": len(a.negative | b.negative),
        },
        "positive_clips_with_digit_outside_labels": {
            "denominator": len(key.clips) - negative_count,
            "listener_a": len(a.outside), "listener_b": len(b.outside),
        },
    }
