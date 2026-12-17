"""Frame-exact Stage 1 / Stage 2 review contract for offline redaction.

Checksums bind a decision file to a preview and detect stale approvals. They are
not signatures; an intentionally forged report or attestation is out of scope.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from voice_privacy_qa.audio import (
    MaskSpan, WavAudio, analyze_audio_masking, encode_pcm16_wav, plan_review_spans,
    read_pcm16_wav, render_frame_mask, sha256_bytes,
)
from voice_privacy_qa.models import Finding, MaskMode, RedactionConfig
from voice_privacy_qa.privacy_guard import (
    assert_distinct_paths, assert_privacy_safe_payload, atomic_write_bytes, atomic_write_text,
)

DECISIONS_SCHEMA = "2.0"
PLAN_SCHEMA = "1.0"
NOTE_CODES = frozenset((
    "reviewed_ok", "verified_no_leak", "extended_boundary",
    "false_positive_unmasked", "manual_missed_pii", "low_confidence_confirmed",
    # Emitted by parse_audacity_labels() for legacy label-track imports.
    "audacity_reviewed",
))
_MODES = frozenset(m.value for m in MaskMode)
_FID = re.compile(r"F[0-9]{3,6}")
_MANUAL_ID = re.compile(r"M[0-9]{3,6}")
_KIND = re.compile(r"[a-z][a-z0-9_]{0,39}")
_SHA = re.compile(r"[a-f0-9]{64}")
_PLAN_KEYS = {"schema_version", "input_sha256", "preview_sha256", "frames", "sample_rate", "channels",
              "render", "proposals"}
_ROW_KEYS = {"finding_id", "first_frame", "end_frame", "decision", "mask_mode", "note_code"}
_RENDER_KEYS = {"mask_mode", "fade_ms", "beep_freq_hz", "beep_dbfs", "noise_dbfs"}


def canonical_digest(payload: Any) -> str:
    """SHA-256 over sorted compact ASCII JSON, shared with the browser for decisions."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(encoded.encode("ascii"))


def prepare_review(
    wav: WavAudio, findings: Sequence[Finding], config: RedactionConfig,
) -> tuple[dict[str, Any], bytes, list[tuple[int, int]]]:
    frames = plan_review_spans(
        wav, findings, pad_before=config.pad_before, pad_after=config.pad_after,
        mode=config.mask_mode, snap_to_silence=config.snap_to_silence, max_snap_ms=config.max_snap_ms,
    )
    proposals = [{
        "finding_id": finding.id or f"F{idx:03d}",
        "kind": finding.kind,
        "action": finding.action,
        "first_frame": span.lo,
        "end_frame": span.hi,
    } for idx, (finding, span) in enumerate(zip(findings, frames), start=1)]
    render = {
        "mask_mode": config.mask_mode.value,
        "fade_ms": config.fade_ms,
        "beep_freq_hz": config.beep_freq_hz,
        "beep_dbfs": config.beep_dbfs,
        "noise_dbfs": config.noise_dbfs,
    }
    pcm, ranges = render_review(
        wav, render, [s for f, s in zip(findings, frames) if f.action.startswith("mask")],
    )
    plan = {
        "schema_version": PLAN_SCHEMA,
        "input_sha256": wav.sha256,
        "preview_sha256": sha256_bytes(encode_pcm16_wav(pcm, wav.framerate, wav.nchannels)),
        "frames": wav.nframes,
        "sample_rate": wav.framerate,
        "channels": wav.nchannels,
        "render": render,
        "proposals": proposals,
    }
    return plan, pcm, ranges


def render_review(
    wav: WavAudio, settings: Mapping[str, Any], spans: Sequence[MaskSpan],
) -> tuple[bytes, list[tuple[int, int]]]:
    return render_frame_mask(
        wav.raw, wav.framerate, wav.nchannels, spans,
        default_mode=MaskMode(settings["mask_mode"]),
        fade_ms=settings["fade_ms"], beep_freq_hz=settings["beep_freq_hz"],
        beep_dbfs=settings["beep_dbfs"], noise_dbfs=settings["noise_dbfs"],
    )


def _matches(pattern: re.Pattern[str], value: Any) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _valid_range(item: Mapping[str, Any], nframes: int) -> bool:
    lo, hi = item.get("first_frame"), item.get("end_frame")
    return type(lo) is int and type(hi) is int and 0 <= lo < hi <= nframes


def load_plan(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict) or report.get("state") != "review_required":
        raise ValueError("A current Stage 1 review report is required.")
    plan = report.get("review_plan")
    if not isinstance(plan, dict) or set(plan) != _PLAN_KEYS or plan.get("schema_version") != PLAN_SCHEMA:
        raise ValueError("Review report does not have a supported frame plan; rerun Stage 1.")
    if any(not _matches(_SHA, plan[k]) for k in ("input_sha256", "preview_sha256")):
        raise ValueError("Invalid WAV digest in Stage 1 review plan.")
    if any(type(plan[k]) is not int or plan[k] <= 0 for k in ("channels", "sample_rate")):
        raise ValueError("Invalid PCM layout in Stage 1 review plan.")
    if type(plan["frames"]) is not int or plan["frames"] < 0:
        raise ValueError("Invalid source frame count.")
    integrity = report.get("integrity")
    if not isinstance(integrity, dict) or (
        integrity.get("input_sha256"), integrity.get("output_sha256")
    ) != (plan["input_sha256"], plan["preview_sha256"]):
        raise ValueError("Stage 1 report and frame plan name different WAV files.")
    settings = plan["render"]
    if not isinstance(settings, dict) or set(settings) != _RENDER_KEYS or settings["mask_mode"] not in tuple(_MODES):
        raise ValueError("Invalid renderer settings in Stage 1 review plan.")
    for key in _RENDER_KEYS - {"mask_mode"}:
        n = settings[key]
        if key == "noise_dbfs" and n is None:
            continue
        if type(n) not in (int, float) or not math.isfinite(n):
            raise ValueError("Stage 1 render settings must be finite numbers.")
        if (key == "fade_ms" and n < 0) or (key == "beep_freq_hz" and n <= 0) or (key.endswith("_dbfs") and n > 0):
            raise ValueError("Stage 1 renderer settings are out of range.")
    proposals = plan["proposals"]
    if not isinstance(proposals, list):
        raise ValueError("Invalid list of Stage 1 proposals.")
    ids: set[str] = set()
    for proposal in proposals:
        if (
            not isinstance(proposal, dict)
            or set(proposal) != {"finding_id", "kind", "action", "first_frame", "end_frame"}
            or not _matches(_FID, proposal["finding_id"])
            or proposal["finding_id"] in ids
            or not _matches(_KIND, proposal["kind"])
            or proposal["action"] not in ("mask", "mask_and_review", "review", "ignore")
            or not _valid_range(proposal, plan["frames"])
        ):
            raise ValueError("Invalid or duplicate finding in Stage 1 review plan.")
        ids.add(proposal["finding_id"])
    return plan


def build_template_decisions(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Create an unapproved, source-bound draft with no implicit choices."""
    return {
        "schema_version": DECISIONS_SCHEMA,
        "review_plan_sha256": canonical_digest(plan),
        "input_sha256": plan["input_sha256"],
        "approved_by_human": False,
        "approval_sha256": None,
        "decisions": [{
            "finding_id": p["finding_id"],
            "first_frame": p["first_frame"],
            "end_frame": p["end_frame"],
            "decision": "pending",
            "mask_mode": None,
            "note_code": None,
        } for p in plan["proposals"]],
    }


def _load_json(raw: bytes) -> Any:
    def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Review JSON contains duplicate keys.")
            result[k] = v
        return result

    def reject_constant(_value: str) -> None:
        raise ValueError("Review JSON must contain only finite, standard JSON values.")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate, parse_constant=reject_constant)


def validate_decisions(payload: Any, plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or payload.get("schema_version") != DECISIONS_SCHEMA:
        raise ValueError("Unsupported decisions file; reopen the current reviewer and export new decisions.")
    if type(payload.get("approved_by_human")) is not bool:
        raise ValueError("approved_by_human must be a JSON boolean.")
    if payload["approved_by_human"] is not True:
        raise ValueError("Explicit human approval is required before export.")
    if (
        payload.get("input_sha256") != plan["input_sha256"]
        or payload.get("review_plan_sha256") != canonical_digest(plan)
    ):
        raise ValueError("Decisions do not match the original WAV or this review plan.")
    if set(payload) != {"schema_version", "review_plan_sha256", "input_sha256", "approved_by_human",
                        "approval_sha256", "decisions"} or not isinstance(payload["decisions"], list):
        raise ValueError("Invalid decisions schema.")
    required = {p["finding_id"]: p for p in plan["proposals"]}
    seen: set[str] = set()
    applied: list[dict[str, Any]] = []
    for row in payload["decisions"]:
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            raise ValueError("Invalid review decision entry.")
        fid = row["finding_id"]
        if (
            not isinstance(fid, str) or (fid not in required and not _matches(_MANUAL_ID, fid)) or fid in seen
        ):
            raise ValueError("Unknown or duplicate review decision ID.")
        seen.add(fid)
        if row["decision"] not in ("mask", "unmask"):
            raise ValueError("Review still has a pending finding; explicitly choose Mask or Unmask.")
        if not _valid_range(row, plan["frames"]):
            raise ValueError("Reviewed frames must be a nonempty interval inside the original WAV.")
        if row["mask_mode"] is not None and row["mask_mode"] not in tuple(_MODES):
            raise ValueError("Unsupported reviewed mask mode.")
        if row["note_code"] is not None and (
            not isinstance(row["note_code"], str) or row["note_code"] not in NOTE_CODES
        ):
            raise ValueError("Invalid controlled note code in review decision.")
        applied.append({**row, "kind": required[fid]["kind"] if fid in required else "manual"})
    if required.keys() - seen:
        raise ValueError("There are missing review decisions; all reported findings must be resolved.")
    signed = {k: v for k, v in payload.items() if k != "approval_sha256"}
    if payload["approval_sha256"] != canonical_digest(signed):
        raise ValueError("Review approval is missing or stale; reapprove the exact current decisions.")
    return applied


def finalize_redaction(
    input_wav: Path, output_wav: Path, audit_report: Path, *,
    decisions_path: Path, review_report: Path,
) -> dict[str, Any]:
    """Write only after source, all decisions and current approval have been validated."""
    assert_distinct_paths([input_wav, output_wav, audit_report, decisions_path, review_report])
    plan = load_plan(_load_json(review_report.read_bytes()))
    wav = read_pcm16_wav(input_wav)
    if (wav.sha256, wav.nframes, wav.framerate, wav.nchannels) != (
        plan["input_sha256"], plan["frames"], plan["sample_rate"], plan["channels"],
    ):
        raise ValueError("The source WAV does not match the recording used to make this review.")
    raw_decisions = decisions_path.read_bytes()
    payload = _load_json(raw_decisions)
    applied = validate_decisions(payload, plan)
    assert_privacy_safe_payload(payload)
    settings = plan["render"]
    default_mode = MaskMode(settings["mask_mode"])
    spans = [
        MaskSpan(d["first_frame"], d["end_frame"], MaskMode(d["mask_mode"] or default_mode.value))
        for d in applied if d["decision"] == "mask"
    ]
    masked_raw, ranges = render_review(wav, settings, spans)
    encoded = encode_pcm16_wav(masked_raw, wav.framerate, wav.nchannels)
    used_modes = {s.mode for s in spans}
    verify_mode = next(iter(used_modes)) if len(used_modes) == 1 else "mixed" if used_modes else default_mode
    verification = analyze_audio_masking(
        wav.raw, masked_raw, wav.framerate, wav.nchannels, ranges, mask_mode=verify_mode,
    )
    audit = {
        "schema_version": "3.0",
        "state": "human_reviewed",
        "approved_by_human": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "bound_decisions_json",
        "speaker_anonymization_guaranteed": False,
        "unmasked_audio_may_contain_sensitive_data": True,
        "integrity": {
            "input_sha256": wav.sha256,
            "output_sha256": sha256_bytes(encoded),
            "decisions_sha256": sha256_bytes(raw_decisions),
            "review_plan_sha256": payload["review_plan_sha256"],
        },
        "render_settings": settings,
        "summary": {
            "total_decisions": len(applied),
            "masked_count": len(spans),
            "unmasked_count": len(applied) - len(spans),
        },
        "applied_decisions": applied,
        "masked_sample_ranges": [[lo, hi] for lo, hi in ranges],
        "acoustic_verification": verification.to_dict(),
    }
    assert_privacy_safe_payload(audit)
    atomic_write_bytes(output_wav, encoded)
    atomic_write_text(audit_report, json.dumps(audit, indent=2) + "\n")
    return audit
