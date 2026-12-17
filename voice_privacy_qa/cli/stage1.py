"""Stage-1 preview redaction command (zero-PII enforcement)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import time
import wave
from typing import Any

from voice_privacy_qa.asr import transcribe_local_detailed
from voice_privacy_qa.audio import analyze_audio_masking, encode_pcm16_wav, read_pcm16_wav
from voice_privacy_qa.cli.options import _validate_render_numeric_options
from voice_privacy_qa.detectors import detect_findings_with_secrets
from voice_privacy_qa.models import RedactionConfig, parse_words_json, validate_words
from voice_privacy_qa.privacy_guard import (
    assert_distinct_paths, assert_privacy_safe_payload, atomic_write_bytes, atomic_write_text,
    PrivacyLeakError,
)
from voice_privacy_qa.review import export_audacity_labels, generate_review_html
from voice_privacy_qa.review_contract import build_template_decisions, load_plan, prepare_review


def run_redact_stage(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Execute Stage-1 preview redaction with strict zero-PII enforcement."""
    t0 = time.perf_counter()
    _validate_render_numeric_options(args, parser)
    paths = [args.input_wav, args.masked_wav, args.report]
    for opt in (args.words, args.audacity_labels, args.review_html, args.decisions_template):
        if opt is not None:
            paths.append(opt)
    try:
        assert_distinct_paths(paths)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        wav = read_pcm16_wav(args.input_wav)
    except (OSError, ValueError, wave.Error) as exc:
        parser.error(str(exc))

    asr_warnings: list[str] = []
    if args.words is not None:
        try:
            words = parse_words_json(args.words.read_text(encoding="utf-8"))
            validate_words(words, duration=wav.duration)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Invalid or unordered timestamps; no output written. ({exc})")
        source = "timestamp_replay"
    else:
        asr_res = transcribe_local_detailed(
            args.input_wav,
            args.model_dir,
            device=args.device,
            compute_type=args.compute_type,
            vad_filter=not args.no_vad,
            audio_duration=wav.duration,
        )
        words = list(asr_res.words)
        asr_warnings = list(asr_res.warnings)
        try:
            validate_words(words, duration=wav.duration)
        except ValueError as exc:
            parser.error(f"Invalid or unordered timestamps; no output written. ({exc})")
        source = "local_asr"

    pad_before = args.pad if args.pad_before is None else args.pad_before
    pad_after = args.pad if args.pad_after is None else args.pad_after
    try:
        config = RedactionConfig(
            entities=tuple(args.entities),
            max_gap=args.max_gap,
            review_join_gap=max(args.max_gap, args.review_join_gap),
            low_confidence_threshold=args.low_confidence,
            pad_before=pad_before,
            pad_after=pad_after,
            mask_mode=args.mask_mode,
            beep_freq_hz=args.beep_freq,
            beep_dbfs=args.beep_dbfs,
            noise_dbfs=args.noise_dbfs,
            fade_ms=args.fade_ms,
            snap_to_silence=bool(getattr(args, "snap_to_silence", False)),
            max_snap_ms=float(getattr(args, "max_snap_ms", 120.0)),
            include_landline=not args.no_landline,
            allow_hesitation_bridge=not args.no_hesitation_bridge,
            allow_asr_corruption_recovery=not bool(getattr(args, "no_asr_recovery", False)),
        )
    except ValueError as exc:
        parser.error(f"Invalid redaction options: {exc}")

    findings, secret_values = detect_findings_with_secrets(words, config=config)
    try:
        plan, masked_raw, ranges = prepare_review(wav, findings, config)
    except (ValueError, OverflowError) as exc:
        parser.error(f"Cannot plan masked frames: {exc}")
    preview_bytes = encode_pcm16_wav(masked_raw, wav.framerate, wav.nchannels)
    verification = analyze_audio_masking(
        wav.raw,
        masked_raw,
        wav.framerate,
        wav.nchannels,
        ranges,
        mask_mode=config.mask_mode,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    public_findings = [f.to_public_dict() for f in findings]
    report: dict[str, Any] = {
        "schema_version": "3.0",
        "state": "review_required",
        "unmasked_audio_may_contain_sensitive_data": True,
        "speaker_anonymization_guaranteed": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "entities_enabled": list(config.entities),
        "integrity": {
            "input_sha256": wav.sha256,
            "output_sha256": plan["preview_sha256"],
        },
        "render_settings": {
            "mask_mode": config.mask_mode.value,
            "pad_before_sec": config.pad_before,
            "pad_after_sec": config.pad_after,
            "fade_ms": config.fade_ms,
            "snap_to_silence": config.snap_to_silence,
            "max_snap_ms": config.max_snap_ms if config.snap_to_silence else None,
        },
        "summary": {
            "finding_count": len(public_findings),
            "mask_count": sum(1 for f in findings if f.action == "mask"),
            "mask_and_review_count": sum(1 for f in findings if f.action == "mask_and_review"),
            "review_only_count": sum(1 for f in findings if f.action == "review"),
            "processing_ms": round(elapsed_ms, 2),
        },
        "asr_warnings": asr_warnings,
        "findings": public_findings,
        "review_plan": plan,
        "masked_sample_ranges": [[lo, hi] for lo, hi in ranges],
        "acoustic_verification": verification.to_dict(),
    }

    # Validate every artifact before committing the preview to disk.
    try:
        load_plan(report)
        assert_privacy_safe_payload(report, forbidden_values=secret_values)
        template = build_template_decisions(plan) if args.decisions_template else None
        if template is not None:
            assert_privacy_safe_payload(template, forbidden_values=secret_values)
        html = generate_review_html(report) if args.review_html else None
        labels = (
            export_audacity_labels([
                {
                    "id": p["finding_id"], "kind": p["kind"], "action": p["action"],
                    "start": p["first_frame"] / wav.framerate, "end": p["end_frame"] / wav.framerate,
                }
                for p in plan["proposals"]
            ])
            if args.audacity_labels else None
        )
    except (ValueError, PrivacyLeakError) as exc:
        parser.error(str(exc))
    atomic_write_bytes(args.masked_wav, preview_bytes)
    atomic_write_text(args.report, json.dumps(report, indent=2) + "\n")
    if labels is not None:
        atomic_write_text(args.audacity_labels, labels)
    if template is not None:
        atomic_write_text(args.decisions_template, json.dumps(template, indent=2) + "\n")
    if html is not None:
        atomic_write_text(args.review_html, html)

    return report
