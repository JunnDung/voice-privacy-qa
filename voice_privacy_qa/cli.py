"""Command-line interface for Voice Privacy QA.

Supports both backwards-compatible v0.1 direct invocation:
    python redact.py input.wav preview.wav --words words.json --report review.json

And structured subcommands:
    redact       Stage-1 offline detection, preview masking, labels & offline HTML UI
    finalize     Stage-2 human-approved redaction with SHA-256 audit report
    review-ui    Generate offline CSP-locked HTML waveform reviewer from review.json
    inspect      Pre-flight privacy-safe WAV format & acoustic diagnostics
    eval         Run audio-level Privacy QA benchmark, drift sweep & WER stress test
    corpus-check Preflight versioned dataset metadata without opening recordings
    audit-form   Build a listener-only timestamp form from a private audit key
    audit-score  Score two local listener forms without opening the sound
    batch        Batch-process a directory of WAV recordings
    demo         Create a 100% synthetic Vietnamese demo bundle to explore the workflow
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import wave
from typing import Any, Sequence

from voice_privacy_qa.asr import transcribe_local_detailed
from voice_privacy_qa.audio import (
    analyze_audio_masking,
    encode_pcm16_wav,
    inspect_wav,
    read_pcm16_wav,
    write_pcm16_wav,
)
from voice_privacy_qa.blind_audit import answer_template, read_key, score_blind_observations
from voice_privacy_qa.corpus_preflight import (
    CorpusInputError,
    ROLES,
    SPLITS,
    load_local_json,
    validate_manifest,
)
from voice_privacy_qa.detectors import DETECTOR_REGISTRY, detect_findings_with_secrets
from voice_privacy_qa.models import (
    ALL_ENTITIES,
    ALL_INCLUDING_EXTENDED_ENTITIES,
    MaskMode,
    RedactionConfig,
    parse_words_json,
    validate_words,
)
from voice_privacy_qa.privacy_guard import (
    PrivacyLeakError,
    assert_distinct_paths,
    assert_privacy_safe_payload,
    atomic_write_bytes,
    atomic_write_text,
)
from voice_privacy_qa.qa_eval import (
    build_synthetic_corpus,
    compare_baseline_vs_vietnamese,
    compare_snap_to_silence,
    compute_blind_audit_metrics,
    format_benchmark_markdown,
    format_optional_rate,
    load_eval_input,
    run_asr_wer_stress_test,
    run_drift_padding_sweep,
    synthesize_case_pcm16,
)
from voice_privacy_qa.review import export_audacity_labels, generate_review_html
from voice_privacy_qa.review_contract import (
    build_template_decisions,
    finalize_redaction,
    load_plan,
    prepare_review,
)

SUBCOMMANDS = frozenset(
    {"redact", "finalize", "review-ui", "inspect", "eval", "audit-form", "audit-score", "batch", "demo", "corpus-check"}
)


def _parse_entities(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().lower()
    if cleaned == "all":
        return ALL_ENTITIES
    if cleaned in ("all+extended", "extended", "full"):
        return ALL_INCLUDING_EXTENDED_ENTITIES
    items = tuple(dict.fromkeys(p.strip() for p in cleaned.split(",") if p.strip()))
    if not items:
        raise argparse.ArgumentTypeError("Provide at least one entity, 'all', or 'all+extended'.")
    unknown = [e for e in items if e not in DETECTOR_REGISTRY]
    if unknown:
        valid = ", ".join(sorted(DETECTOR_REGISTRY))
        raise argparse.ArgumentTypeError(
            f"Unknown entities: {', '.join(unknown)}. Available: all, all+extended, {valid}"
        )
    return items


def _add_redact_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input_wav", type=Path, help="Input uncompressed PCM 16-bit WAV.")
    parser.add_argument("masked_wav", type=Path, help="Output preview masked WAV.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--words",
        type=Path,
        help="Replay JSON list with text/start/end/confidence fields.",
    )
    source.add_argument(
        "--model-dir",
        type=Path,
        help="Previously installed offline CTranslate2 Whisper directory.",
    )
    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Zero-PII QA review JSON output path.",
    )
    parser.add_argument(
        "--entities",
        type=_parse_entities,
        default=ALL_ENTITIES,
        help="Comma-separated entity detectors or 'all' (default: all).",
    )
    parser.add_argument(
        "--mask-mode",
        type=MaskMode.parse,
        default=MaskMode.SILENCE,
        help="Destructive replacement mode: silence, beep, or comfort_noise (default: silence).",
    )
    parser.add_argument("--pad", type=float, default=0.18, help="Symmetric padding in seconds (default: 0.18).")
    parser.add_argument("--pad-before", type=float, default=None, help="Pre-span padding override (seconds).")
    parser.add_argument("--pad-after", type=float, default=None, help="Post-span padding override (seconds).")
    parser.add_argument("--fade-ms", type=float, default=0.0, help="Anti-click outer fade duration in ms (default: 0).")
    parser.add_argument("--snap-to-silence", action="store_true", help="Expand mask edges outward to a quiet valley when speech straddles a cut.")
    parser.add_argument("--max-snap-ms", type=float, default=120.0, help="Max outward silence-snap expansion per edge in ms (default: 120).")
    parser.add_argument("--beep-freq", type=float, default=1000.0, help="Beep frequency in Hz (default: 1000).")
    parser.add_argument("--beep-dbfs", type=float, default=-18.0, help="Beep level in dBFS (default: -18).")
    parser.add_argument("--noise-dbfs", type=float, default=None, help="Comfort noise level in dBFS (default: auto floor).")
    parser.add_argument("--max-gap", type=float, default=0.50, help="Max inter-word gap to join digits (seconds).")
    parser.add_argument("--review-join-gap", type=float, default=1.20, help="Gap threshold to flag pause-split phone candidates.")
    parser.add_argument("--low-confidence", type=float, default=0.70, help="ASR confidence threshold below which review is required.")
    parser.add_argument("--no-landline", action="store_true", help="Disable Vietnamese 02x landline detection.")
    parser.add_argument("--no-hesitation-bridge", action="store_true", help="Disable bridging across hesitation fillers (ờ/à/ừm).")
    parser.add_argument("--no-asr-recovery", action="store_true", help="Disable single-token ASR substitution corruption recovery.")
    parser.add_argument("--audacity-labels", type=Path, default=None, help="Optional Audacity label track (.txt) output path.")
    parser.add_argument("--review-html", type=Path, default=None, help="Optional offline HTML5 waveform reviewer output path.")
    parser.add_argument("--decisions-template", type=Path, default=None, help="Optional Stage-2 unapproved decisions JSON template.")
    parser.add_argument("--device", default="cpu", help="Local ASR device (default: cpu).")
    parser.add_argument("--compute-type", default="int8", help="Local ASR CTranslate2 compute type (default: int8).")
    parser.add_argument("--no-vad", action="store_true", help="Disable VAD filter in local faster-whisper.")


def run_redact_stage(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Execute Stage-1 preview redaction with strict zero-PII enforcement."""
    t0 = time.perf_counter()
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


def _run_finalize(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        finalize_redaction(
            args.input_wav,
            args.output_wav,
            args.report,
            decisions_path=args.decisions,
            review_report=args.review_report,
        )
    except (OSError, ValueError, PrivacyLeakError, wave.Error) as exc:
        parser.error(str(exc))
    return 0


def _run_review_ui(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        assert_distinct_paths([args.report_json, args.output_html])
        data = json.loads(args.report_json.read_text(encoding="utf-8"))
        html = generate_review_html(data)
        atomic_write_text(args.output_html, html)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 0


def _run_inspect(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        info = inspect_wav(args.input_wav)
    except OSError as exc:
        parser.error(str(exc))
    assert_privacy_safe_payload(info)
    rendered = json.dumps(info, indent=2) + "\n"
    if args.json_out is not None:
        assert_distinct_paths([args.input_wav, args.json_out])
        atomic_write_text(args.json_out, rendered)
    print(rendered, end="")
    return 0 if info.get("pcm16_compatible") else 2


def _run_audit_form(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        if args.json_out is not None:
            assert_distinct_paths([args.key, args.json_out])
        out = answer_template(read_key(load_local_json(args.key)), args.listener)
        assert_privacy_safe_payload(out)
        rendered = json.dumps(out, indent=2) + "\n"
        if args.json_out is not None:
            with args.json_out.open("x", encoding="utf-8") as target:
                target.write(rendered)
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "Use a new local JSON filename for the form.")
    print(rendered, end="")
    return 0


def _run_audit_score(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        paths = [p for p in (args.listener_a, args.listener_b, args.blind_key, args.json_out) if p is not None]
        assert_distinct_paths(paths)
        sheet_a, sheet_b = load_local_json(args.listener_a), load_local_json(args.listener_b)
        if args.blind_key is not None:
            key = read_key(load_local_json(args.blind_key))
            metrics = score_blind_observations(key, sheet_a, sheet_b)
        else:
            metrics = compute_blind_audit_metrics(sheet_a, sheet_b)
            metrics.update(scope="legacy_unverified_span_flags", real_speech_measured=False)
        assert_privacy_safe_payload(metrics)
        rendered = json.dumps(metrics, indent=2) + "\n"
        if args.json_out is not None:
            atomic_write_text(args.json_out, rendered)
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "Cannot write local audit aggregate.")
    print(rendered, end="")
    return 0


def _run_corpus_check(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        if args.json_out is not None:
            assert_distinct_paths([args.manifest, args.json_out])
        verified = validate_manifest(load_local_json(args.manifest))
        assert_privacy_safe_payload(verified.summary)
        rendered = json.dumps(verified.summary, indent=2) + "\n"
        if args.json_out is not None:
            atomic_write_text(args.json_out, rendered)
    except (OSError, CorpusInputError, ValueError) as exc:
        parser.error("Cannot read or write the local report." if isinstance(exc, OSError) else str(exc))
    print(rendered, end="")
    return 0


def _run_eval(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not math.isfinite(args.pad) or args.pad < 0:
        parser.error("--pad must be a nonnegative finite number.")
    try:
        out_paths = [p for p in (args.corpus, args.json_out, args.md_out) if p is not None]
        assert_distinct_paths(out_paths)
        if args.corpus is not None:
            corpus, evidence = load_eval_input(args.corpus, role=args.role, split=args.split)
        elif args.role is not None or args.split is not None:
            raise CorpusInputError("select_manifest", hint="--split and --role require --corpus.")
        else:
            corpus, evidence = None, {"preflight": "built_in_synthetic", "audio_read": False}
    except ValueError as exc:
        parser.error(str(exc))

    report = compare_baseline_vs_vietnamese(
        corpus=corpus, pad=args.pad,
        verify_audio=corpus is None and not args.no_audio_verify,
    )
    report["corpus_input"] = evidence
    if evidence["preflight"] == "validated_metadata":
        report["benchmark_notice"] += f" Cohort: {evidence['role']} / {evidence['split']} (metadata checked)."
    elif evidence["preflight"] == "legacy_unverified":
        report["benchmark_notice"] += " Legacy input: split and provenance are unverified."
    if args.drift_sweep:
        report["drift_padding_sweep"] = run_drift_padding_sweep(corpus=corpus)
    if args.wer_stress:
        report["asr_wer_stress"] = run_asr_wer_stress_test(pad=args.pad)
    if args.snap_eval:
        report["snap_to_silence_eval"] = compare_snap_to_silence()

    md = format_benchmark_markdown(report)
    if args.drift_sweep:
        md += "\n## Alignment-Drift vs. Padding Sweep (Phone)\n\n"
        md += "| Alignment Drift | Pad (±s) | Full Recall | Uncovered spans | Max uncovered (ms) | Over-Redaction (s) |\n"
        md += "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        for row in report["drift_padding_sweep"]:
            md += (
                f"| ±{row['drift_ms']:.0f} ms | {row['pad_sec']:.2f} s | "
                f"{format_optional_rate(row['full_coverage_recall'])} | {format_optional_rate(row['uncovered_span_rate'])} | "
                f"{row['max_single_span_leaked_ms']:.0f} ms | {row['over_redaction_sec']:.2f} s |\n"
            )
    if args.wer_stress:
        md += "\n## Simulated ASR Error Stress Test (Overlap Proxy)\n\n"
        md += "| Scenario | Cases | Overlapping mask | Overlapping flag | No overlapping flag |\n"
        md += "| --- | ---: | ---: | ---: | ---: |\n"
        for row in report["asr_wer_stress"]:
            md += (
                f"| {row['scenario']} | {row['cases']} | {row['overlapping_mask_rate']:.1%} | "
                f"{row['overlapping_flag_rate']:.1%} | {row['no_overlapping_flag_rate']:.1%} |\n"
            )
    if args.snap_eval:
        sn = report["snap_to_silence_eval"]
        w_off = sn["without_snap"]
        w_on = sn["with_snap"]
        md += (
            f"\n## Synthetic Energy-Aware Silence Snap A/B (drift={sn['drift_ms']:.0f}ms, compact pad={sn['compact_pad_sec']:.2f}s)\n\n"
            "| Mode | GT Spans | Spans with residual energy | Residual energy rate | Total Masked (s) |\n"
            "| --- | ---: | ---: | ---: | ---: |\n"
            f"| Without snap | {w_off['gt_spans']} | {w_off['acoustic_leaked_spans']} | {w_off['acoustic_leakage_rate']:.1%} | {w_off['total_masked_sec']:.2f} s |\n"
            f"| With snap (±{sn['max_snap_ms']:.0f}ms cap) | {w_on['gt_spans']} | {w_on['acoustic_leaked_spans']} | {w_on['acoustic_leakage_rate']:.1%} | {w_on['total_masked_sec']:.2f} s |\n"
        )

    assert_privacy_safe_payload(report)
    if args.json_out is not None:
        atomic_write_text(args.json_out, json.dumps(report, indent=2) + "\n")
    if args.md_out is not None:
        atomic_write_text(args.md_out, md)

    print(md)
    return 0


def _run_batch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    in_dir: Path = args.input_dir
    out_dir: Path = args.output_dir
    if not in_dir.is_dir():
        parser.error(f"Input directory not found: {in_dir}")
    if in_dir.resolve() == out_dir.resolve():
        parser.error("Input and output directories must be distinct.")

    wav_files = sorted(in_dir.glob("*.wav"))
    if not wav_files:
        parser.error(f"No .wav files found in {in_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    file_summaries: list[dict[str, Any]] = []

    for wav_path in wav_files:
        stem = wav_path.stem
        words_path: Path | None = None
        if args.model_dir is None:
            candidate_a = wav_path.with_suffix(".words.json")
            candidate_b = wav_path.with_suffix(".json")
            if candidate_a.is_file():
                words_path = candidate_a
            elif candidate_b.is_file():
                words_path = candidate_b
            else:
                parser.error(
                    f"Missing sidecar words JSON for {wav_path.name} "
                    f"(expected {candidate_a.name} or {candidate_b.name}, or pass --model-dir)."
                )

        sub_args = argparse.Namespace(
            input_wav=wav_path,
            masked_wav=out_dir / f"{stem}.preview.wav",
            words=words_path,
            model_dir=args.model_dir,
            report=out_dir / f"{stem}.review.json",
            entities=args.entities,
            mask_mode=args.mask_mode,
            pad=args.pad,
            pad_before=None,
            pad_after=None,
            fade_ms=args.fade_ms,
            snap_to_silence=args.snap_to_silence,
            max_snap_ms=args.max_snap_ms,
            beep_freq=1000.0,
            beep_dbfs=-18.0,
            noise_dbfs=None,
            max_gap=args.max_gap,
            review_join_gap=1.20,
            low_confidence=0.70,
            no_landline=False,
            no_hesitation_bridge=False,
            no_asr_recovery=False,
            audacity_labels=(out_dir / f"{stem}.labels.txt") if args.audacity_labels else None,
            review_html=(out_dir / f"{stem}.review.html") if args.review_html else None,
            decisions_template=None,
            device="cpu",
            compute_type="int8",
            no_vad=False,
        )
        rep = run_redact_stage(sub_args, parser)
        file_summaries.append(
            {
                "file_stem": stem,
                "state": rep["state"],
                "finding_count": rep["summary"]["finding_count"],
                "mask_count": rep["summary"]["mask_count"],
                "mask_and_review_count": rep["summary"]["mask_and_review_count"],
                "review_only_count": rep["summary"]["review_only_count"],
                "boundary_warning_count": rep["acoustic_verification"]["boundary_warning_count"],
                "masked_ratio": rep["acoustic_verification"]["masked_ratio"],
            }
        )

    batch_summary = {
        "schema_version": "2.0",
        "state": "review_required",
        "unmasked_audio_may_contain_sensitive_data": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file_count": len(file_summaries),
        "total_findings": sum(f["finding_count"] for f in file_summaries),
        "total_boundary_warnings": sum(f["boundary_warning_count"] for f in file_summaries),
        "files": file_summaries,
    }
    assert_privacy_safe_payload(batch_summary)
    atomic_write_text(out_dir / "batch_summary.json", json.dumps(batch_summary, indent=2) + "\n")
    print(f"Processed {len(file_summaries)} recordings -> {out_dir}")
    return 0


def _run_demo(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Create a 100% synthetic Vietnamese demo workspace with audio, report & HTML UI."""
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_synthetic_corpus(phone_only=False)
    case = corpus[0]  # synthetic spoken Vietnamese phone
    raw_pcm = synthesize_case_pcm16(case, rate=16000)

    input_wav = out_dir / "synthetic_input.wav"
    words_json = out_dir / "synthetic_words.json"
    preview_wav = out_dir / "synthetic_preview.wav"
    review_json = out_dir / "synthetic_review.json"
    labels_txt = out_dir / "synthetic_labels.txt"
    review_html = out_dir / "synthetic_review.html"
    decisions_tpl = out_dir / "synthetic_decisions_template.json"

    write_pcm16_wav(input_wav, raw_pcm, 16000, 1)
    atomic_write_text(
        words_json,
        json.dumps(
            [
                {
                    "text": w.text,
                    "start": w.start,
                    "end": w.end,
                    "confidence": w.confidence,
                }
                for w in case.words
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    sub_args = argparse.Namespace(
        input_wav=input_wav,
        masked_wav=preview_wav,
        words=words_json,
        model_dir=None,
        report=review_json,
        entities=ALL_ENTITIES,
        mask_mode=args.mask_mode,
        pad=0.18,
        pad_before=None,
        pad_after=None,
        fade_ms=10.0,
        beep_freq=1000.0,
        beep_dbfs=-18.0,
        noise_dbfs=None,
        max_gap=0.50,
        review_join_gap=1.20,
        low_confidence=0.70,
        no_landline=False,
        no_hesitation_bridge=False,
        audacity_labels=labels_txt,
        review_html=review_html,
        decisions_template=decisions_tpl,
        device="cpu",
        compute_type="int8",
        no_vad=False,
    )
    run_redact_stage(sub_args, parser)
    print(f"Synthetic demo generated in: {out_dir}")
    print(f"  - Open offline reviewer: {review_html}")
    print(f"  - Load preview WAV:      {preview_wav}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-privacy-qa",
        description="Voice Privacy QA: offline-first Vietnamese audio PII redaction and QA toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_redact = sub.add_parser(
        "redact",
        help="Stage-1 preview redaction (also default when invoked without a subcommand).",
    )
    _add_redact_args(p_redact)

    p_fin = sub.add_parser(
        "finalize",
        help="Stage-2 human-approved redaction with tamper-evident SHA-256 audit report.",
    )
    p_fin.add_argument("input_wav", type=Path, help="Original uncompressed PCM 16-bit WAV.")
    p_fin.add_argument("output_wav", type=Path, help="Final redacted PCM 16-bit WAV.")
    p_fin.add_argument("--decisions", type=Path, required=True, help="Approved, source-bound decisions.json.")
    p_fin.add_argument("--review-report", type=Path, required=True, help="Stage 1 review.json that opened in the reviewer.")
    p_fin.add_argument("--report", type=Path, required=True, help="Final SHA-256 audit JSON path.")

    p_ui = sub.add_parser(
        "review-ui",
        help="Generate self-contained offline HTML5 waveform reviewer from a review.json.",
    )
    p_ui.add_argument("report_json", type=Path)
    p_ui.add_argument("output_html", type=Path)

    p_insp = sub.add_parser(
        "inspect",
        help="Pre-flight privacy-safe WAV format & acoustic diagnostics.",
    )
    p_insp.add_argument("input_wav", type=Path)
    p_insp.add_argument("--json-out", type=Path, default=None)

    p_eval = sub.add_parser(
        "eval",
        help="Run audio-level Privacy QA benchmark, drift sweep & WER stress test.",
    )
    p_eval.add_argument("--corpus", type=Path, default=None, help="Versioned local manifest or unverified legacy replay.")
    p_eval.add_argument("--role", choices=ROLES, help="Choose one evidence cohort for a versioned manifest.")
    p_eval.add_argument("--split", choices=SPLITS, help="Choose one subgroup (versioned manifest default: test).")
    p_eval.add_argument("--pad", type=float, default=0.18)
    p_eval.add_argument("--drift-sweep", action="store_true", help="Include alignment-drift vs padding sweep.")
    p_eval.add_argument("--wer-stress", action="store_true", help="Include ASR WER corruption stress test.")
    p_eval.add_argument("--snap-eval", action="store_true", help="Include energy-aware silence-snap A/B comparison.")
    p_eval.add_argument("--no-audio-verify", action="store_true", help="Skip synthetic WAV synthesis verification.")
    p_eval.add_argument("--json-out", type=Path, default=None, help="Optional JSON benchmark report output.")
    p_eval.add_argument("--md-out", type=Path, default=None, help="Optional Markdown benchmark report output.")

    p_corpus = sub.add_parser("corpus-check", help="Check a versioned local manifest without opening any audio.")
    p_corpus.add_argument("manifest", type=Path)
    p_corpus.add_argument("--json-out", type=Path, help="Write only aggregate counts and evidence limits.")

    p_form = sub.add_parser("audit-form", help="Create a neutral JSON form; do not share the private key.")
    p_form.add_argument("key", type=Path)
    p_form.add_argument("--listener", choices=("A", "B"), required=True)
    p_form.add_argument("--json-out", type=Path, help="New local file for the neutral form.")

    p_audit = sub.add_parser(
        "audit-score",
        help="Score a two-listener blind audible-leakage QA audit (union leakage + Cohen's kappa).",
    )
    p_audit.add_argument("listener_a", type=Path, help="Completed listener A JSON form.")
    p_audit.add_argument("listener_b", type=Path, help="Completed listener B JSON form.")
    p_audit.add_argument("--blind-key", type=Path, help="Private key for scoring the timestamp-only forms.")
    p_audit.add_argument("--json-out", type=Path, default=None)

    p_batch = sub.add_parser(
        "batch",
        help="Batch-process a folder of PCM16 WAV files + sidecar .words.json (or --model-dir).",
    )
    p_batch.add_argument("input_dir", type=Path)
    p_batch.add_argument("output_dir", type=Path)
    p_batch.add_argument("--model-dir", type=Path, default=None)
    p_batch.add_argument("--entities", type=_parse_entities, default=ALL_ENTITIES)
    p_batch.add_argument("--mask-mode", type=MaskMode.parse, default=MaskMode.SILENCE)
    p_batch.add_argument("--pad", type=float, default=0.18)
    p_batch.add_argument("--fade-ms", type=float, default=0.0)
    p_batch.add_argument("--snap-to-silence", action="store_true")
    p_batch.add_argument("--max-snap-ms", type=float, default=120.0)
    p_batch.add_argument("--max-gap", type=float, default=0.50)
    p_batch.add_argument("--audacity-labels", action="store_true", help="Also emit .labels.txt per recording.")
    p_batch.add_argument("--review-html", action="store_true", help="Also emit .review.html per recording.")

    p_demo = sub.add_parser(
        "demo",
        help="Generate a 100%% synthetic Vietnamese demo WAV, preview, report, labels & offline HTML UI.",
    )
    p_demo.add_argument("output_dir", type=Path, nargs="?", default=Path("demo_output"))
    p_demo.add_argument("--mask-mode", type=MaskMode.parse, default=MaskMode.BEEP)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Backwards-compatible v0.1 direct invocation:
    # `python redact.py input.wav preview.wav --words words.json --report review.json`
    if raw_argv and raw_argv[0] not in SUBCOMMANDS and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["redact"] + raw_argv

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "redact":
        run_redact_stage(args, parser)
        return 0
    if args.command == "finalize":
        return _run_finalize(args, parser)
    if args.command == "review-ui":
        return _run_review_ui(args, parser)
    if args.command == "inspect":
        return _run_inspect(args, parser)
    if args.command == "eval":
        return _run_eval(args, parser)
    if args.command == "corpus-check":
        return _run_corpus_check(args, parser)
    if args.command == "audit-form":
        return _run_audit_form(args, parser)
    if args.command == "audit-score":
        return _run_audit_score(args, parser)
    if args.command == "batch":
        return _run_batch(args, parser)
    if args.command == "demo":
        return _run_demo(args, parser)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
