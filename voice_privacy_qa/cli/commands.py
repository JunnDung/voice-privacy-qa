"""Individual CLI commands other than Stage 1, batch and demo."""
from __future__ import annotations

import argparse
import json
import math
import sys
import wave

from voice_privacy_qa.asr import transcribe_local_detailed
from voice_privacy_qa.audio import inspect_wav, read_pcm16_wav
from voice_privacy_qa.blind_audit import answer_template, read_key, score_blind_observations
from voice_privacy_qa.cli.options import _validate_render_numeric_options
from voice_privacy_qa.corpus_preflight import CorpusInputError, load_local_json, validate_manifest
from voice_privacy_qa.leak_probe import probe_words
from voice_privacy_qa.models import RedactionConfig, parse_words_json, validate_words
from voice_privacy_qa.privacy_guard import (
    assert_distinct_paths, assert_privacy_safe_payload, atomic_write_text, PrivacyLeakError,
)
from voice_privacy_qa.qa_eval import (
    compare_baseline_vs_vietnamese, compare_snap_to_silence, compute_blind_audit_metrics,
    evaluate_regression_gate, format_benchmark_markdown, format_optional_rate, load_eval_input,
    run_asr_wer_stress_test, run_drift_padding_sweep,
)
from voice_privacy_qa.review import generate_review_html
from voice_privacy_qa.review_contract import finalize_redaction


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
        if not isinstance(data, dict):
            raise ValueError("Review report JSON must be a JSON object.")
        html = generate_review_html(data)
        atomic_write_text(args.output_html, html)
    except (OSError, ValueError, TypeError, PrivacyLeakError, json.JSONDecodeError) as exc:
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
    return 0 if info.get("valid_wav") and info.get("pcm16_compatible") else 2


def _run_audit_form(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        if args.json_out is not None:
            assert_distinct_paths([args.key, args.json_out])
    except ValueError as exc:
        parser.error(str(exc))
    if not args.key.is_file():
        parser.error(f"Blind key file not found: {args.key.name}")
    try:
        out = answer_template(read_key(load_local_json(args.key)), args.listener)
        assert_privacy_safe_payload(out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(out, indent=2) + "\n"
    if args.json_out is not None:
        try:
            with args.json_out.open("x", encoding="utf-8") as target:
                target.write(rendered)
        except FileExistsError:
            parser.error("Refusing to overwrite an existing form file; use a new local JSON filename.")
        except OSError:
            parser.error("Cannot write the local form file.")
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


def _run_verify_final(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Offline ASR round-trip leak probe on a finalized WAV (zero-transcript).

    Exit codes: 0 = probe_clear, 2 = residual PII suspected / review suggested.
    """
    try:
        paths = [p for p in (args.final_wav, args.words, args.audit, args.json_out) if p is not None]
        assert_distinct_paths(paths)
        wav = read_pcm16_wav(args.final_wav)
    except (OSError, ValueError, wave.Error) as exc:
        parser.error(str(exc))

    _validate_render_numeric_options(args, parser)

    audit_verified: bool | None = None
    if args.audit is not None:
        try:
            audit = json.loads(args.audit.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Cannot read audit JSON: {exc}")
        integrity = audit.get("integrity") if isinstance(audit, dict) else None
        expected = integrity.get("output_sha256") if isinstance(integrity, dict) else None
        if not isinstance(expected, str) or expected != wav.sha256:
            parser.error(
                "The finalized WAV does not match the audit report output_sha256; "
                "probe the exact file that finalize produced."
            )
        audit_verified = True

    try:
        config = RedactionConfig(
            entities=tuple(args.entities),
            max_gap=args.max_gap,
            review_join_gap=max(args.max_gap, 1.20),
            low_confidence_threshold=args.low_confidence,
            pad_before=args.pad,
            pad_after=args.pad,
            include_landline=not args.no_landline,
            allow_hesitation_bridge=not args.no_hesitation_bridge,
            allow_asr_corruption_recovery=not args.no_asr_recovery,
        )
    except ValueError as exc:
        parser.error(f"Invalid probe options: {exc}")
    try:
        if args.words is not None:
            words = parse_words_json(args.words.read_text(encoding="utf-8"))
            validate_words(words, duration=wav.duration)
            result = probe_words(
                words,
                config=config,
                source="timestamp_replay",
                audio_sha256=wav.sha256,
                audit_sha256_verified=audit_verified,
            )
        else:
            asr = transcribe_local_detailed(
                args.final_wav,
                args.model_dir,
                language=args.language,
                device=args.device,
                compute_type=args.compute_type,
                vad_filter=not args.no_vad,
                audio_duration=wav.duration,
            )
            result = probe_words(
                list(asr.words),
                config=config,
                source="local_asr",
                audio_sha256=wav.sha256,
                asr_warnings=asr.warnings,
                model_dir_name=asr.model_dir_name,
                audit_sha256_verified=audit_verified,
            )
    except (OSError, ValueError, RuntimeError, PrivacyLeakError) as exc:
        parser.error(str(exc))

    result["duration_sec"] = round(wav.duration, 4)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.json_out is not None:
        atomic_write_text(args.json_out, rendered)
    print(rendered, end="")
    return 0 if result["state"] == "probe_clear" else 2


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
    if getattr(args, "gate", False) and args.corpus is not None:
        parser.error("--gate applies only to the built-in synthetic benchmark, not to --corpus.")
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

    gate_violations: list[str] = []
    if getattr(args, "gate", False):
        gate_violations = evaluate_regression_gate(report)
        if gate_violations:
            md += "\n## Regression Gate: FAIL\n\n" + "\n".join(f"- {v}" for v in gate_violations) + "\n"
        else:
            md += "\n## Regression Gate: PASS\n\n"

    assert_privacy_safe_payload(report)
    if args.json_out is not None:
        atomic_write_text(args.json_out, json.dumps(report, indent=2) + "\n")
    if args.md_out is not None:
        atomic_write_text(args.md_out, md)

    print(md)
    if gate_violations:
        print("Regression gate failed: " + "; ".join(gate_violations), file=sys.stderr)
        return 2
    return 0
