"""Directory batch processing and the fully synthetic demo workspace."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import wave
from typing import Any

from voice_privacy_qa.audio import read_pcm16_wav, write_pcm16_wav
from voice_privacy_qa.cli.options import _redact_namespace, _validate_render_numeric_options
from voice_privacy_qa.cli.stage1 import run_redact_stage
from voice_privacy_qa.models import ALL_ENTITIES, parse_words_json, validate_words
from voice_privacy_qa.privacy_guard import assert_privacy_safe_payload, atomic_write_text
from voice_privacy_qa.qa_eval import build_synthetic_corpus, synthesize_case_pcm16


def _run_batch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    in_dir: Path = args.input_dir
    out_dir: Path = args.output_dir
    if not in_dir.is_dir():
        parser.error(f"Input directory not found: {in_dir}")
    if in_dir.resolve() == out_dir.resolve():
        parser.error("Input and output directories must be distinct.")

    # Validate option values before any filesystem mutation so a bad flag never
    # creates an empty output directory.
    _validate_render_numeric_options(args, parser)

    wav_files = sorted(in_dir.glob("*.wav"))
    if not wav_files:
        parser.error(f"No .wav files found in {in_dir}")

    # Fail-closed pre-flight: validate every input before writing any output so a
    # bad file late in the batch can never leave earlier artifacts half-published.
    jobs: list[tuple[Path, Path | None]] = []
    for wav_path in wav_files:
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
                    f"(expected {candidate_a.name} or {candidate_b.name}, or pass --model-dir). "
                    "No output was written."
                )
        try:
            wav = read_pcm16_wav(wav_path)
        except (OSError, ValueError, wave.Error) as exc:
            parser.error(f"Unreadable PCM16 WAV {wav_path.name}: {exc}. No output was written.")
        if words_path is not None:
            try:
                words = parse_words_json(words_path.read_text(encoding="utf-8"))
                validate_words(words, duration=wav.duration)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                parser.error(
                    f"Invalid words sidecar for {wav_path.name}: {exc}. No output was written."
                )
        jobs.append((wav_path, words_path))

    out_dir.mkdir(parents=True, exist_ok=True)
    file_summaries: list[dict[str, Any]] = []

    for wav_path, words_path in jobs:
        stem = wav_path.stem
        sub_args = _redact_namespace(
            input_wav=wav_path,
            masked_wav=out_dir / f"{stem}.preview.wav",
            words=words_path,
            model_dir=args.model_dir,
            report=out_dir / f"{stem}.review.json",
            entities=args.entities,
            mask_mode=args.mask_mode,
            pad=args.pad,
            pad_before=args.pad_before,
            pad_after=args.pad_after,
            fade_ms=args.fade_ms,
            snap_to_silence=args.snap_to_silence,
            max_snap_ms=args.max_snap_ms,
            beep_freq=args.beep_freq,
            beep_dbfs=args.beep_dbfs,
            noise_dbfs=args.noise_dbfs,
            max_gap=args.max_gap,
            review_join_gap=max(args.max_gap, args.review_join_gap),
            low_confidence=args.low_confidence,
            no_landline=args.no_landline,
            no_hesitation_bridge=args.no_hesitation_bridge,
            no_asr_recovery=args.no_asr_recovery,
            audacity_labels=(out_dir / f"{stem}.labels.txt") if args.audacity_labels else None,
            review_html=(out_dir / f"{stem}.review.html") if args.review_html else None,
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

    sub_args = _redact_namespace(
        input_wav=input_wav,
        masked_wav=preview_wav,
        words=words_json,
        report=review_json,
        entities=ALL_ENTITIES,
        mask_mode=args.mask_mode,
        fade_ms=10.0,
        audacity_labels=labels_txt,
        review_html=review_html,
        decisions_template=decisions_tpl,
    )
    run_redact_stage(sub_args, parser)
    print(f"Synthetic demo generated in: {out_dir}")
    print(f"  - Open offline reviewer: {review_html}")
    print(f"  - Load preview WAV:      {preview_wav}")
    return 0
