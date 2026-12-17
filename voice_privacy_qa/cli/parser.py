"""Argument parser and command dispatcher."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from voice_privacy_qa import __version__
from voice_privacy_qa.cli.batch import _run_batch, _run_demo
from voice_privacy_qa.cli.commands import (
    _run_audit_form, _run_audit_score, _run_corpus_check, _run_eval, _run_finalize,
    _run_inspect, _run_review_ui, _run_verify_final,
)
from voice_privacy_qa.cli.options import _add_redact_args, _parse_entities
from voice_privacy_qa.cli.stage1 import run_redact_stage
from voice_privacy_qa.corpus_preflight import ROLES, SPLITS
from voice_privacy_qa.models import ALL_ENTITIES, MaskMode

SUBCOMMANDS = frozenset(
    {"redact", "finalize", "review-ui", "inspect", "eval", "audit-form", "audit-score", "verify-final", "batch", "demo", "corpus-check"}
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-privacy-qa",
        description="Voice Privacy QA: offline-first Vietnamese audio PII redaction and QA toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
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
    p_eval.add_argument("--gate", action="store_true", help="Exit 2 if built-in synthetic metrics regress below the project gate.")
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

    p_verify = sub.add_parser(
        "verify-final",
        help="Re-transcribe a finalized WAV offline and report residual PII signals (zero-transcript).",
    )
    p_verify.add_argument("final_wav", type=Path, help="Finalized PCM16 WAV produced by finalize.")
    verify_src = p_verify.add_mutually_exclusive_group(required=True)
    verify_src.add_argument("--model-dir", type=Path, help="Local CTranslate2 Whisper directory for the ASR round trip.")
    verify_src.add_argument("--words", type=Path, help="Replay JSON of words transcribed from the final WAV (no model).")
    p_verify.add_argument("--audit", type=Path, default=None, help="Optional Stage-2 audit.json; verifies output_sha256 binding.")
    p_verify.add_argument("--entities", type=_parse_entities, default=ALL_ENTITIES, help="Detectors to re-run on the probe transcript.")
    p_verify.add_argument("--pad", type=float, default=0.18, help="Padding used for span reporting (seconds).")
    p_verify.add_argument("--max-gap", type=float, default=0.50, help="Max inter-word gap to join digits (seconds).")
    p_verify.add_argument("--low-confidence", type=float, default=0.70, help="Confidence threshold below which review is suggested.")
    p_verify.add_argument("--no-landline", action="store_true", help="Disable Vietnamese 02x landline detection.")
    p_verify.add_argument("--no-hesitation-bridge", action="store_true", help="Disable bridging across hesitation fillers.")
    p_verify.add_argument("--no-asr-recovery", action="store_true", help="Disable single-token ASR substitution recovery.")
    p_verify.add_argument("--language", default="vi", help="ASR language (default: vi).")
    p_verify.add_argument("--device", default="cpu", help="Local ASR device (default: cpu).")
    p_verify.add_argument("--compute-type", default="int8", help="Local ASR CTranslate2 compute type (default: int8).")
    p_verify.add_argument("--no-vad", action="store_true", help="Disable VAD filter in local faster-whisper.")
    p_verify.add_argument("--json-out", type=Path, default=None, help="Optional path for the privacy-safe probe report.")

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
    p_batch.add_argument("--pad-before", type=float, default=None, help="Pre-span padding override (seconds).")
    p_batch.add_argument("--pad-after", type=float, default=None, help="Post-span padding override (seconds).")
    p_batch.add_argument("--fade-ms", type=float, default=0.0)
    p_batch.add_argument("--snap-to-silence", action="store_true")
    p_batch.add_argument("--max-snap-ms", type=float, default=120.0)
    p_batch.add_argument("--beep-freq", type=float, default=1000.0)
    p_batch.add_argument("--beep-dbfs", type=float, default=-18.0)
    p_batch.add_argument("--noise-dbfs", type=float, default=None)
    p_batch.add_argument("--max-gap", type=float, default=0.50)
    p_batch.add_argument("--review-join-gap", type=float, default=1.20)
    p_batch.add_argument("--low-confidence", type=float, default=0.70)
    p_batch.add_argument("--no-landline", action="store_true")
    p_batch.add_argument("--no-hesitation-bridge", action="store_true")
    p_batch.add_argument("--no-asr-recovery", action="store_true")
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
    if raw_argv and raw_argv[0] not in SUBCOMMANDS and raw_argv[0] not in ("-h", "--help", "--version"):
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
    if args.command == "verify-final":
        return _run_verify_final(args, parser)
    if args.command == "batch":
        return _run_batch(args, parser)
    if args.command == "demo":
        return _run_demo(args, parser)
    return 1
