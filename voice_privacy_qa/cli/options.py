"""Shared Stage-1 option schema and validation for all CLI entry points."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from voice_privacy_qa.detectors import DETECTOR_REGISTRY
from voice_privacy_qa.models import ALL_ENTITIES, ALL_INCLUDING_EXTENDED_ENTITIES, MaskMode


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


def _validate_render_numeric_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate Stage-1 numeric options early, before any ASR work or output creation.

    ``batch`` calls this before creating its output directory so an invalid flag
    never leaves an empty directory behind.
    """
    # getattr defaults let the same validator cover `verify-final`, whose namespace
    # exposes only a subset of Stage-1 flags.
    def number(name: str, default: Any) -> float:
        value = getattr(args, name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            parser.error(f"--{name.replace('_', '-')} must be a finite number (got {value!r}).")
        value = float(value)
        if not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be a finite number (got {value!r}).")
        return value

    pad = number("pad", 0.18)
    pad_before = pad if getattr(args, "pad_before", None) is None else number("pad_before", pad)
    pad_after = pad if getattr(args, "pad_after", None) is None else number("pad_after", pad)
    max_gap = number("max_gap", 0.50)
    low_confidence = number("low_confidence", 0.70)
    beep_freq = number("beep_freq", 1000.0)

    # (label, value, lower bound, upper bound, lower bound is exclusive)
    checks = (
        ("pad", pad, 0.0, None, False),
        ("pad-before", pad_before, 0.0, None, False),
        ("pad-after", pad_after, 0.0, None, False),
        ("fade-ms", number("fade_ms", 0.0), 0.0, None, False),
        ("max-gap", max_gap, 0.0, None, False),
        ("review-join-gap", number("review_join_gap", max(1.20, max_gap)), max_gap, None, False),
        ("low-confidence", low_confidence, 0.0, 1.0, False),
        ("max-snap-ms", number("max_snap_ms", 120.0), 0.0, None, False),
        ("beep-freq", beep_freq, 0.0, None, True),
        ("beep-dbfs", number("beep_dbfs", -18.0), None, 0.0, False),
    )
    for label, value, lo, hi, exclusive in checks:
        below = lo is not None and (value <= lo if exclusive else value < lo)
        above = hi is not None and value > hi
        if below or above:
            if lo is not None and hi is not None:
                bound = f"between {lo:g} and {hi:g}"
            elif hi is not None:
                bound = f"<= {hi:g}"
            else:
                bound = f"{'>' if exclusive else '>='} {lo:g}"
            parser.error(f"--{label} must be a finite number {bound} (got {value!r}).")

    if getattr(args, "noise_dbfs", None) is not None:
        noise_dbfs = number("noise_dbfs", 0.0)
        if noise_dbfs > 0:
            parser.error(f"--noise-dbfs must be a finite number <= 0 (got {noise_dbfs!r}).")


def _redact_namespace(**overrides: Any) -> argparse.Namespace:
    """Single source of truth for Stage-1 options when invoked programmatically.

    ``batch`` and ``demo`` reuse this instead of hand-building argparse
    Namespaces, so a new Stage-1 flag cannot silently drift between paths.
    """
    defaults: dict[str, Any] = {
        "input_wav": None,
        "masked_wav": None,
        "words": None,
        "model_dir": None,
        "report": None,
        "entities": ALL_ENTITIES,
        "mask_mode": MaskMode.SILENCE,
        "pad": 0.18,
        "pad_before": None,
        "pad_after": None,
        "fade_ms": 0.0,
        "snap_to_silence": False,
        "max_snap_ms": 120.0,
        "beep_freq": 1000.0,
        "beep_dbfs": -18.0,
        "noise_dbfs": None,
        "max_gap": 0.50,
        "review_join_gap": 1.20,
        "low_confidence": 0.70,
        "no_landline": False,
        "no_hesitation_bridge": False,
        "no_asr_recovery": False,
        "audacity_labels": None,
        "review_html": None,
        "decisions_template": None,
        "device": "cpu",
        "compute_type": "int8",
        "no_vad": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)
