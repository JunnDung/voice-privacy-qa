"""Reproducible micro-benchmark for the audio masking/verification pipeline.

Usage:
    python examples/audio_benchmark.py [--seconds 30] [--rate 16000] [--json-out bench.json]

Everything is synthesized in memory (no recordings are read). Reports wall time
and real-time factor (audio seconds per wall second) for each DSP stage.
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_privacy_qa.audio import analyze_audio_masking, inspect_wav, mask_pcm16  # noqa: E402
from voice_privacy_qa.models import MaskMode  # noqa: E402


def _best_ms(fn, runs: int) -> tuple[float, object]:
    best = float("inf")
    out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0, out


def run(seconds: float = 30.0, rate: int = 16000, runs: int = 3) -> dict:
    nframes = int(rate * seconds)
    samples = array("h", (int(round(8000 * math.sin(2.0 * math.pi * 317.0 * i / rate))) for i in range(nframes)))
    raw = samples.tobytes()
    findings = [{"start": 1.0 + k * 2.5, "end": 1.6 + k * 2.5, "action": "mask"} for k in range(10)]
    rows: list[dict] = []

    def record(label: str, ms: float) -> None:
        rows.append({
            "stage": label,
            "wall_ms": round(ms, 2),
            "realtime_x": round(seconds / (ms / 1000.0), 1),
        })

    for mode in (MaskMode.SILENCE, MaskMode.BEEP, MaskMode.COMFORT_NOISE):
        ms, _ = _best_ms(
            lambda m=mode: mask_pcm16(raw, rate, 1, findings, pad=0.18, mode=m, fade_ms=10.0), runs
        )
        record(f"mask_{mode.value}_fade10ms", ms)

    ms, _ = _best_ms(
        lambda: mask_pcm16(raw, rate, 1, findings, pad=0.0, mode=MaskMode.SILENCE, snap_to_silence=True), runs
    )
    record("mask_silence_snap_to_silence", ms)

    masked, ranges = mask_pcm16(raw, rate, 1, findings, pad=0.18, mode=MaskMode.BEEP, fade_ms=10.0)
    ms, _ = _best_ms(
        lambda: analyze_audio_masking(raw, masked, rate, 1, ranges, mask_mode=MaskMode.BEEP), runs
    )
    record("analyze_audio_masking_beep", ms)

    with tempfile.TemporaryDirectory() as d:
        wav_path = Path(d) / "bench.wav"
        with wave.open(str(wav_path), "wb") as w:
            w.setparams((1, 2, rate, nframes, "NONE", "not compressed"))
            w.writeframes(raw)
        ms, _ = _best_ms(lambda: inspect_wav(wav_path), runs)
        record("inspect_wav", ms)

    return {"seconds": seconds, "rate_hz": rate, "runs": runs, "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--rate", type=int, default=16000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    report = run(seconds=args.seconds, rate=args.rate, runs=args.runs)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
