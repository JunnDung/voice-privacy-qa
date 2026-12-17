"""Audio-level metric helpers: interval math, tone synthesis and peak-window RMS."""

from __future__ import annotations

from array import array
import math
import random
import sys
from typing import Sequence

from voice_privacy_qa.qa_eval.models import EvalCase


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned = sorted((max(0.0, a), max(0.0, b)) for a, b in intervals if b > a)
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _overlap_duration(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _total_overlap(span: tuple[float, float], intervals: Sequence[tuple[float, float]]) -> float:
    return sum(_overlap_duration(span, iv) for iv in intervals)


def synthesize_case_pcm16(case: EvalCase, rate: int = 8000) -> bytes:
    """Generate a synthetic PCM16 mono track with speech-band tones during words."""
    total_frames = max(1, int(math.ceil(case.duration * rate)))
    rng = random.Random(case.case_id)
    samples = array("h", [0] * total_frames)

    # Low background room floor (~ -50 dBFS)
    for i in range(total_frames):
        samples[i] = int(round(rng.gauss(0.0, 90.0)))

    # Add distinct speech-band tone bursts over each word interval
    for idx, w in enumerate(case.words):
        lo = max(0, min(total_frames, int(math.floor(w.start * rate))))
        hi = max(lo, min(total_frames, int(math.ceil(w.end * rate))))
        freq = 260.0 + (idx % 7) * 55.0
        for i in range(lo, hi):
            tone = 5200.0 * math.sin(2.0 * math.pi * freq * i / rate)
            samples[i] = max(-32768, min(32767, samples[i] + int(round(tone))))

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _peak_window_rms(arr: array, lo: int, hi: int, win: int) -> float:
    """Compute peak short-window RMS inside [lo, hi) so a single leaked syllable isn't diluted."""
    if hi <= lo:
        return 0.0
    step = max(1, win // 2)
    peak = 0.0
    pos = lo
    while pos < hi:
        end = min(hi, pos + win)
        if end - pos >= max(1, win // 3):
            rms = math.sqrt(sum(s * s for s in arr[pos:end]) / (end - pos))
            if rms > peak:
                peak = rms
        if end == hi:
            break
        pos += step
    return peak
