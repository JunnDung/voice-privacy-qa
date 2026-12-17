"""PCM 16-bit destructive audio redaction and acoustic verification (stdlib only).

Core privacy invariant:
Every masking mode (silence, beep, comfort_noise) COMPLETELY REPLACES all
channels inside the masked frame interval. Original speech samples are NEVER
mixed or overlaid with a tone or noise.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any, Mapping, Sequence
import wave

from voice_privacy_qa.models import Finding, MaskMode, ReviewDecision
from voice_privacy_qa.privacy_guard import atomic_write_bytes

PCM16_MAX = 32767
PCM16_MIN = -32768

# C-speed dot product (Python 3.12+); Python 3.10/3.11 fall back to a generator loop.
_SUMPROD = getattr(math, "sumprod", None)


def _finite_option(name: str, value: Any) -> float:
    """Reject NaN/inf and non-numeric tuning values at the audio boundary."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r}).")
    return float(value)


def _validate_render_options(
    *, beep_freq_hz: float, beep_dbfs: float, noise_dbfs: float | None, fade_ms: float,
) -> None:
    if _finite_option("beep_freq_hz", beep_freq_hz) <= 0:
        raise ValueError("beep_freq_hz must be > 0")
    if _finite_option("beep_dbfs", beep_dbfs) > 0:
        raise ValueError("beep_dbfs must be <= 0")
    if noise_dbfs is not None and _finite_option("noise_dbfs", noise_dbfs) > 0:
        raise ValueError("noise_dbfs must be <= 0")
    if _finite_option("fade_ms", fade_ms) < 0:
        raise ValueError("fade_ms must be >= 0")


def _sum_squares(seq: array) -> float:
    if _SUMPROD is not None:
        return float(_SUMPROD(seq, seq))
    return float(sum(s * s for s in seq))


def _dot(x: array, y: array) -> float:
    if _SUMPROD is not None:
        return float(_SUMPROD(x, y))
    return float(sum(a * b for a, b in zip(x, y)))


def _write_channel_buffer(
    samples: array, channels: int, lo: int, hi: int, ch: int, buf: array
) -> None:
    """Write one pre-computed mono channel buffer into interleaved PCM16 samples."""
    if channels == 1:
        samples[lo:hi] = buf
    else:
        samples[lo * channels + ch : hi * channels : channels] = buf


@dataclass(frozen=True)
class WavAudio:
    """In-memory uncompressed PCM 16-bit WAV audio."""

    raw: bytes
    framerate: int
    nchannels: int
    nframes: int
    sha256: str

    @property
    def duration(self) -> float:
        return self.nframes / self.framerate if self.framerate > 0 else 0.0


@dataclass(frozen=True)
class MaskSpan:
    """Concrete sample-frame range [lo, hi) with its replacement mode."""

    lo: int
    hi: int
    mode: MaskMode


@dataclass(frozen=True)
class BoundaryWarning:
    """Privacy-safe acoustic warning when speech energy sits right at a mask edge."""

    range_index: int
    edge: str  # "before" or "after"
    time_sec: float
    edge_rms_dbfs: float
    floor_rms_dbfs: float
    code: str = "high_boundary_speech_energy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "range_index": self.range_index,
            "edge": self.edge,
            "time_sec": round(self.time_sec, 4),
            "edge_rms_dbfs": round(self.edge_rms_dbfs, 2),
            "floor_rms_dbfs": round(self.floor_rms_dbfs, 2),
            "code": self.code,
        }


@dataclass(frozen=True)
class AudioVerification:
    """Post-masking acoustic verification metrics (zero transcript/PII)."""

    duration_sec: float
    masked_sec: float
    masked_ratio: float
    masked_span_count: int
    mask_mode: str
    silence_zero_verified: bool | None
    max_abs_correlation_in_mask: float | None
    estimated_noise_floor_dbfs: float
    boundary_warnings: tuple[BoundaryWarning, ...]
    max_boundary_jump_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": round(self.duration_sec, 4),
            "masked_sec": round(self.masked_sec, 4),
            "masked_ratio": round(self.masked_ratio, 6),
            "masked_span_count": self.masked_span_count,
            "mask_mode": self.mask_mode,
            "silence_zero_verified": self.silence_zero_verified,
            "max_abs_correlation_in_mask": (
                None
                if self.max_abs_correlation_in_mask is None
                else round(self.max_abs_correlation_in_mask, 6)
            ),
            "estimated_noise_floor_dbfs": round(self.estimated_noise_floor_dbfs, 2),
            "max_boundary_jump_ratio": round(self.max_boundary_jump_ratio, 6),
            "boundary_warning_count": len(self.boundary_warnings),
            "boundary_warnings": [w.to_dict() for w in self.boundary_warnings],
        }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def read_pcm16_wav(path: Path) -> WavAudio:
    """Read and strictly validate an uncompressed PCM 16-bit WAV file.

    Raises ValueError for malformed or truncated files so every caller can
    fail closed with one clean error type.
    """
    file_bytes = path.read_bytes()
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as reader:
            params = reader.getparams()
            if params.sampwidth != 2 or params.comptype != "NONE":
                raise ValueError("Use an uncompressed PCM 16-bit WAV.")
            if params.framerate <= 0 or params.nchannels <= 0:
                raise ValueError("WAV header has invalid sample rate or channel count.")
            raw = reader.readframes(params.nframes)
    except ValueError:
        raise
    except (wave.Error, EOFError, struct.error) as exc:
        raise ValueError(f"Invalid or truncated WAV file: {exc}") from exc

    expected_bytes = params.nframes * params.nchannels * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Truncated WAV PCM payload: expected {expected_bytes} bytes, got {len(raw)}."
        )
    return WavAudio(
        raw=raw,
        framerate=params.framerate,
        nchannels=params.nchannels,
        nframes=params.nframes,
        sha256=sha256_bytes(file_bytes),
    )


def encode_pcm16_wav(raw: bytes, framerate: int, nchannels: int) -> bytes:
    """Encode whole PCM16 frames as a WAV without opening a destination."""
    if nchannels <= 0 or framerate <= 0:
        raise ValueError("framerate and nchannels must be positive.")
    if len(raw) % (nchannels * 2) != 0:
        raise ValueError("Raw PCM16 buffer length is not aligned to whole frames.")

    nframes = len(raw) // (nchannels * 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((nchannels, 2, framerate, nframes, "NONE", "not compressed"))
        out.writeframes(raw)
    return buf.getvalue()


def write_pcm16_wav(path: Path, raw: bytes, framerate: int, nchannels: int) -> str:
    """Atomically write an uncompressed PCM 16-bit WAV and return its SHA-256."""
    wav_bytes = encode_pcm16_wav(raw, framerate, nchannels)
    atomic_write_bytes(path, wav_bytes)
    return sha256_bytes(wav_bytes)


def _pcm16_to_array(raw: bytes) -> array:
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _array_to_pcm16(samples: array) -> bytes:
    if sys.byteorder != "little":
        out = array("h", samples)
        out.byteswap()
        return out.tobytes()
    return samples.tobytes()


def _rms_to_dbfs(rms: float) -> float:
    if rms <= 1e-9:
        return -96.0
    return max(-96.0, 20.0 * math.log10(rms / PCM16_MAX))


def _dbfs_to_amp(dbfs: float) -> float:
    return PCM16_MAX * (10.0 ** (dbfs / 20.0))


def _chunk_rms_mono(samples: array, channels: int, lo_frame: int, hi_frame: int) -> float:
    count = hi_frame - lo_frame
    if count <= 0:
        return 0.0
    lo_s = lo_frame * channels
    hi_s = hi_frame * channels
    total = _sum_squares(samples[lo_s:hi_s])
    return math.sqrt(total / (count * channels))


def _estimate_noise_floor_rms(
    samples: array,
    rate: int,
    channels: int,
    excluded_ranges: Sequence[tuple[int, int]] = (),
) -> float:
    """Estimate background noise floor RMS using the 15th percentile of 40ms frames."""
    total_frames = len(samples) // channels
    if total_frames == 0:
        return 0.0
    step = max(1, int(rate * 0.04))
    rms_values: list[float] = []
    for lo in range(0, total_frames, step):
        hi = min(total_frames, lo + step)
        if any(lo < r_hi and r_lo < hi for r_lo, r_hi in excluded_ranges):
            continue
        rms_values.append(_chunk_rms_mono(samples, channels, lo, hi))
    if not rms_values:
        return 0.0
    rms_values.sort()
    idx = min(len(rms_values) - 1, int(len(rms_values) * 0.15))
    return rms_values[idx]


def _extract_mask_spans(
    total_frames: int,
    rate: int,
    findings: Sequence[Finding | ReviewDecision | Mapping[str, Any]],
    *,
    default_pad_before: float,
    default_pad_after: float,
    default_mode: MaskMode,
) -> list[MaskSpan]:
    raw_spans: list[MaskSpan] = []

    for item in findings:
        if isinstance(item, Finding):
            if not item.action.startswith("mask"):
                continue
            start, end = item.start, item.end
            pb, pa = default_pad_before, default_pad_after
            mode = default_mode
        elif isinstance(item, ReviewDecision):
            if item.decision != "mask":
                continue
            start, end = item.start, item.end
            pb = default_pad_before if item.pad_before is None else item.pad_before
            pa = default_pad_after if item.pad_after is None else item.pad_after
            mode = default_mode if item.mask_mode is None else MaskMode.parse(item.mask_mode)
        else:
            action = str(item.get("action", item.get("decision", "")))
            if not action.startswith("mask"):
                continue
            start = float(item["start"])
            end = float(item["end"])
            pb = float(item.get("pad_before", default_pad_before))
            pa = float(item.get("pad_after", default_pad_after))
            raw_mode = item.get("mask_mode")
            mode = default_mode if raw_mode is None else MaskMode.parse(str(raw_mode))

        lo = max(0, min(total_frames, math.floor((start - pb) * rate)))
        hi = max(lo, min(total_frames, math.ceil((end + pa) * rate)))
        if hi > lo:
            raw_spans.append(MaskSpan(lo=lo, hi=hi, mode=mode))

    if not raw_spans:
        return []
    return _merge_mask_spans(raw_spans, default_mode)


def _fill_beep(
    samples: array,
    channels: int,
    rate: int,
    lo: int,
    hi: int,
    freq_hz: float,
    dbfs: float,
) -> None:
    """Overwrite [lo, hi) with an anti-click-ramped beep (computed once per span)."""
    amp = min(float(PCM16_MAX), _dbfs_to_amp(dbfs))
    length = hi - lo
    ramp = max(1, int(rate * 0.005))  # 5ms internal anti-click ramp
    effective_ramp = min(ramp, length // 2)
    two_pi_f_over_r = 2.0 * math.pi * freq_hz / rate
    sin = math.sin
    cos = math.cos
    pi = math.pi
    mono = array("h", bytes(length * 2))
    for i in range(length):
        val = amp * sin(two_pi_f_over_r * i)
        if effective_ramp > 0:
            if i < effective_ramp:
                val *= 0.5 * (1.0 - cos(pi * (i + 0.5) / effective_ramp))
            elif i >= length - effective_ramp:
                dist_end = length - 1 - i
                val *= 0.5 * (1.0 - cos(pi * (dist_end + 0.5) / effective_ramp))
        sample_int = int(round(val))
        if sample_int > PCM16_MAX:
            sample_int = PCM16_MAX
        elif sample_int < PCM16_MIN:
            sample_int = PCM16_MIN
        mono[i] = sample_int
    for ch in range(channels):
        _write_channel_buffer(samples, channels, lo, hi, ch, mono)


def _fill_comfort_noise(
    samples: array,
    channels: int,
    rate: int,
    lo: int,
    hi: int,
    target_rms: float,
    seed: int,
) -> None:
    """Synthesize smooth room-tone comfort noise replacing original audio completely."""
    rng = random.Random(seed)
    gauss = rng.gauss
    length = hi - lo
    ramp = max(1, int(rate * 0.006))
    effective_ramp = min(ramp, length // 2)
    # Gentle 1-pole low-pass gives natural room-tone texture rather than harsh hiss.
    # For alpha=0.35, output std is ~ sqrt(alpha/(2-alpha)) * input_std ≈ 0.460 * input_std.
    alpha = 0.35
    scale = target_rms / math.sqrt(alpha / (2.0 - alpha))
    # Draw in the original sample-major / channel-minor order so the deterministic
    # output stays byte-identical to the reference implementation.
    draws = [gauss(0.0, scale) for _ in range(length * channels)]
    one_minus = 1.0 - alpha
    cos = math.cos
    pi = math.pi
    for ch in range(channels):
        white = draws[ch::channels]
        state = 0.0
        buf = array("h", bytes(length * 2))
        for i in range(length):
            state = alpha * white[i] + one_minus * state
            val = state
            if effective_ramp > 0:
                if i < effective_ramp:
                    val *= 0.5 * (1.0 - cos(pi * (i + 0.5) / effective_ramp))
                elif i >= length - effective_ramp:
                    dist_end = length - 1 - i
                    val *= 0.5 * (1.0 - cos(pi * (dist_end + 0.5) / effective_ramp))
            sample_int = int(round(val))
            if sample_int > PCM16_MAX:
                sample_int = PCM16_MAX
            elif sample_int < PCM16_MIN:
                sample_int = PCM16_MIN
            buf[i] = sample_int
        _write_channel_buffer(samples, channels, lo, hi, ch, buf)


def _merge_mask_spans(spans: list[MaskSpan], default_mode: MaskMode) -> list[MaskSpan]:
    """Merge overlapping/adjacent spans; mixed-mode merges fall back to default_mode."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.lo, s.hi))
    merged: list[MaskSpan] = [ordered[0]]
    for span in ordered[1:]:
        prev = merged[-1]
        if span.lo <= prev.hi:
            chosen_mode = prev.mode if prev.mode == span.mode else default_mode
            merged[-1] = MaskSpan(lo=prev.lo, hi=max(prev.hi, span.hi), mode=chosen_mode)
        else:
            merged.append(span)
    return merged


def _snap_spans_to_silence(
    samples: array,
    rate: int,
    channels: int,
    spans: list[MaskSpan],
    *,
    max_snap_ms: float,
) -> list[MaskSpan]:
    """Expand mask edges outward to a local silence valley if active speech straddles a cut.

    Strictly privacy-monotonic: never shrinks any masked span. Scans outward in
    15ms steps, preserving the identity of each review span.
    The expansion never exceeds `max_snap_ms` on each side.
    """
    if not spans or max_snap_ms <= 0.0:
        return spans

    total_frames = len(samples) // channels
    excluded = [(s.lo, s.hi) for s in spans]
    floor_rms = _estimate_noise_floor_rms(samples, rate, channels, excluded_ranges=excluded)
    quiet_threshold = max(floor_rms * 2.2, 220.0)
    step = max(1, int(round(rate * 0.015)))
    max_frames = int(round(rate * (max_snap_ms / 1000.0)))

    expanded: list[MaskSpan] = []
    for span in spans:
        lo = span.lo
        hi = span.hi

        # Expand leftward while speech energy right before lo stays above quiet floor
        lo_limit = max(0, lo - max_frames)
        while lo > lo_limit:
            win_lo = max(lo_limit, lo - step)
            if _chunk_rms_mono(samples, channels, win_lo, lo) <= quiet_threshold:
                break
            lo = win_lo

        # Expand rightward while speech energy right after hi stays above quiet floor
        hi_limit = min(total_frames, hi + max_frames)
        while hi < hi_limit:
            win_hi = min(hi_limit, hi + step)
            if _chunk_rms_mono(samples, channels, hi, win_hi) <= quiet_threshold:
                break
            hi = win_hi

        expanded.append(MaskSpan(lo=lo, hi=hi, mode=span.mode))

    return expanded


def plan_review_spans(
    wav: WavAudio, findings: Sequence[Finding], *,
    pad_before: float, pad_after: float, mode: MaskMode,
    snap_to_silence: bool, max_snap_ms: float,
) -> list[MaskSpan]:
    """Plan one reviewable integer frame interval for each detected finding."""
    spans: list[MaskSpan] = []
    for item in findings:
        lo = max(0, min(wav.nframes, math.floor((item.start - pad_before) * wav.framerate)))
        hi = max(lo, min(wav.nframes, math.ceil((item.end + pad_after) * wav.framerate)))
        if lo == hi:
            # A point finding still needs a reviewable region, including at EOF.
            if not wav.nframes:
                raise ValueError("Cannot review a sensitive span in a WAV with no frames.")
            lo = min(lo, wav.nframes - 1)
            hi = lo + 1
        spans.append(MaskSpan(lo, hi, mode))
    if snap_to_silence and spans:
        spans = _snap_spans_to_silence(
            _pcm16_to_array(wav.raw), wav.framerate, wav.nchannels, spans,
            max_snap_ms=max_snap_ms,
        )
    return spans


def mask_pcm16(
    raw: bytes,
    rate: int,
    channels: int,
    findings: Sequence[Finding | ReviewDecision | Mapping[str, Any]],
    pad: float = 0.18,
    *,
    pad_before: float | None = None,
    pad_after: float | None = None,
    mode: MaskMode | str = MaskMode.SILENCE,
    beep_freq_hz: float = 1000.0,
    beep_dbfs: float = -18.0,
    noise_dbfs: float | None = None,
    fade_ms: float = 0.0,
    snap_to_silence: bool = False,
    max_snap_ms: float = 120.0,
    noise_seed: int = 202601,
) -> tuple[bytes, list[tuple[int, int]]]:
    """Replace whole frames (all channels) with silence, beep, or comfort noise.

    Never mixes replacement audio over original speech. Every sample inside each
    returned (lo, hi) frame interval is 100% overwritten.
    """
    if channels <= 0 or rate <= 0:
        raise ValueError("rate and channels must be positive.")
    frame_bytes = channels * 2
    if len(raw) % frame_bytes != 0:
        raise ValueError("PCM16 buffer length must be a multiple of channels * 2.")
    pb = pad if pad_before is None else pad_before
    pa = pad if pad_after is None else pad_after
    for name, value in (("pad", pad), ("pad_before", pb), ("pad_after", pa), ("max_snap_ms", max_snap_ms)):
        if _finite_option(name, value) < 0:
            raise ValueError(f"{name} must be >= 0")
    _validate_render_options(
        beep_freq_hz=beep_freq_hz, beep_dbfs=beep_dbfs, noise_dbfs=noise_dbfs, fade_ms=fade_ms,
    )

    mask_mode = mode if isinstance(mode, MaskMode) else MaskMode.parse(mode)
    pb = pad if pad_before is None else pad_before
    pa = pad if pad_after is None else pad_after
    total_frames = len(raw) // frame_bytes

    spans = _extract_mask_spans(
        total_frames,
        rate,
        findings,
        default_pad_before=pb,
        default_pad_after=pa,
        default_mode=mask_mode,
    )
    if snap_to_silence and spans:
        spans = _snap_spans_to_silence(
            _pcm16_to_array(raw), rate, channels, spans, max_snap_ms=max_snap_ms,
        )
    return render_frame_mask(
        raw, rate, channels, spans, default_mode=mask_mode,
        beep_freq_hz=beep_freq_hz, beep_dbfs=beep_dbfs, noise_dbfs=noise_dbfs,
        fade_ms=fade_ms, noise_seed=noise_seed,
    )


def render_frame_mask(
    raw: bytes, rate: int, channels: int, spans: Sequence[MaskSpan], *,
    default_mode: MaskMode, beep_freq_hz: float = 1000.0, beep_dbfs: float = -18.0,
    noise_dbfs: float | None = None, fade_ms: float = 0.0, noise_seed: int = 202601,
) -> tuple[bytes, list[tuple[int, int]]]:
    """Render exactly the supplied frame intervals; no timestamp rounding or padding."""
    if channels <= 0 or rate <= 0 or len(raw) % (channels * 2):
        raise ValueError("Invalid PCM16 frame layout.")
    _validate_render_options(
        beep_freq_hz=beep_freq_hz, beep_dbfs=beep_dbfs, noise_dbfs=noise_dbfs, fade_ms=fade_ms,
    )
    total_frames = len(raw) // (channels * 2)
    if any(
        type(s.lo) is not int or type(s.hi) is not int or not 0 <= s.lo < s.hi <= total_frames
        for s in spans
    ):
        raise ValueError("Mask frame interval is empty or outside the source WAV.")
    merged = _merge_mask_spans(list(spans), default_mode)
    ranges = [(s.lo, s.hi) for s in merged]
    if not merged:
        return raw, ranges
    if all(s.mode == MaskMode.SILENCE for s in merged) and fade_ms <= 0.0:
        frame_bytes = channels * 2
        buf = bytearray(raw)
        for lo, hi in ranges:
            a, b = lo * frame_bytes, hi * frame_bytes
            buf[a:b] = b"\0" * (b - a)
        return bytes(buf), ranges

    spans = merged
    samples = _pcm16_to_array(raw)
    # Estimate comfort noise target RMS once from unmasked regions if needed
    comfort_rms: float | None = None
    if any(s.mode == MaskMode.COMFORT_NOISE for s in spans):
        if noise_dbfs is not None:
            comfort_rms = _dbfs_to_amp(noise_dbfs)
        else:
            floor_rms = _estimate_noise_floor_rms(samples, rate, channels, excluded_ranges=ranges)
            min_rms = _dbfs_to_amp(-52.0)
            max_rms = _dbfs_to_amp(-36.0)
            comfort_rms = max(min_rms, min(max_rms, floor_rms if floor_rms > 0 else _dbfs_to_amp(-46.0)))

    # Optional micro-fade OUTSIDE [lo, hi] to prevent hard splicing clicks while keeping
    # [lo, hi] 100% destructively replaced.
    fade_frames = int(round(rate * (fade_ms / 1000.0))) if fade_ms > 0.0 else 0
    if fade_frames > 0:
        for idx, s in enumerate(spans):
            prev_hi = spans[idx - 1].hi if idx > 0 else 0
            next_lo = spans[idx + 1].lo if idx + 1 < len(spans) else total_frames

            # Fade-out leading into s.lo
            lead_lo = max(prev_hi, s.lo - fade_frames)
            lead_len = s.lo - lead_lo
            if lead_len > 0:
                for i in range(lead_len):
                    gain = 0.5 * (1.0 + math.cos(math.pi * (i + 1) / (lead_len + 1)))
                    base = (lead_lo + i) * channels
                    for ch in range(channels):
                        samples[base + ch] = int(round(samples[base + ch] * gain))

            # Fade-in coming out of s.hi
            trail_hi = min(next_lo, s.hi + fade_frames)
            trail_len = trail_hi - s.hi
            if trail_len > 0:
                for i in range(trail_len):
                    gain = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (trail_len + 1)))
                    base = (s.hi + i) * channels
                    for ch in range(channels):
                        samples[base + ch] = int(round(samples[base + ch] * gain))

    # Destructively overwrite every single sample in each [lo, hi) span
    for idx, s in enumerate(spans):
        if s.mode == MaskMode.SILENCE:
            start_s = s.lo * channels
            end_s = s.hi * channels
            samples[start_s:end_s] = array("h", bytes((end_s - start_s) * 2))
        elif s.mode == MaskMode.BEEP:
            _fill_beep(samples, channels, rate, s.lo, s.hi, beep_freq_hz, beep_dbfs)
        elif s.mode == MaskMode.COMFORT_NOISE:
            assert comfort_rms is not None
            _fill_comfort_noise(
                samples, channels, rate, s.lo, s.hi, comfort_rms, seed=noise_seed + idx * 997
            )

    return _array_to_pcm16(samples), ranges


def _abs_pearson_corr(orig: array, masked: array, start_s: int, end_s: int) -> float | None:
    n = end_s - start_s
    if n < 2:
        return None
    xs = orig[start_s:end_s]
    ys = masked[start_s:end_s]
    sum_x = sum(xs)
    sum_y = sum(ys)
    num = _dot(xs, ys) - (sum_x * sum_y) / n
    den_x = _sum_squares(xs) - (sum_x * sum_x) / n
    den_y = _sum_squares(ys) - (sum_y * sum_y) / n
    if den_x <= 1e-9 or den_y <= 1e-9:
        return 0.0
    return abs(num / math.sqrt(den_x * den_y))


def analyze_audio_masking(
    original_raw: bytes,
    masked_raw: bytes,
    rate: int,
    channels: int,
    ranges: Sequence[tuple[int, int]],
    *,
    mask_mode: MaskMode | str = MaskMode.SILENCE,
    boundary_window_ms: float = 60.0,
) -> AudioVerification:
    """Verify destructive masking and detect potential boundary speech leakage."""
    mode = mask_mode if mask_mode == "mixed" or isinstance(mask_mode, MaskMode) else MaskMode.parse(mask_mode)
    frame_bytes = channels * 2
    total_frames = len(original_raw) // frame_bytes
    duration = total_frames / rate if rate > 0 else 0.0

    orig_samples = _pcm16_to_array(original_raw)
    masked_samples = _pcm16_to_array(masked_raw)

    masked_frames = sum(max(0, hi - lo) for lo, hi in ranges)
    masked_sec = masked_frames / rate if rate > 0 else 0.0
    masked_ratio = (masked_frames / total_frames) if total_frames > 0 else 0.0

    # 1. Verify destructive masking inside every masked range
    silence_zero_verified: bool | None = True if mode == MaskMode.SILENCE else None
    max_corr: float | None = None

    for lo, hi in ranges:
        if hi <= lo:
            continue
        start_s = lo * channels
        end_s = hi * channels
        if mode == MaskMode.SILENCE:
            if masked_raw[start_s * 2 : end_s * 2].strip(b"\x00"):
                silence_zero_verified = False
        else:
            corr = _abs_pearson_corr(orig_samples, masked_samples, start_s, end_s)
            if corr is not None:
                max_corr = corr if max_corr is None else max(max_corr, corr)

    # 2. Boundary speech energy check (flags potential forced-alignment drift!)
    floor_rms = _estimate_noise_floor_rms(orig_samples, rate, channels, excluded_ranges=ranges)
    floor_dbfs = _rms_to_dbfs(floor_rms)
    edge_threshold = max(floor_rms * 3.0, 260.0)
    win_frames = max(1, int(round(rate * (boundary_window_ms / 1000.0))))

    warnings: list[BoundaryWarning] = []
    for idx, (lo, hi) in enumerate(ranges):
        # Strip immediately BEFORE lo
        b_lo = max(0, lo - win_frames)
        if lo - b_lo >= max(1, win_frames // 3):
            rms = _chunk_rms_mono(masked_samples, channels, b_lo, lo)
            if rms > edge_threshold:
                warnings.append(
                    BoundaryWarning(
                        range_index=idx,
                        edge="before",
                        time_sec=lo / rate,
                        edge_rms_dbfs=_rms_to_dbfs(rms),
                        floor_rms_dbfs=floor_dbfs,
                    )
                )
        # Strip immediately AFTER hi
        a_hi = min(total_frames, hi + win_frames)
        if a_hi - hi >= max(1, win_frames // 3):
            rms = _chunk_rms_mono(masked_samples, channels, hi, a_hi)
            if rms > edge_threshold:
                warnings.append(
                    BoundaryWarning(
                        range_index=idx,
                        edge="after",
                        time_sec=hi / rate,
                        edge_rms_dbfs=_rms_to_dbfs(rms),
                        floor_rms_dbfs=floor_dbfs,
                    )
                )

    # 3. Measure peak single-sample discontinuity right across each mask boundary (click proxy)
    max_jump = 0
    for lo, hi in ranges:
        if 0 < lo < total_frames:
            for ch in range(channels):
                jump = abs(masked_samples[lo * channels + ch] - masked_samples[(lo - 1) * channels + ch])
                if jump > max_jump:
                    max_jump = jump
        if 0 < hi < total_frames:
            for ch in range(channels):
                jump = abs(masked_samples[hi * channels + ch] - masked_samples[(hi - 1) * channels + ch])
                if jump > max_jump:
                    max_jump = jump

    return AudioVerification(
        duration_sec=duration,
        masked_sec=masked_sec,
        masked_ratio=masked_ratio,
        masked_span_count=len(ranges),
        mask_mode=mode.value if isinstance(mode, MaskMode) else mode,
        silence_zero_verified=silence_zero_verified,
        max_abs_correlation_in_mask=max_corr,
        estimated_noise_floor_dbfs=floor_dbfs,
        boundary_warnings=tuple(warnings),
        max_boundary_jump_ratio=max_jump / float(PCM16_MAX),
    )


_AUDIO_CHUNK_IDS = frozenset({"fmt", "data"})
_RIFF_MAX_CHUNKS = 64


def _riff_chunk_ids(file_bytes: bytes) -> list[str]:
    """Return printable RIFF chunk IDs in file order (never chunk contents).

    Only 4-byte identifiers are reported, so tags such as LIST/INFO or bext are
    surfaced without copying any metadata text into privacy-safe reports.
    """
    if len(file_bytes) < 12 or file_bytes[:4] != b"RIFF" or file_bytes[8:12] != b"WAVE":
        return []
    ids: list[str] = []
    pos = 12
    total = len(file_bytes)
    while pos + 8 <= total and len(ids) < _RIFF_MAX_CHUNKS:
        raw_id = file_bytes[pos : pos + 4]
        size = int.from_bytes(file_bytes[pos + 4 : pos + 8], "little")
        label = "".join(chr(b) if 32 <= b < 127 else "?" for b in raw_id).strip()
        if label and label not in ids:
            ids.append(label)
        if size <= 0:
            break
        pos += 8 + size + (size & 1)
    return ids


def _chunk_metadata_fields(chunk_ids: Sequence[str]) -> dict[str, Any]:
    metadata_ids = [cid for cid in chunk_ids if cid.lower() not in _AUDIO_CHUNK_IDS]
    fields: dict[str, Any] = {
        "chunk_ids": list(chunk_ids),
        "metadata_chunk_ids": metadata_ids,
        "has_metadata_chunks": bool(metadata_ids),
    }
    if metadata_ids:
        fields["metadata_hint"] = (
            "WAV carries non-audio metadata chunks ("
            + ", ".join(metadata_ids)
            + "); redact/finalize outputs drop them, but strip them before sharing the original."
        )
    return fields


def inspect_wav(path: Path) -> dict[str, Any]:
    """Return privacy-safe technical diagnostics for a WAV file (pre-flight check)."""
    file_bytes = path.read_bytes()
    digest = sha256_bytes(file_bytes)
    chunk_fields = _chunk_metadata_fields(_riff_chunk_ids(file_bytes))
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as reader:
            params = reader.getparams()
            raw = reader.readframes(params.nframes)
    except (wave.Error, EOFError, struct.error) as exc:
        return {
            "valid_wav": False,
            "pcm16_compatible": False,
            "sha256": digest,
            "file_bytes": len(file_bytes),
            "error": str(exc),
            "conversion_hint": "ffmpeg -i input_file -ar 16000 -ac 1 -c:a pcm_s16le output.wav",
            **chunk_fields,
        }

    expected_bytes = params.nframes * params.nchannels * params.sampwidth
    if len(raw) != expected_bytes:
        return {
            "valid_wav": False,
            "pcm16_compatible": False,
            "sha256": digest,
            "file_bytes": len(file_bytes),
            "framerate_hz": params.framerate,
            "channels": params.nchannels,
            "sample_width_bytes": params.sampwidth,
            "nframes": params.nframes,
            "error": f"Truncated WAV PCM payload: expected {expected_bytes} bytes, got {len(raw)}.",
            "conversion_hint": "Re-encode the recording to PCM16 WAV before redaction.",
            **chunk_fields,
        }

    duration = params.nframes / params.framerate if params.framerate > 0 else 0.0
    pcm16_ok = params.sampwidth == 2 and params.comptype == "NONE"
    info: dict[str, Any] = {
        "valid_wav": True,
        "pcm16_compatible": pcm16_ok,
        "sha256": digest,
        "file_bytes": len(file_bytes),
        "framerate_hz": params.framerate,
        "channels": params.nchannels,
        "sample_width_bytes": params.sampwidth,
        "bit_depth": params.sampwidth * 8,
        "compression_type": params.comptype,
        "nframes": params.nframes,
        "duration_sec": round(duration, 4),
        **chunk_fields,
    }

    if pcm16_ok and len(raw) == params.nframes * params.nchannels * 2 and params.nframes > 0:
        samples = _pcm16_to_array(raw)
        peak = max(max(samples), -min(samples))
        clipped = samples.count(PCM16_MAX) + samples.count(PCM16_MIN)
        overall_rms = _chunk_rms_mono(samples, params.nchannels, 0, params.nframes)
        floor_rms = _estimate_noise_floor_rms(samples, params.framerate, params.nchannels)
        info.update(
            {
                "peak_dbfs": round(_rms_to_dbfs(float(peak)), 2),
                "rms_dbfs": round(_rms_to_dbfs(overall_rms), 2),
                "estimated_noise_floor_dbfs": round(_rms_to_dbfs(floor_rms), 2),
                "clipped_samples": clipped,
            }
        )
    elif not pcm16_ok:
        info["conversion_hint"] = (
            "ffmpeg -i input.wav -ar 16000 -ac 1 -c:a pcm_s16le output_pcm16.wav"
        )

    return info
