"""Regression tests for the optimized audio DSP paths (output equivalence and determinism)."""

from __future__ import annotations

from array import array
import math
import unittest

from voice_privacy_qa.audio import analyze_audio_masking, mask_pcm16
from voice_privacy_qa.models import MaskMode


def _sine_pcm16(rate: int, seconds: float, freq: float = 317.0, amp: int = 16000, channels: int = 2) -> bytes:
    n = int(rate * seconds)
    arr = array("h")
    for i in range(n):
        v = int(round(amp * math.sin(2.0 * math.pi * freq * i / rate)))
        for _ in range(channels):
            arr.append(v)
    return arr.tobytes()


class TestAudioOptimizations(unittest.TestCase):
    def test_beep_is_identical_across_channels_and_deterministic(self):
        rate = 8000
        orig = _sine_pcm16(rate, 2.0, channels=2)
        finding = [{"start": 0.5, "end": 1.0, "action": "mask"}]
        a, ranges = mask_pcm16(orig, rate, 2, finding, pad=0.1, mode=MaskMode.BEEP, fade_ms=5.0)
        b, _ = mask_pcm16(orig, rate, 2, finding, pad=0.1, mode=MaskMode.BEEP, fade_ms=5.0)
        self.assertEqual(a, b)  # deterministic
        lo, hi = ranges[0]
        samples = array("h")
        samples.frombytes(a)
        for frame in range(lo, hi):
            self.assertEqual(samples[frame * 2], samples[frame * 2 + 1])
        ver = analyze_audio_masking(orig, a, rate, 2, ranges, mask_mode=MaskMode.BEEP)
        self.assertLess(ver.max_abs_correlation_in_mask, 0.08)

    def test_comfort_noise_is_deterministic_and_channels_differ(self):
        rate = 8000
        orig = _sine_pcm16(rate, 2.0, channels=2)
        finding = [{"start": 0.5, "end": 1.0, "action": "mask"}]
        a, ranges = mask_pcm16(orig, rate, 2, finding, pad=0.1, mode=MaskMode.COMFORT_NOISE, fade_ms=5.0)
        b, _ = mask_pcm16(orig, rate, 2, finding, pad=0.1, mode=MaskMode.COMFORT_NOISE, fade_ms=5.0)
        self.assertEqual(a, b)
        lo, hi = ranges[0]
        samples = array("h")
        samples.frombytes(a)
        left = samples[lo * 2 : hi * 2 : 2]
        right = samples[lo * 2 + 1 : hi * 2 : 2]
        self.assertNotEqual(left.tobytes(), right.tobytes())
        self.assertTrue(any(left))  # non-silent comfort noise
        ver = analyze_audio_masking(orig, a, rate, 2, ranges, mask_mode=MaskMode.COMFORT_NOISE)
        self.assertLess(ver.max_abs_correlation_in_mask, 0.08)

    def test_mixed_modes_silence_span_is_strictly_zero(self):
        rate = 8000
        orig = _sine_pcm16(rate, 2.0, channels=1)
        findings = [
            {"start": 0.3, "end": 0.6, "action": "mask", "mask_mode": "silence"},
            {"start": 0.8, "end": 1.1, "action": "mask", "mask_mode": "beep"},
        ]
        masked, ranges = mask_pcm16(orig, rate, 1, findings, pad=0.0, mode=MaskMode.SILENCE)
        self.assertEqual(len(ranges), 2)
        samples = array("h")
        samples.frombytes(masked)
        self.assertTrue(all(s == 0 for s in samples[ranges[0][0] : ranges[0][1]]))
        self.assertTrue(any(s != 0 for s in samples[ranges[1][0] : ranges[1][1]]))
        ver = analyze_audio_masking(orig, masked, rate, 1, ranges, mask_mode="mixed")
        self.assertIsNone(ver.silence_zero_verified)

    def test_stereo_silence_fast_path_is_zero(self):
        rate = 8000
        orig = _sine_pcm16(rate, 1.0, channels=2)
        masked, ranges = mask_pcm16(
            orig, rate, 2, [{"start": 0.2, "end": 0.5, "action": "mask"}], pad=0.0, mode=MaskMode.SILENCE
        )
        lo, hi = ranges[0]
        self.assertEqual(masked[lo * 4 : hi * 4], b"\0" * ((hi - lo) * 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
