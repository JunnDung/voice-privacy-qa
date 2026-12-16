"""Unit tests for PCM16 audio masking modes, acoustic verifier, privacy guard, and ASR checks."""

from array import array
import math
from pathlib import Path
from struct import pack
import tempfile
import unittest

from voice_privacy_qa.asr import validate_local_model_dir
from voice_privacy_qa.audio import analyze_audio_masking, mask_pcm16, read_pcm16_wav, write_pcm16_wav
from voice_privacy_qa.models import MaskMode, Word, sanitize_asr_words, validate_words
from voice_privacy_qa.privacy_guard import (
    PrivacyLeakError,
    assert_privacy_safe_payload,
    validate_note_code,
)


def make_sine_pcm16(rate: int, duration_sec: float, freq_hz: float = 440.0, amp: int = 12000, channels: int = 1) -> bytes:
    nframes = int(rate * duration_sec)
    arr = array("h")
    for i in range(nframes):
        v = int(round(amp * math.sin(2.0 * math.pi * freq_hz * i / rate)))
        for _ in range(channels):
            arr.append(v)
    return arr.tobytes()


class TestAudioAndGuard(unittest.TestCase):
    def test_beep_and_comfort_noise_replace_not_mix(self):
        rate = 8000
        # Use distinct 317 Hz original signal so 1000 Hz beep & comfort noise are orthogonal
        orig = make_sine_pcm16(rate, 2.0, freq_hz=317.0, amp=16000, channels=2)
        finding = [{"start": 0.6, "end": 1.2, "action": "mask"}]

        for mode in (MaskMode.SILENCE, MaskMode.BEEP, MaskMode.COMFORT_NOISE):
            with self.subTest(mode=mode.value):
                masked, ranges = mask_pcm16(orig, rate, 2, finding, pad=0.1, mode=mode, fade_ms=8.0)
                self.assertEqual(len(masked), len(orig))
                self.assertEqual(len(ranges), 1)
                lo, hi = ranges[0]
                self.assertEqual((lo, hi), (4000, 10400))

                ver = analyze_audio_masking(orig, masked, rate, 2, ranges, mask_mode=mode)
                if mode == MaskMode.SILENCE:
                    self.assertTrue(ver.silence_zero_verified)
                else:
                    self.assertIsNotNone(ver.max_abs_correlation_in_mask)
                    # Completely replaced signal must have near-zero correlation with original 317Hz tone
                    self.assertLess(ver.max_abs_correlation_in_mask, 0.08)

    def test_overlapping_ranges_are_merged(self):
        rate = 1000
        orig = pack("<h", 2000) * 2000
        findings = [
            {"start": 0.4, "end": 0.7, "action": "mask"},
            {"start": 0.8, "end": 1.1, "action": "mask"},
        ]
        # With pad=0.15, [0.25, 0.85] and [0.65, 1.25] overlap -> merged [250, 1250]
        masked, ranges = mask_pcm16(orig, rate, 1, findings, pad=0.15)
        self.assertEqual(ranges, [(250, 1250)])
        self.assertEqual(masked[250 * 2 : 1250 * 2], b"\0" * 2000)

    def test_boundary_speech_energy_warning_detects_active_edges(self):
        rate = 8000
        nframes = rate * 2
        arr = array("h", [0] * nframes)
        # Active speech burst from 0.40s to 1.40s, but mask covers only 0.60s to 1.00s
        for i in range(int(0.40 * rate), int(1.40 * rate)):
            arr[i] = int(round(9000 * math.sin(2.0 * math.pi * 350.0 * i / rate)))
        orig = arr.tobytes()

        masked, ranges = mask_pcm16(orig, rate, 1, [{"start": 0.6, "end": 1.0, "action": "mask"}], pad=0.0)
        ver = analyze_audio_masking(orig, masked, rate, 1, ranges, mask_mode=MaskMode.SILENCE)
        self.assertTrue(ver.silence_zero_verified)
        edges = {w.edge for w in ver.boundary_warnings}
        self.assertEqual(edges, {"before", "after"})

    def test_wav_roundtrip_and_sha256(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.wav"
            raw = make_sine_pcm16(16000, 0.5, channels=2)
            digest = write_pcm16_wav(p, raw, 16000, 2)
            loaded = read_pcm16_wav(p)
            self.assertEqual(loaded.sha256, digest)
            self.assertEqual(loaded.raw, raw)
            self.assertEqual(loaded.framerate, 16000)
            self.assertEqual(loaded.nchannels, 2)

    def test_privacy_guard_blocks_pii_and_transcript_leaks(self):
        # Clean payload passes
        assert_privacy_safe_payload(
            {
                "state": "review_required",
                "integrity": {"input_sha256": "0123456789abcdef" * 4},
                "findings": [{"id": "F001", "start": 0.5, "end": 1.5, "kind": "phone", "action": "mask"}],
            },
            forbidden_values=["0987654321"],
        )

        # Forbidden key raises PrivacyLeakError
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"transcript": "xin chao"})

        # Long numeric string raises PrivacyLeakError
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"note": "matched 0987654321"})

        # Raw email raises PrivacyLeakError
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"note": "alice@example.com"})

        # Secret value in allowed string raises PrivacyLeakError
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"custom": "secret_user_alias"}, forbidden_values=["secret_user_alias"])

        # Note code rejects free text with spaces/digits-like phone
        self.assertEqual(validate_note_code("verified_no_leak"), "verified_no_leak")
        with self.assertRaises(PrivacyLeakError):
            validate_note_code("call back 0987654321")

    def test_timestamp_validation_and_asr_sanitizer(self):
        ws = [Word("a", 0.1, 0.3, 0.9), Word("b", 0.4, 0.6, 0.8)]
        validate_words(ws, duration=1.0)

        with self.assertRaises(ValueError):
            validate_words([Word("a", 0.5, 0.3, 0.9)], duration=1.0)
        with self.assertRaises(ValueError):
            validate_words([Word("a", 0.5, 0.6), Word("b", 0.4, 0.7)], duration=1.0)

        noisy = [Word("b", 0.5, 0.48, 1.2), Word("a", -0.02, 0.2, 0.8), Word("c", 0.9, 1.08, 0.7)]
        cleaned, warnings = sanitize_asr_words(noisy, duration=1.0)
        self.assertEqual([w.text for w in cleaned], ["a", "b", "c"])
        self.assertGreaterEqual(cleaned[0].start, 0.0)
        self.assertLessEqual(cleaned[-1].end, 1.0)
        self.assertGreaterEqual(len(warnings), 2)
        validate_words(cleaned, duration=1.0)

    def test_offline_model_dir_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with self.assertRaises(ValueError):
                validate_local_model_dir(p)
            (p / "model.bin").write_bytes(b"stub")
            with self.assertRaises(ValueError):
                validate_local_model_dir(p)
            (p / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertEqual(validate_local_model_dir(p), p.resolve())


if __name__ == "__main__":
    unittest.main(verbosity=2)
