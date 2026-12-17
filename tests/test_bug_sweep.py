"""Regression tests for the final bug sweep: CLI numeric bounds, inspect integrity, guard types."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_review_and_cli import write_tone_wav

from voice_privacy_qa.audio import encode_pcm16_wav, inspect_wav
from voice_privacy_qa.privacy_guard import PrivacyLeakError, assert_privacy_safe_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


def run_cli(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REDACT_PY), *map(str, args)], capture_output=True, text=True
    )


class TestNumericFlagBounds(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.wav = self.d / "clip.wav"
        write_tone_wav(self.wav, seconds=1.0)
        self.words = self.d / "clip.words.json"
        self.words.write_text(
            '[{"text":"0987654321","start":0.1,"end":0.5,"confidence":0.9}]', encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_redact_rejects_bad_tuning_flags_without_traceback(self):
        base = (
            "redact", self.wav, self.d / "out.wav", "--words", self.words,
            "--report", self.d / "report.json",
        )
        for flag, value, expected in (
            ("--beep-freq", "0", "> 0"),
            ("--beep-freq", "-5", "> 0"),
            ("--noise-dbfs", "5", "<= 0"),
            ("--beep-dbfs", "2", "<= 0"),
        ):
            with self.subTest(flag=flag, value=value):
                res = run_cli(*base, flag, value)
                self.assertEqual(res.returncode, 2)
                self.assertIn(expected, res.stderr)
                self.assertNotIn("Traceback", res.stderr)
                self.assertFalse((self.d / "out.wav").exists())

    def test_verify_final_rejects_bad_numeric_flags(self):
        for flag, value, expected in (
            ("--pad", "-1", ">= 0"),
            ("--max-gap", "nan", "finite number"),
            ("--low-confidence", "2", "between 0 and 1"),
        ):
            with self.subTest(flag=flag, value=value):
                res = run_cli(
                    "verify-final", self.wav, "--words", self.words, flag, value
                )
                self.assertEqual(res.returncode, 2)
                self.assertIn(expected, res.stderr)
                self.assertNotIn("Traceback", res.stderr)


class TestInspectIntegrity(unittest.TestCase):
    def test_truncated_payload_is_not_reported_as_valid(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            good = encode_pcm16_wav(bytes(1600), 16000, 1)
            truncated = tmp / "truncated.wav"
            truncated.write_bytes(good[:-5])
            info = inspect_wav(truncated)
            self.assertFalse(info["valid_wav"])
            self.assertFalse(info["pcm16_compatible"])
            self.assertIn("Truncated WAV PCM payload", info["error"])
            res = run_cli("inspect", truncated)
            self.assertEqual(res.returncode, 2)
            self.assertIn('"valid_wav": false', res.stdout)

    def test_complete_wav_is_still_valid(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            good = tmp / "good.wav"
            good.write_bytes(encode_pcm16_wav(bytes(1600), 16000, 1))
            info = inspect_wav(good)
            self.assertTrue(info["valid_wav"])
            self.assertTrue(info["pcm16_compatible"])
            self.assertEqual(run_cli("inspect", good).returncode, 0)


class TestGuardCollectionTypes(unittest.TestCase):
    def test_sets_and_bytes_are_scanned(self):
        for payload in (
            {"s": frozenset({"0987654321"})},
            {"b": b"0987654321"},
            {"b": b"alice@example.com"},
        ):
            with self.subTest(payload=repr(payload)):
                with self.assertRaises(PrivacyLeakError):
                    assert_privacy_safe_payload(payload)

    def test_non_finite_value_in_guard_payload_is_harmless(self):
        assert_privacy_safe_payload({"x": math.nan, "y": math.inf})


if __name__ == "__main__":
    unittest.main(verbosity=2)
