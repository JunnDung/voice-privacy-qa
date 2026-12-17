"""Regression tests for CLI error paths and hardening fixes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_review_and_cli import write_tone_wav

from voice_privacy_qa import __version__
from voice_privacy_qa.privacy_guard import PrivacyLeakError, assert_privacy_safe_payload
from voice_privacy_qa.review_contract import NOTE_CODES

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


def run_cli(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REDACT_PY), *map(str, args)],
        capture_output=True,
        text=True,
    )


class TestCliHardening(unittest.TestCase):
    def test_review_ui_reports_privacy_leak_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bad = tmp / "bad_report.json"
            bad.write_text(
                json.dumps({"state": "review_required", "text": "leaked transcript"}),
                encoding="utf-8",
            )
            res = run_cli("review-ui", bad, tmp / "out.html")
            self.assertEqual(res.returncode, 2)
            self.assertIn("Forbidden PII-bearing key", res.stderr)
            self.assertNotIn("Traceback", res.stderr)
            self.assertFalse((tmp / "out.html").exists())

    def test_version_flag(self):
        res = run_cli("--version")
        self.assertEqual(res.returncode, 0)
        self.assertIn(f"voice-privacy-qa {__version__}", res.stdout)

    def test_batch_preflight_leaves_no_partial_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            in_dir, out_dir = tmp / "in", tmp / "out"
            in_dir.mkdir()
            write_tone_wav(in_dir / "clip1.wav", seconds=2.0)
            (in_dir / "clip1.words.json").write_text(
                json.dumps([{"text": "0987654321", "start": 0.3, "end": 0.9, "confidence": 0.95}]),
                encoding="utf-8",
            )
            write_tone_wav(in_dir / "clip2.wav", seconds=2.0)  # sidecar missing on purpose
            res = run_cli("batch", in_dir, out_dir)
            self.assertEqual(res.returncode, 2)
            self.assertIn("clip2.wav", res.stderr)
            self.assertIn("No output was written", res.stderr)
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_batch_preflight_rejects_bad_words_sidecar_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            in_dir, out_dir = tmp / "in", tmp / "out"
            in_dir.mkdir()
            write_tone_wav(in_dir / "clip1.wav", seconds=2.0)
            (in_dir / "clip1.words.json").write_text(
                json.dumps([{"text": "số", "start": 0.3, "end": 0.5, "confidence": 0.95}]),
                encoding="utf-8",
            )
            write_tone_wav(in_dir / "clip2.wav", seconds=2.0)
            (in_dir / "clip2.words.json").write_text(
                json.dumps([{"text": "muộn", "start": 99.0, "end": 99.5, "confidence": 0.95}]),
                encoding="utf-8",
            )
            res = run_cli("batch", in_dir, out_dir)
            self.assertEqual(res.returncode, 2)
            self.assertIn("clip2.wav", res.stderr)
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_privacy_guard_scans_dictionary_keys(self):
        assert_privacy_safe_payload({"ok": "fine", "sha256": "0123456789abcdef" * 4})
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"0987654321": "x"})
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload({"alice@example.com": "x"})
        with self.assertRaises(PrivacyLeakError):
            assert_privacy_safe_payload(
                {"secret_alias_key": "x"}, forbidden_values=["secret_alias"]
            )

    def test_audacity_note_code_is_registered(self):
        self.assertIn("audacity_reviewed", NOTE_CODES)

    def test_batch_invalid_numeric_flag_fails_before_creating_output_dir(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            in_dir, out_dir = tmp / "in", tmp / "out"
            in_dir.mkdir()
            write_tone_wav(in_dir / "clip1.wav", seconds=2.0)
            (in_dir / "clip1.words.json").write_text(
                json.dumps([{"text": "0987654321", "start": 0.3, "end": 0.9, "confidence": 0.95}]),
                encoding="utf-8",
            )
            res = run_cli("batch", in_dir, out_dir, "--pad", "-0.5")
            self.assertEqual(res.returncode, 2)
            self.assertIn("--pad must be a finite number >= 0", res.stderr)
            self.assertNotIn("Traceback", res.stderr)
            self.assertFalse(out_dir.exists())

    def test_redact_invalid_numeric_flags_exit_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            wav = tmp / "clip.wav"
            write_tone_wav(wav, seconds=2.0)
            words = tmp / "clip.words.json"
            words.write_text(
                json.dumps([{"text": "0987654321", "start": 0.3, "end": 0.9, "confidence": 0.95}]),
                encoding="utf-8",
            )
            for flag, value, expected in (
                ("--low-confidence", "1.5", "between 0 and 1"),
                ("--fade-ms", "nan", "finite number"),
                ("--max-gap", "inf", "finite number"),
                ("--review-join-gap", "-1", ">= 0"),
                ("--max-snap-ms", "-10", ">= 0"),
            ):
                with self.subTest(flag=flag):
                    res = run_cli(
                        "redact", wav, tmp / "out.wav", "--words", words,
                        "--report", tmp / "report.json", flag, value,
                    )
                    self.assertEqual(res.returncode, 2)
                    self.assertIn(expected, res.stderr)
                    self.assertNotIn("Traceback", res.stderr)
                    self.assertFalse((tmp / "out.wav").exists())
                    self.assertFalse((tmp / "report.json").exists())

    def test_inspect_reports_metadata_chunks_without_leaking_contents(self):
        import struct

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            wav = tmp / "tagged.wav"
            write_tone_wav(wav, seconds=1.0)
            payload = wav.read_bytes()
            # Append a LIST/INFO chunk containing an artist-like tag; inspect must
            # surface only the chunk ID, never the tag text.
            info_body = b"INFOINAM" + struct.pack("<I", 14) + b"Private Name\x00\x00"
            list_chunk = b"LIST" + struct.pack("<I", len(info_body)) + info_body
            tagged = payload + list_chunk
            riff_size = struct.unpack("<I", tagged[4:8])[0] + len(list_chunk)
            tagged = tagged[:4] + struct.pack("<I", riff_size) + tagged[8:]
            wav.write_bytes(tagged)

            from voice_privacy_qa.audio import inspect_wav

            info = inspect_wav(wav)
            self.assertTrue(info["valid_wav"])
            self.assertIn("LIST", info["metadata_chunk_ids"])
            self.assertTrue(info["has_metadata_chunks"])
            self.assertIn("LIST", info["metadata_hint"])
            self.assertNotIn("Private Name", json.dumps(info))


if __name__ == "__main__":
    unittest.main(verbosity=2)
