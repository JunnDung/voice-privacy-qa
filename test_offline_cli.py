import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from redact import write_preview


CLI = Path(__file__).with_name("redact.py")


class OfflineCLIErrors(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.folder = Path(area.name)
        self.audio = self.folder / "private-file-marker.wav"
        self.preview = self.folder / "preview.wav"
        self.report = self.folder / "review.json"
        self.model = self.folder / "private-model-marker"
        self.words = self.folder / "private-text-marker.json"

    def make_wav(self, frames=400):
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\xab\x12" * frames)

    def invoke(self, replay=False):
        source = ["--words", str(self.words)] if replay else ["--model-dir", str(self.model)]
        return subprocess.run(
            [sys.executable, str(CLI), str(self.audio), str(self.preview),
             "--report", str(self.report), *source], capture_output=True, text=True,
        )

    def check_failure(self, clue, replay=False):
        before = self.audio.read_bytes()
        paths_before = set(self.folder.iterdir())
        result = self.invoke(replay=replay)
        self.assertEqual(result.returncode, 2)
        self.assertIn(clue, result.stderr)
        self.assertNotIn("private-", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(result.stdout)
        self.assertEqual(set(self.folder.iterdir()), paths_before)
        self.assertEqual(self.audio.read_bytes(), before)

    def test_zero_byte_wav(self):
        self.audio.touch()
        self.check_failure("Cannot read input WAV")

    def test_wav_without_frames(self):
        self.make_wav(0)
        self.check_failure("no audio frames")

    def test_corrupt_header(self):
        self.audio.write_bytes(b"not a WAV, private-content-marker")
        self.check_failure("Cannot read input WAV")

    def test_truncated_data_chunk(self):
        self.make_wav()
        self.audio.write_bytes(self.audio.read_bytes()[:-1])
        self.check_failure("truncated")

    def test_missing_model(self):
        self.make_wav()
        self.check_failure("Local model missing or incomplete")

    def test_replay_rejects_invalid_time_without_revealing_input(self):
        self.make_wav()
        self.words.write_text('[{"text":"private-content-marker","start":"private-time","end":0}]')
        self.check_failure("Invalid or unordered", replay=True)

    def test_no_findings_still_requires_review(self):
        self.make_wav()
        self.words.write_text("[]")
        result = self.invoke(replay=True)
        self.assertEqual(result.returncode, 0)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["state"], "review_required")
        self.assertTrue(report["unmasked_audio_may_contain_sensitive_data"])
        self.assertEqual(self.preview.read_bytes(), self.audio.read_bytes())

    def test_existing_report_is_never_overwritten(self):
        self.make_wav()
        self.report.write_bytes(b"existing")
        self.check_failure("Output already exists")
        self.assertEqual(self.report.read_bytes(), b"existing")

    def test_input_alias_cannot_be_used_as_preview(self):
        self.make_wav()
        original = self.audio.read_bytes()
        self.preview = self.audio
        self.check_failure("must use separate paths")
        self.assertEqual(self.audio.read_bytes(), original)

    def test_audio_publish_failure_removes_only_new_report(self):
        self.make_wav()
        with wave.open(str(self.audio), "rb") as fin:
            params = fin.getparams()
            raw = fin.readframes(params.nframes)

        def fail_second_link(src, dst):
            if dst == self.preview:
                raise OSError("simulated publish failure")
            return real_link(src, dst)

        real_link = os.link
        with patch("redact.os.link", side_effect=fail_second_link):
            with self.assertRaises(OSError):
                write_preview(self.preview, self.report, params, raw, {})
        self.assertEqual(list(self.folder.iterdir()), [self.audio])


if __name__ == "__main__":
    unittest.main()
