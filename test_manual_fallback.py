from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from redact import InputError
from review_session import analyze
from test_review_session import recording


class ManualFallbackTests(unittest.TestCase):
    def test_missing_model_only_allows_manual_if_requested(self):
        with TemporaryDirectory() as d:
            source = Path(d)/"source.wav"
            source.write_bytes(recording())
            missing = Path(d)/"no-model"
            with self.assertRaises(InputError):
                analyze(source, model_dir=missing)
            manual = analyze(source, model_dir=missing, allow_manual_fallback=True)
            self.assertEqual(manual.analysis, "failed")
            self.assertEqual(manual.preview_pcm(), manual.original)
            self.assertFalse(manual.approved)
            dest = Path(d)/"reviewed.wav"
            with self.assertRaises(ValueError):
                manual.export(dest)
            manual.set_mask(1, 20)
            manual.confirm()
            manual.export(dest)
            self.assertTrue(dest.is_file())
            self.assertEqual(source.read_bytes(), recording())

    def test_manual_without_asr_and_reject_corrupt_audio(self):
        with TemporaryDirectory() as d:
            source = Path(d)/"source.wav"
            source.write_bytes(recording())
            manual = analyze(source)
            self.assertEqual(manual.analysis, "manual")
            self.assertFalse(manual.regions)
            source.write_bytes(b"garbage")
            with self.assertRaises(InputError):
                analyze(source, model_dir=Path(d)/"no-model", allow_manual_fallback=True)

    def test_invalid_replay_can_fallback_but_never_creates_masks(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            source = folder/"source.wav"
            source.write_bytes(recording())
            mismatched = folder/"words.json"
            mismatched.write_text('[{"text":"test","start":100,"end":101}]')
            session = analyze(source, words_path=mismatched, allow_manual_fallback=True)
            self.assertEqual(session.analysis, "failed")
            self.assertFalse(session.regions)
            self.assertFalse(session.approved)
