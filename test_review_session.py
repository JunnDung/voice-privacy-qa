from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import redact
from review_session import ReviewSession, analyze, wav_bytes


def recording():
    out = BytesIO()
    with wave.open(out, "wb") as stream:
        stream.setparams((2, 2, 1000, 1000, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<hh", -128, 1024) * 1000)
    return out.getvalue()


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.source = self.folder / "input.wav"
        self.dest = self.folder / "approved.wav"
        self.data = recording()
        self.source.write_bytes(self.data)
        self.params, self.raw = redact.read_wav(BytesIO(self.data))

    def session(self, *findings):
        return ReviewSession(self.source, self.params, self.raw, findings)

    def test_auto_pad_matches_cli_and_low_confidence_tag(self):
        low = {"start": .25, "end": .36, "action": "mask_and_review"}
        region = self.session(low)
        expected, bounds = redact.mask_pcm16(self.raw, 1000, 2, [low])
        self.assertEqual(region.preview_pcm(), expected)
        self.assertEqual(region.regions[0].kind, "low")
        self.assertEqual((region.regions[0].start, region.regions[0].end), bounds[0])

    def test_ambiguous_stays_unmasked_until_resolved(self):
        s = self.session({"start": .01, "end": .03, "action": "review"})
        self.assertEqual(s.unresolved, 1)
        self.assertEqual(s.preview_pcm(), self.raw)
        with self.assertRaises(ValueError):
            s.confirm()
        s.set_mask(10, 30, 0)
        self.assertFalse(s.unresolved)
        self.assertEqual(s.preview_pcm()[40:120], bytes(80))
        s.confirm()
        self.assertTrue(s.approved)

    def test_no_findings_requires_confirmation_and_export_is_not_preview(self):
        s = self.session()
        with self.assertRaises(ValueError):
            s.export(self.dest)
        self.assertFalse(self.dest.exists())
        s.confirm()
        s.export(self.dest)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.source.read_bytes(), self.data)

    def test_revision_and_explicit_confirmation(self):
        s = self.session()
        for edit in (lambda: s.set_mask(4, 7), lambda: s.set_mask(2, 5, 0),
                     lambda: s.remove(0), s.unconfirm):
            s.confirm()
            edit()
            self.assertFalse(s.approved)
            with self.assertRaises(ValueError):
                s.export(self.dest)
            self.assertFalse(self.dest.exists())

    def test_reject_invalid_ranges_and_revoke_approval(self):
        s = self.session()
        for bounds in ((-1, 4), (4, 4), (0, 1001), (41, 15), (False, 1), (2.5, 7)):
            with self.subTest(bounds=bounds):
                s.confirm()
                with self.assertRaises(ValueError):
                    s.set_mask(*bounds)
                self.assertFalse(s.approved)
                self.assertFalse(s.regions)

    def test_overlap_stereo_and_frame_boundaries_match_review(self):
        s = self.session()
        s.set_mask(5, 9)
        s.set_mask(0, 6)
        s.set_mask(999, 1000)
        s.confirm()
        expected = bytes(36) + self.raw[36:-4] + bytes(4)
        self.assertEqual(s.preview_pcm(), expected)
        s.export(self.dest)
        self.assertEqual(self.dest.read_bytes(), wav_bytes(s.params, expected))
        self.assertEqual(self.source.read_bytes(), self.data)

    def test_no_overwrite_existing_or_source(self):
        s = self.session()
        s.confirm()
        self.dest.write_bytes(b"existing")
        for path in (self.source, self.dest):
            with self.assertRaises(FileExistsError):
                s.export(path)
        self.assertEqual(self.dest.read_bytes(), b"existing")
        self.assertEqual(self.source.read_bytes(), self.data)

    def test_failed_publish_does_not_leave_stage(self):
        s = self.session()
        s.confirm()
        with patch("review_session.os.link", side_effect=OSError):
            with self.assertRaises(OSError):
                s.export(self.dest)
        self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_replay_keeps_only_ranges(self):
        words = self.folder / "replay.json"
        fixture = [{"text": "test-marker", "start": .1, "end": .2},
                   {"text": "0987654321", "start": .3, "end": .6, "confidence": .35}]
        words.write_text(json.dumps(fixture))
        s = analyze(self.source, words_path=words)
        self.assertEqual([r.kind for r in s.regions], ["low"])
        self.assertNotIn("test-marker", repr(vars(s)))
        self.assertNotIn("0987654321", repr(vars(s)))
        self.assertEqual(set(self.folder.iterdir()), {self.source, words})

    def test_asr_worker_reads_exact_pcm_snapshot(self):
        def local(stream, _model):
            self.assertEqual(redact.read_wav(stream), (self.params, self.raw))
            return [redact.Word("0987654321", .1, .8, .9)]
        with patch("redact.transcribe_local", side_effect=local):
            s = analyze(self.source, model_dir=self.folder)
        self.assertEqual([item.kind for item in s.regions], ["auto"])
        self.assertFalse(s.approved)


if __name__ == "__main__":
    unittest.main()
