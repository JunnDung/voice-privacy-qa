from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import redact
import review_session as rs
from test_review_session import recording


class ReviewDraftTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.original = self.folder / "private-original-marker.wav"
        self.original.write_bytes(recording())
        self.draft = self.folder / ("private-draft" + rs.DRAFT_SUFFIX)

    def make_draft(self):
        session = rs.analyze(self.original)
        session.set_mask(304, 361)
        session.save_draft(self.draft)
        return session

    def mutate(self, **updates):
        payload = json.loads(self.draft.read_text())
        payload.update(updates)
        self.draft.write_text(json.dumps(payload))

    def test_same_bytes_new_path_preserve_exact_ranges_but_not_approval(self):
        session = rs.analyze(self.original)
        session.set_mask(0, 7)
        session.set_mask(6, 17)
        session.set_mask(990, 1000)
        session.confirm()
        session.save_draft(self.draft)

        moved = self.original.rename(self.folder / "different-name.wav")
        reloaded = rs.restore_draft(self.draft, moved)
        self.assertEqual(reloaded.regions, session.regions)
        self.assertEqual(reloaded.preview_pcm(), session.preview_pcm())
        self.assertFalse(reloaded.approved)
        export = self.folder / "ready.wav"
        with self.assertRaises(ValueError):
            reloaded.export(export)
        self.assertFalse(export.exists())

        reloaded.confirm()
        reloaded.export(export)
        with wave.open(str(export), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), session.preview_pcm())
        self.assertEqual(moved.read_bytes(), recording())

    def test_persistence_exact_allowlist_no_source_or_transcript(self):
        words_path = self.folder / "private-replay-marker.json"
        words_path.write_text('[{"text":"private-speech-marker","start":0,"end":0.1},'
                              '{"text":"0987654321","start":0.2,"end":0.4},'
                              '{"text":"098765432","start":0.92,"end":0.99}]')
        session = rs.analyze(self.original, words_path=words_path)
        session.save_draft(self.draft)
        self.assertEqual(set(self.folder.iterdir()), {self.original, self.draft, words_path})
        serialized = self.draft.read_text()
        for marker in ("private-original", "private-speech", "private-replay",
                       "0987654321", "approved", "confidence"):
            self.assertNotIn(marker, serialized)
        doc = json.loads(serialized)
        self.assertEqual(set(doc), {"schema", "source_sha256", "analysis", "regions"})
        self.assertEqual(doc["source_sha256"], sha256(self.original.read_bytes()).hexdigest())
        self.assertEqual(doc["regions"][0], [20, 581, "low"])
        reloaded = rs.restore_draft(self.draft, self.original)
        self.assertEqual(reloaded.regions, session.regions)
        self.assertEqual(reloaded.unresolved, 1)
        self.assertEqual(reloaded.regions[1].kind, "suspect")
        with self.assertRaises(ValueError):
            reloaded.confirm()

    def test_wrong_wav_with_same_length_and_pcm_shape_is_rejected(self):
        self.make_draft()
        wrong = self.folder / "another-private-path.wav"
        source = self.original.read_bytes()
        wrong.write_bytes(source[:44] + b"\xff" + source[45:])
        with self.assertRaises(rs.DraftSourceMismatch) as exc:
            rs.restore_draft(self.draft, wrong)
        self.assertNotIn("another-private-path", str(exc.exception))
        self.assertEqual(wrong.stat().st_size, self.original.stat().st_size)

    def test_changed_container_bytes_with_identical_pcm_are_rejected(self):
        self.make_draft()
        source = self.original.read_bytes()
        chunk = b"JUNK\x02\x00\x00\x00XY"
        size = int.from_bytes(source[4:8], "little") + len(chunk)
        changed = source[:4] + size.to_bytes(4, "little") + source[8:] + chunk
        self.assertEqual(redact.read_wav(BytesIO(changed)), redact.read_wav(BytesIO(source)))
        self.original.write_bytes(changed)
        with self.assertRaises(rs.DraftSourceMismatch):
            rs.restore_draft(self.draft, self.original)

    def test_external_change_after_open_cannot_rebind_draft(self):
        session = rs.analyze(self.original)
        replacement = self.original.read_bytes() + b"new"
        self.original.write_bytes(replacement)
        session.save_draft(self.draft)
        with self.assertRaises(rs.DraftSourceMismatch):
            rs.restore_draft(self.draft, self.original)
        self.assertEqual(self.original.read_bytes(), replacement)

    def test_corrupt_duplicate_keys_size_or_unknown_fields_fail_closed(self):
        self.make_draft()
        valid = self.draft.read_text()
        cases = [
            "{",
            valid.replace('"schema":', '"schema":"extra","schema":'),
            valid.replace('"regions":', '"source_path":"private-entry","regions":'),
            valid.replace('"regions":', '"approved":true,"regions":'),
            " " * (rs.MAX_DRAFT_BYTES + 1),
            "[" * 2000,
        ]
        for corrupted in cases:
            with self.subTest(case_len=len(corrupted)):
                self.draft.write_text(corrupted)
                with self.assertRaises(rs.DraftError) as exc:
                    rs.restore_draft(self.draft, self.original)
                self.assertNotIn("private-entry", str(exc.exception))

    def test_noninteger_out_of_bounds_invalid_kinds_or_unordered_ranges_fail(self):
        self.make_draft()
        for bad in (
            [[True, 50, "manual"]], [[-1, 5, "manual"]], [[1, 1, "manual"]],
            [[1, 1001, "manual"]], [[1, 10.0, "manual"]], [[5, 6, "invalid"]],
            [[50, 80, "manual"], [20, 70, "manual"]], [[10, 90, "auto"]],
            [None], [[0, 1, ["manual"]]],
        ):
            with self.subTest(regions=bad):
                self.mutate(regions=bad)
                with self.assertRaises(rs.DraftError):
                    rs.restore_draft(self.draft, self.original)

    def test_unknown_schema_malformed_digest_and_analysis_reject(self):
        self.make_draft()
        initial = self.draft.read_bytes()
        for bad in ({"schema": "arbitrary"}, {"source_sha256": "path"},
                    {"analysis": ["failed"]}, {"analysis": "approved"}):
            self.draft.write_bytes(initial)
            self.mutate(**bad)
            with self.assertRaises(rs.DraftError):
                rs.restore_draft(self.draft, self.original)

    def test_no_overwrite_including_raced_path_and_cleanup(self):
        session = self.make_draft()
        initial = self.draft.read_bytes()
        session.set_mask(18, 30)
        with self.assertRaises(FileExistsError):
            session.save_draft(self.draft)
        self.assertEqual(self.draft.read_bytes(), initial)
        other = self.folder / ("raced" + rs.DRAFT_SUFFIX)
        with patch("review_session.os.link", side_effect=FileExistsError):
            with self.assertRaises(FileExistsError):
                session.save_draft(other)
        self.assertEqual(set(self.folder.iterdir()), {self.original, self.draft})

    def test_failed_source_and_manual_status_are_not_normalized_away(self):
        with patch("redact.transcribe_local", side_effect=redact.InputError("offline error")):
            failed = rs.analyze(self.original, model_dir=self.folder, allow_manual_fallback=True)
        failed.set_mask(10, 12)
        failed.save_draft(self.draft)
        self.assertEqual(rs.restore_draft(self.draft, self.original).analysis, "failed")

    def test_draft_worker_sanitizes_wrong_wav_or_invalid_file(self):
        try:
            from review_app import draft_worker
        except ImportError:
            self.skipTest("Tk not installed")
        self.make_draft()
        events = Queue()
        wrong = self.folder / "secret-wrong.wav"
        wrong.write_bytes(recording() + b"wrong")
        draft_worker(events, 4, self.draft, wrong)
        self.assertEqual(events.get_nowait(), ("draft", 4, None, None, "wrong_wav"))
        draft_worker(events, 5, self.draft, self.original)
        event = events.get_nowait()
        self.assertEqual(event[:2], ("draft", 5))
        self.assertFalse(event[2].approved)
        self.assertTrue(event[3])
        self.assertIsNone(event[4])
        self.draft.write_bytes(b"broken")
        draft_worker(events, 6, self.draft, self.original)
        self.assertEqual(events.get_nowait(), ("draft", 6, None, None, "invalid_draft"))

    def test_capacity_limit_rejects_large_wav_before_decoding(self):
        with patch("review_session.MAX_REVIEW_WAV_BYTES", 127), patch("redact.read_wav") as decode:
            with self.assertRaisesRegex(redact.InputError, "desktop limit"):
                rs.analyze(self.original)
        decode.assert_not_called()

    def test_stale_and_failed_results_preserve_current_session_without_loading_audio(self):
        try:
            from review_app import ReviewApp
        except ImportError:
            self.skipTest("Tk not installed")
        current = self.make_draft()
        gui = ReviewApp.__new__(ReviewApp)
        gui.session, gui.points = current, [7]
        gui.generation = 8
        gui.pending_draft = True
        gui.play_interval = None
        gui.root = Mock()
        gui.install_session = Mock()
        gui.sync, gui.message = Mock(), Mock()
        gui.outbox = Queue()
        gui.outbox.put(("draft", 7, rs.analyze(self.original), [5], None))
        gui.outbox.put(("load", 7, None, None))
        gui.poll()
        self.assertTrue(gui.pending_draft)
        gui.install_session.assert_not_called()
        gui.outbox.put(("draft", 8, None, None, "wrong_wav"))
        gui.poll()
        self.assertFalse(gui.pending_draft)
        self.assertIs(gui.session, current)
        self.assertEqual(gui.points, [7])
        gui.install_session.assert_not_called()
        gui.message.assert_called_once()
        self.assertIn("không khớp", gui.message.call_args.args[0])

    def test_cli_draft_requires_matching_wav_argument(self):
        try:
            import tkinter  # noqa: F401
        except ImportError:
            self.skipTest("Tk not installed")
        app = Path(__file__).with_name("review_app.py")
        proc = subprocess.run([sys.executable, str(app), "--draft", str(self.draft)],
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("requires its matching --wav", proc.stderr)
        self.assertNotIn(self.draft.name, proc.stderr)


if __name__ == "__main__":
    unittest.main()
