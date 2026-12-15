"""Run the Tk smoke on a desktop or xvfb-run; session tests also work headlessly."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_review_session import recording
try:
    import tkinter as tk
    from review_app import ReviewApp, peaks, load_worker
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk not installed")
class ReviewAppTests(unittest.TestCase):
    def test_wave_peaks_cover_both_channels(self):
        self.assertEqual(peaks(b"\x00\x00\x00\x80\x01\x00\x00\x00", 2, 2), [32768, 1])

    def test_desktop_accept_edit_reconfirm_export_and_stale_worker(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("Requires a desktop display or Xvfb")
        self.addCleanup(root.destroy)
        root.withdraw()
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/"private.wav"
            source.write_bytes(recording())
            words = Path(tmp)/"words.json"
            words.write_text('[{"text":"098765432","start":0.05,"end":0.2}]')
            gui = ReviewApp(root, None, words)
            gui.generation = 2
            load_worker(gui.outbox, 2, source, None, words)
            gui.outbox.put(("load", 1, None, None))
            gui.poll()
            root.update()
            self.assertEqual(gui.session.unresolved, 1)
            self.assertTrue(gui.consent.instate(["disabled"]))
            gui.edit_btn.invoke()
            self.assertEqual(gui.session.unresolved, 0)
            gui.consent.invoke()
            self.assertTrue(gui.session.approved)
            gui.start.set("0,4")
            gui.end.set("0.8")
            self.assertFalse(gui.session.approved)
            self.assertTrue(gui.export_btn.instate(["disabled"]))
            gui.add_btn.invoke()
            self.assertEqual(len(gui.session.regions), 2)
            gui.consent.invoke()
            dest = Path(tmp)/"reviewed.wav"
            with patch("review_app.filedialog.asksaveasfilename", return_value=str(dest)):
                gui.export_btn.invoke()
            expected = gui.session.preview_pcm()
            self.assertEqual(dest.read_bytes()[44:], expected)
            self.assertEqual(source.read_bytes(), recording())
            self.assertFalse(gui.confirmed.get() and gui.dirty)


if __name__ == "__main__":
    unittest.main()
