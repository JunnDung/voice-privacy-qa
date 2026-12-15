"""No model downloads or private audio: the ASR seam is injected in unit tests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import wave

import benchmark as b
from redact import Word


class Metrics(unittest.TestCase):
    def test_overlap_is_counted_once_and_short_gap_matters(self):
        result = b.Totals()
        result.add(1, "mixed", 1000, [(100, 200), (300, 400), (600, 700)],
                   [(0, 100), (700, 900)], [(50, 175), (160, 250), (300, 399)], .120)
        result.add(2, "date", 1000, [], [(100, 130)], [(70, 140)], .030)
        result.add(3, "price", 1000, [], [], [], .060)
        summary = result.summary(cold=False)
        self.assertEqual(summary["uncovered_spans_proxy"], {"numerator": 2, "denominator": 3})
        self.assertEqual(summary["masked_negative_clips"], {"numerator": 1, "denominator": 2})
        self.assertEqual(summary["uncovered_seconds_proxy"], .101)
        self.assertEqual(summary["excess_mask_seconds_including_silence"], .170)
        self.assertEqual(summary["ordinary_speech_masked_seconds"], .080)
        self.assertEqual(summary["warm_p95_pipeline_ms"], 60)
        self.assertEqual(summary["p95_pipeline_ms"], 120)
        self.assertEqual([e["type"] for e in summary["errors"]],
                         ["partial_coverage", "missed_span", "negative_masked"])

    def test_unknown_ordinary_duration_is_not_zero(self):
        result = b.Totals()
        result.add(1, "price", 1000, [], None, [(50, 50)], .001)
        self.assertEqual(result.false_masks, 0)
        self.assertIsNone(result.summary(False)["ordinary_speech_masked_seconds"])
        self.assertIsNone(result.summary(True)["warm_p95_pipeline_ms"])

    def test_nearest_rank(self):
        self.assertEqual(b.p95_ms([.001 * i for i in range(20, 0, -1)]), 19)
        self.assertIsNone(b.p95_ms([]))


class Benchmark(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "local-private-model"
        self.model.mkdir()
        for file in ("model.bin", "config.json", "tokenizer.json"):
            (self.model / file).write_bytes(b"mock")
        self.rows = []
        for index in range(4):
            name = f"private-name-{index}.wav"
            with wave.open(str(self.root / name), "wb") as out:
                out.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
                out.writeframes(bytes([index, 3]) * 1000)
            self.rows.append({"wav": name, "speaker": f"private-speaker-{index // 2}",
                              "split": "tune" if index < 2 else "holdout",
                              "case": "price" if index % 2 else "single_digits",
                              "spans": [] if index % 2 else [[.21, .75]]})
        self.manifest = self.root / "private-labels.json"
        self.lock = self.root / "lock.json"
        self.save_rows()

    def save_rows(self):
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")

    def args(self, mode):
        return argparse.Namespace(manifest=self.manifest, model_dir=self.model,
                                  report=self.root / (mode + ".json"), lock=self.lock,
                                  mode=mode, synthetic=True, cold=False)

    def test_single_asr_each_and_frozen_paired_evaluation(self):
        # The annotations intentionally extend beyond this ASR candidate on both sides.
        words = [Word("không chín tám bảy sáu năm bốn ba hai một", .25, .70, .90)]
        mock_asr = Mock(side_effect=[words, [], words, []])
        for mode in ("tune", "holdout"):
            args = self.args(mode)
            b.run(args, asr=mock_asr)
            text = args.report.read_text(encoding="utf-8")
            report = json.loads(text)
            self.assertEqual(report["pad_ms"], 60)
            self.assertEqual(report["speakers"], 1)
            self.assertEqual(report["clips"], 2)
            self.assertEqual("tuning_grid" in report, mode == "tune")
            self.assertTrue(report["timestamp_proxy_only"])
            self.assertIsNone(report["independent_listener_results"])
            self.assertNotIn("private-", text + self.lock.read_text())
            self.assertNotIn(words[0].text, text)
            variants = report["variants"]
            self.assertEqual(variants["vi_normalized"]["uncovered_spans_proxy"]["numerator"], 0)
            self.assertEqual(variants["digits_only"]["uncovered_spans_proxy"]["numerator"], 1)
        self.assertEqual(mock_asr.call_count, 4)

    def test_no_split_speaker_reuse_even_with_case_difference(self):
        self.rows[-1]["speaker"] = self.rows[0]["speaker"].upper()
        self.save_rows()
        with self.assertRaises(b.Invalid):
            b.validate_corpus(self.manifest, "tune")

    def test_same_pcm_in_both_splits_rejected(self):
        (self.root / self.rows[-1]["wav"]).write_bytes((self.root / self.rows[0]["wav"]).read_bytes())
        with self.assertRaises(b.Invalid):
            b.validate_corpus(self.manifest, "tune")

    def test_no_overlapping_or_impossible_annotations(self):
        for spans in ([[.2, .5], [.4, .6]], [[0, 2]], [[0, 0]], [[False, .1]], [[0, float("nan")]]):
            with self.subTest(spans=spans):
                self.rows[0]["spans"] = spans
                self.save_rows()
                with self.assertRaises(b.Invalid):
                    b.validate_corpus(self.manifest, "tune")

    def test_no_ordinary_and_phone_label_overlap(self):
        self.rows[0]["ordinary"] = [[.1, .3]]
        self.save_rows()
        with self.assertRaises(b.Invalid):
            b.validate_corpus(self.manifest, "tune")

    def test_holdout_rejects_changed_labels_or_model_before_asr(self):
        b.run(self.args("tune"), asr=lambda stream: [])
        self.rows[-1]["case"] = "order"
        self.save_rows()
        asr = Mock()
        with self.assertRaises(b.Invalid):
            b.run(self.args("holdout"), asr=asr)
        self.rows[-1]["case"] = "price"
        self.save_rows()
        (self.model / "model.bin").write_bytes(b"different mock model")
        with self.assertRaises(b.Invalid):
            b.run(self.args("holdout"), asr=asr)
        self.assertFalse(self.args("holdout").report.exists())
        asr.assert_not_called()

    def test_cli_fails_privately_without_lock(self):
        args = self.args("holdout")
        r = subprocess.run([sys.executable, b.__file__, "holdout", "--synthetic",
                            "--manifest", str(self.manifest), "--model-dir", str(self.model),
                            "--lock", str(self.lock), "--report", str(args.report)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("private-", r.stderr)
        self.assertNotIn(str(self.root), r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertFalse(args.report.exists())
        self.assertFalse(self.lock.exists())

    def test_ambiguous_review_candidate_is_not_masked(self):
        asr = Mock(side_effect=[[Word("098765432", .23, .67, .5)], []])
        args = self.args("tune")
        b.run(args, asr=asr)
        report = json.loads(args.report.read_text())
        self.assertNotIn("098765432", args.report.read_text() + self.lock.read_text())
        for scores in report["variants"].values():
            self.assertEqual(scores["uncovered_spans_proxy"]["numerator"], 1)
            self.assertEqual(scores["excess_mask_seconds_including_silence"], 0)
        with self.assertRaises(b.Invalid):
            b.run(args, asr=asr)
        self.assertEqual(asr.call_count, 2)


if __name__ == "__main__":
    unittest.main()
