"""End-to-end tests for HITL review workflow, Audacity labels, offline HTML UI, eval, and CLI."""

import json
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile
import unittest
import wave

from tests.test_review_safety import approval

from voice_privacy_qa.qa_eval import (
    build_synthetic_corpus,
    compare_baseline_vs_vietnamese,
    run_drift_padding_sweep,
)
from voice_privacy_qa.review import (
    export_audacity_labels,
    generate_review_html,
    parse_audacity_labels,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


def write_tone_wav(path: Path, seconds: float = 4.0, rate: int = 8000, amp: int = 2000) -> None:
    nframes = int(rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, nframes, "NONE", "not compressed"))
        w.writeframes(pack("<h", amp) * nframes)


def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REDACT_PY), *args],
        capture_output=True,
        text=True,
        check=check,
    )


class TestReviewAndCLI(unittest.TestCase):
    def test_stage1_preview_html_labels_and_stage2_finalize_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            in_wav = tmp / "input.wav"
            preview_wav = tmp / "preview.wav"
            final_wav = tmp / "final.wav"
            words_json = tmp / "words.json"
            review_json = tmp / "review.json"
            labels_txt = tmp / "labels.txt"
            review_html = tmp / "review.html"
            decisions_tpl = tmp / "decisions_tpl.json"
            decisions_ok = tmp / "decisions_ok.json"
            audit_json = tmp / "audit.json"

            write_tone_wav(in_wav, seconds=4.0)
            tokens = "số|của|em|là|không|chín|tám|bảy|sáu|năm|bốn|ba|hai|một".split("|")
            words = [
                {"text": tok, "start": round(0.4 + i * 0.2, 3), "end": round(0.54 + i * 0.2, 3), "confidence": 0.96}
                for i, tok in enumerate(tokens)
            ]
            words_json.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")

            # Stage 1: preview + labels + offline HTML + template
            run_cli(
                str(in_wav),
                str(preview_wav),
                "--words", str(words_json),
                "--report", str(review_json),
                "--mask-mode", "beep",
                "--fade-ms", "10",
                "--audacity-labels", str(labels_txt),
                "--review-html", str(review_html),
                "--decisions-template", str(decisions_tpl),
            )

            report_text = review_json.read_text(encoding="utf-8")
            html_text = review_html.read_text(encoding="utf-8")
            labels_text = labels_txt.read_text(encoding="utf-8")

            # Zero-PII invariant across ALL exported artifacts
            for artifact in (report_text, html_text, labels_text):
                self.assertNotIn("0987654321", artifact)
                self.assertNotIn("chín", artifact)
                self.assertNotIn("không", artifact)

            # Strict offline CSP present in HTML reviewer
            self.assertIn("default-src 'none'", html_text)
            self.assertIn("connect-src 'none'", html_text)

            report = json.loads(report_text)
            self.assertEqual(report["state"], "review_required")
            self.assertEqual(len(report["findings"]), 1)
            self.assertEqual(report["findings"][0]["kind"], "phone")
            self.assertEqual(report["render_settings"]["mask_mode"], "beep")

            self.assertTrue(all(d["decision"] == "pending" for d in json.loads(decisions_tpl.read_text(encoding="utf8"))["decisions"]))
            # Stage 2 MUST refuse an unapproved template.
            fail_res = run_cli(
                "finalize",
                str(in_wav),
                str(final_wav),
                "--decisions", str(decisions_tpl),
                "--review-report", str(review_json),
                "--report", str(audit_json),
                check=False,
            )
            self.assertNotEqual(fail_res.returncode, 0)
            self.assertFalse(final_wav.exists())

            # Approve decisions and run Stage 2 finalize
            approved = json.loads(decisions_tpl.read_text(encoding="utf-8"))
            approved["decisions"][0].update(decision="mask", note_code="verified_no_leak")
            decisions_ok.write_text(json.dumps(approval(approved)), encoding="utf-8")

            run_cli(
                "finalize",
                str(in_wav),
                str(final_wav),
                "--decisions", str(decisions_ok),
                "--review-report", str(review_json),
                "--report", str(audit_json),
            )
            audit = json.loads(audit_json.read_text(encoding="utf-8"))
            self.assertEqual(audit["state"], "human_reviewed")
            self.assertTrue(audit["approved_by_human"])
            self.assertFalse(audit["speaker_anonymization_guaranteed"])
            self.assertEqual(len(audit["integrity"]["input_sha256"]), 64)
            self.assertEqual(len(audit["integrity"]["output_sha256"]), 64)
            self.assertEqual(len(audit["integrity"]["decisions_sha256"]), 64)
            self.assertEqual(audit["acoustic_verification"]["mask_mode"], "beep")
            self.assertEqual(preview_wav.read_bytes(), final_wav.read_bytes())
            self.assertTrue(audit["unmasked_audio_may_contain_sensitive_data"])

    def test_audacity_labels_roundtrip_for_reference(self):
        labels = export_audacity_labels(
            [
                {"id": "F001", "start": 0.5, "end": 1.2, "kind": "phone", "action": "mask"},
                {"id": "F002", "start": 2.0, "end": 2.6, "kind": "ambiguous_numeric_span", "action": "review"},
            ]
        )
        # Simulate reviewer changing F002 to [UNMASK] and adding a manual span
        edited = labels.replace("[REVIEW]", "[UNMASK]") + "3.000000\t3.400000\tmanual_check\n"
        parsed = parse_audacity_labels(edited)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0].decision, "mask")
        self.assertEqual(parsed[1].decision, "unmask")
        self.assertEqual(parsed[2].decision, "mask")
        self.assertEqual(parsed[2].kind, "manual")

    def test_batch_and_demo_and_review_ui_cli(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            demo_dir = tmp / "demo"
            run_cli("demo", str(demo_dir))
            self.assertTrue((demo_dir / "synthetic_preview.wav").is_file())
            self.assertTrue((demo_dir / "synthetic_review.json").is_file())
            self.assertTrue((demo_dir / "synthetic_review.html").is_file())
            self.assertTrue((demo_dir / "synthetic_labels.txt").is_file())

            # review-ui subcommand
            regen_html = tmp / "regen.html"
            run_cli("review-ui", str(demo_dir / "synthetic_review.json"), str(regen_html))
            self.assertIn("Voice Privacy QA", regen_html.read_text(encoding="utf-8"))

            # batch subcommand
            in_dir = tmp / "in_batch"
            out_dir = tmp / "out_batch"
            in_dir.mkdir()
            write_tone_wav(in_dir / "clip1.wav", seconds=3.0)
            (in_dir / "clip1.words.json").write_text(
                json.dumps([{"text": "0987654321", "start": 0.5, "end": 1.2, "confidence": 0.95}]),
                encoding="utf-8",
            )
            write_tone_wav(in_dir / "clip2.wav", seconds=3.0)
            (in_dir / "clip2.words.json").write_text(
                json.dumps([{"text": "xin", "start": 0.5, "end": 0.7, "confidence": 0.95}]),
                encoding="utf-8",
            )
            run_cli("batch", str(in_dir), str(out_dir), "--audacity-labels", "--review-html")
            summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["file_count"], 2)
            self.assertEqual(summary["total_findings"], 1)
            self.assertTrue((out_dir / "clip1.review.html").is_file())

    def test_qa_eval_benchmark_and_drift_sweep(self):
        corpus = build_synthetic_corpus(phone_only=False)
        self.assertGreaterEqual(len(corpus), 25)
        report = compare_baseline_vs_vietnamese(pad=0.18, verify_audio=True)
        h2h = report["phone_head_to_head"]
        self.assertGreater(
            h2h["vietnamese_detector"]["full_coverage_recall"],
            h2h["raw_digits_baseline"]["full_coverage_recall"],
        )
        self.assertEqual(h2h["vietnamese_detector"]["uncovered_span_rate"], 0.0)
        self.assertEqual(h2h["vietnamese_detector"]["negative_case_fp_rate"], 0.0)
        self.assertEqual(report["multi_entity_vietnamese"]["uncovered_span_rate"], 0.0)
        self.assertEqual(report["multi_entity_vietnamese"]["false_positive_intervals"], 0)
        self.assertTrue(report["multi_entity_vietnamese"]["synthetic_only"])
        self.assertFalse(report["multi_entity_vietnamese"]["real_speech_measured"])

        sweep = run_drift_padding_sweep(drift_ms_values=(0.0, 120.0), pad_values=(0.0, 0.18))
        # At 120ms drift, pad=0 leaks while pad=0.18 prevents leakage
        leak_at_zero_pad = [r for r in sweep if r["drift_ms"] == 120.0 and r["pad_sec"] == 0.0][0]
        leak_at_default_pad = [r for r in sweep if r["drift_ms"] == 120.0 and r["pad_sec"] == 0.18][0]
        self.assertGreater(leak_at_zero_pad["uncovered_span_rate"], leak_at_default_pad["uncovered_span_rate"])

        with tempfile.TemporaryDirectory() as d:
            json_out = Path(d) / "bench.json"
            md_out = Path(d) / "bench.md"
            run_cli("eval", "--drift-sweep", "--json-out", str(json_out), "--md-out", str(md_out))
            self.assertTrue(json_out.is_file())
            self.assertIn("Uncovered sensitive spans", md_out.read_text(encoding="utf-8"))

    def test_generate_review_html_rejects_leaky_input(self):
        from voice_privacy_qa.privacy_guard import PrivacyLeakError

        with self.assertRaises(PrivacyLeakError):
            generate_review_html({"state": "review_required", "transcript": "0987654321"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
