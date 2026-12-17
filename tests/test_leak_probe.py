"""Tests for the ASR round-trip leak probe (verify-final) and the synthetic regression gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_review_and_cli import write_tone_wav

from voice_privacy_qa.leak_probe import PROBE_SCHEMA, probe_final_audio, probe_words
from voice_privacy_qa.models import RedactionConfig, Word
from voice_privacy_qa.privacy_guard import assert_privacy_safe_payload
from voice_privacy_qa.qa_eval import compare_baseline_vs_vietnamese, evaluate_regression_gate

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


def run_cli(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REDACT_PY), *map(str, args)],
        capture_output=True,
        text=True,
    )


def words_from_tokens(tokens, *, start=0.5, step=0.22, dur=0.16, conf=0.95):
    out: list[Word] = []
    t = start
    for tok in tokens:
        out.append(Word(text=tok, start=round(t, 4), end=round(t + dur, 4), confidence=conf))
        t += step
    return out


def approve(template: dict) -> dict:
    template["approved_by_human"] = True
    template.pop("approval_sha256", None)
    encoded = json.dumps(template, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    template["approval_sha256"] = hashlib.sha256(encoded.encode("ascii")).hexdigest()
    return template


class TestLeakProbe(unittest.TestCase):
    def test_clean_final_transcript_is_probe_clear(self):
        result = probe_words(words_from_tokens("hôm nay trời đẹp quá".split()))
        self.assertEqual(result["schema_version"], PROBE_SCHEMA)
        self.assertEqual(result["state"], "probe_clear")
        self.assertEqual(result["residual_mask_suggestions"], 0)
        self.assertEqual(result["residual_review_suggestions"], 0)
        self.assertEqual(result["residual_spans"], [])
        self.assertIn("not a human listening test", result["interpretation"])

    def test_residual_spoken_phone_is_flagged_without_leaking_text(self):
        words = words_from_tokens(
            "số điện thoại của em là không chín tám bảy sáu năm bốn ba hai một".split()
        )
        result = probe_words(words)
        self.assertEqual(result["state"], "probe_residual_pii_suspected")
        self.assertGreaterEqual(result["residual_mask_suggestions"], 1)
        self.assertEqual(result["residual_by_kind"].get("phone"), 1)
        rendered = json.dumps(result, ensure_ascii=False)
        for token in ("không", "chín", "tám", "0987654321"):
            self.assertNotIn(token, rendered)
        self.assertEqual(set(result["residual_spans"][0]), {"kind", "start", "end", "action"})
        assert_privacy_safe_payload(result, forbidden_values=["0987654321"])

    def test_review_only_signal_is_not_reported_as_mask_suspicion(self):
        words = words_from_tokens("số|điện|thoại|là|987|654|321".split("|"))
        result = probe_words(words)
        self.assertEqual(result["state"], "probe_needs_review")
        self.assertEqual(result["residual_mask_suggestions"], 0)
        self.assertEqual(result["residual_review_suggestions"], 1)

    def test_entities_filter_controls_probe_scope(self):
        words = words_from_tokens(
            "số điện thoại của em là không chín tám bảy sáu năm bốn ba hai một".split()
        )
        result = probe_words(words, config=RedactionConfig(entities=("email",)))
        self.assertEqual(result["state"], "probe_clear")
        self.assertEqual(result["entities_enabled"], ["email"])

    def test_probe_final_audio_replay_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "final.wav"
            write_tone_wav(wav, seconds=2.0)
            clean = probe_final_audio(wav, words=words_from_tokens(["xin", "chào"]))
            self.assertEqual(clean["state"], "probe_clear")
            self.assertEqual(clean["source"], "timestamp_replay")
            self.assertEqual(len(clean["audio_sha256"]), 64)
            self.assertEqual(clean["duration_sec"], 2.0)
            with self.assertRaises(ValueError):
                probe_final_audio(wav)

    def test_verify_final_cli_binds_audit_and_reports_residual_leak(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            demo = tmp / "demo"
            self.assertEqual(run_cli("demo", demo).returncode, 0)

            template = json.loads(
                (demo / "synthetic_decisions_template.json").read_text(encoding="utf-8")
            )
            for row in template["decisions"]:
                row.update(decision="mask", note_code="verified_no_leak")
            decisions = tmp / "decisions.json"
            decisions.write_text(json.dumps(approve(template)), encoding="utf-8")
            final_wav = tmp / "final.wav"
            audit = tmp / "audit.json"
            fin = run_cli(
                "finalize", demo / "synthetic_input.wav", final_wav,
                "--review-report", demo / "synthetic_review.json",
                "--decisions", decisions, "--report", audit,
            )
            self.assertEqual(fin.returncode, 0, fin.stderr)

            clean_words = tmp / "clean.json"
            clean_words.write_text(
                json.dumps([{"text": "xin", "start": 0.2, "end": 0.4, "confidence": 0.9}]),
                encoding="utf-8",
            )
            ok = run_cli("verify-final", final_wav, "--words", clean_words, "--audit", audit)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            ok_payload = json.loads(ok.stdout)
            self.assertEqual(ok_payload["state"], "probe_clear")
            self.assertTrue(ok_payload["audit_sha256_verified"])

            leak_tokens = "số điện thoại của em là không chín tám bảy sáu năm bốn ba hai một".split()
            leak_words = tmp / "leak.json"
            leak_words.write_text(
                json.dumps(
                    [
                        {
                            "text": tok,
                            "start": round(0.3 + i * 0.22, 3),
                            "end": round(0.46 + i * 0.22, 3),
                            "confidence": 0.9,
                        }
                        for i, tok in enumerate(leak_tokens)
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            flagged = run_cli("verify-final", final_wav, "--words", leak_words, "--audit", audit)
            self.assertEqual(flagged.returncode, 2, flagged.stderr)
            payload = json.loads(flagged.stdout)
            self.assertEqual(payload["state"], "probe_residual_pii_suspected")
            self.assertGreaterEqual(payload["residual_mask_suggestions"], 1)
            for secret in ("0987654321", "không", "chín"):
                self.assertNotIn(secret, flagged.stdout)

            # A WAV that is not the audited output must be refused before probing.
            mismatch = run_cli(
                "verify-final", demo / "synthetic_input.wav", "--words", clean_words, "--audit", audit
            )
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("does not match the audit report", mismatch.stderr)


class TestRegressionGate(unittest.TestCase):
    def test_gate_passes_on_current_synthetic_benchmark(self):
        report = compare_baseline_vs_vietnamese(verify_audio=False)
        self.assertEqual(evaluate_regression_gate(report), [])

    def test_gate_rejects_tampered_metrics(self):
        report = compare_baseline_vs_vietnamese(verify_audio=False)
        tampered = json.loads(json.dumps(report))
        tampered["phone_head_to_head"]["vietnamese_detector"]["full_coverage_recall"] = 0.5
        tampered["phone_head_to_head"]["raw_digits_baseline"]["full_coverage_recall"] = 0.9
        tampered["multi_entity_vietnamese"]["negative_case_fp_rate"] = 0.25
        violations = evaluate_regression_gate(tampered)
        self.assertTrue(any("full_coverage_recall" in v for v in violations))
        self.assertTrue(any("negative_case_fp_rate" in v for v in violations))
        self.assertTrue(any("beat the raw-digits baseline" in v for v in violations))

    def test_gate_rejects_missing_metrics_and_real_speech_claims(self):
        violations = evaluate_regression_gate({})
        self.assertTrue(any("missing metrics" in v for v in violations))
        report = compare_baseline_vs_vietnamese(verify_audio=False)
        report["multi_entity_vietnamese"]["real_speech_measured"] = True
        self.assertTrue(any("real_speech_measured" in v for v in evaluate_regression_gate(report)))

    def test_eval_cli_gate_flag(self):
        ok = run_cli("eval", "--gate", "--no-audio-verify")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("Regression Gate: PASS", ok.stdout)
        bad = run_cli("eval", "--gate", "--corpus", "examples/corpus.synthetic.json")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--gate applies only to the built-in synthetic benchmark", bad.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
