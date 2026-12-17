"""Accuracy improvements: expanded cues, non-Luhn card review, address cue detector, new corpus cases."""

from __future__ import annotations

import unittest

from voice_privacy_qa.detectors import detect
from voice_privacy_qa.models import ALL_INCLUDING_EXTENDED_ENTITIES, RedactionConfig, Word
from voice_privacy_qa.qa_eval import build_synthetic_corpus, compare_baseline_vs_vietnamese


def make_seq(src: str, *, start: float = 0.5, step: float = 0.22, dur: float = 0.16, conf: float = 0.95) -> list[Word]:
    out: list[Word] = []
    t = start
    for tok in src.split("|"):
        out.append(Word(tok, round(t, 4), round(t + dur, 4), conf))
        t += step
    return out


class TestAccuracyImprovements(unittest.TestCase):
    def test_spoken_email_recognizes_extended_tlds(self):
        res = detect(make_seq("email|của|em|là|minh|chấm|tran|a|còng|abc|chấm|online"))
        self.assertEqual([r["kind"] for r in res], ["email"])
        self.assertEqual(res[0]["action"], "mask")
        self.assertEqual(res[0]["token_count"], 8)

    def test_weak_at_mode_accepts_known_university_domain(self):
        res = detect(make_seq("email|là|minh|at|hcmut|chấm|edu|chấm|vn"))
        self.assertEqual([r["kind"] for r in res], ["email"])
        self.assertTrue(res[0]["action"].startswith("mask"))

    def test_otp_verification_cues(self):
        for cue in ("mã|xác|minh", "mã|kích|hoạt", "mã|đặt|lại", "smart|otp"):
            with self.subTest(cue=cue):
                res = detect(make_seq(cue + "|của|anh|là|bốn|tám|hai|chín|một|sáu"))
                self.assertEqual([r["kind"] for r in res], ["otp"])
                self.assertTrue(res[0]["action"].startswith("mask"))

    def test_bank_name_cues(self):
        for src in (
            "chuyển|tiền|vào|vietcombank|số|0011001234567",
            "techcombank|0011001234567",
            "số|tài|khoản|ở|ngân|hàng|0011001234567",
        ):
            with self.subTest(src=src):
                res = detect(make_seq(src))
                self.assertEqual([r["kind"] for r in res], ["bank_account"])

    def test_non_luhn_card_with_context_is_flagged_for_review(self):
        # 4242 4242 4242 4241 fails Luhn; with a card cue it must be review, not dropped.
        res = detect(make_seq("số|thẻ|visa|là|4242|4242|4242|4241"))
        self.assertEqual([r["kind"] for r in res], ["payment_card"])
        self.assertEqual(res[0]["action"], "review")
        self.assertIn("card_prefix_context_non_luhn", res[0]["reasons"])
        # Without any cue, a non-Luhn card-prefixed number is still not auto-flagged.
        self.assertEqual(detect(make_seq("4242|4242|4242|4241")), [])

    def test_address_detector_is_opt_in_review_only(self):
        words = make_seq(
            "địa|chỉ|của|tôi|là|số|12|đường|Nguyễn|Trãi|phường|Thanh|Xuân|Trung"
            "|quận|Thanh|Xuân|thành|phố|Hà|Nội"
        )
        self.assertEqual(detect(words), [])  # default entities exclude address
        res = detect(words, entities=("address",))
        self.assertEqual([r["kind"] for r in res], ["address"])
        self.assertEqual(res[0]["action"], "review")
        self.assertGreaterEqual(res[0]["token_count"], 12)
        self.assertIn("heuristic_requires_human_review", res[0]["reasons"])

        # "địa chỉ email" must not be swallowed by the address detector.
        email_addr = detect(
            make_seq("địa|chỉ|email|của|tôi|là|minh|chấm|tran|a|còng|gmail|chấm|com"),
            entities=("address",),
        )
        self.assertEqual(email_addr, [])

        # Opt-in via all+extended
        self.assertIn("address", ALL_INCLUDING_EXTENDED_ENTITIES)
        self.assertIn("address", RedactionConfig(entities=ALL_INCLUDING_EXTENDED_ENTITIES).entities)

    def test_new_synthetic_cases_are_detected_and_benchmark_stays_clean(self):
        corpus = build_synthetic_corpus(phone_only=False)
        ids = {c.case_id for c in corpus}
        for cid in ("syn_bank_02", "syn_otp_02", "syn_email_04"):
            self.assertIn(cid, ids)
        report = compare_baseline_vs_vietnamese(verify_audio=False)
        full = report["multi_entity_vietnamese"]
        self.assertEqual(full["full_coverage_recall"], 1.0)
        self.assertEqual(full["total_leaked_ms"], 0.0)
        self.assertEqual(full["false_positive_intervals"], 0)
        self.assertGreaterEqual(full["gt_sensitive_spans"], 35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
