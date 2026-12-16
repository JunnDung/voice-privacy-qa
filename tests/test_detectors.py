"""Unit tests for modular Vietnamese PII detectors and baseline comparison."""

import unittest

from voice_privacy_qa.detectors import (
    detect,
    detect_findings,
    detect_raw_digits_baseline,
    luhn_check,
)
from voice_privacy_qa.models import RedactionConfig, Word


def make_seq(tokens: str, *, start: float = 0.5, step: float = 0.2, dur: float = 0.14, conf: float = 0.95):
    return [
        Word(tok, round(start + i * step, 4), round(start + i * step + dur, 4), conf)
        for i, tok in enumerate(tokens.split("|"))
    ]


class TestDetectors(unittest.TestCase):
    def test_vn_mobile_variants_and_landline(self):
        mobile_cases = [
            "cộng|tám|tư|chín|tám|bảy|sáu|năm|bốn|ba|hai|một",
            "+84|(0)|912|345|678",
            "(098)|765-4321",
            "không|chín|tám|tám|đôi|không|tứ|quý|chín",
            "không|chín|không|ba|mười|lăm|hai|mươi|tư|ba|mươi|sáu",
            "không|chín|tám|bảy|bốn|trăm|linh|năm|hai|trăm|lẻ|một",
            "không|không|tám|tư|chín|một|hai|ba|bốn|năm|sáu|bảy|tám",
        ]
        for src in mobile_cases:
            with self.subTest(src=src):
                res = detect(make_seq(src))
                self.assertEqual([r["kind"] for r in res], ["phone"])
                self.assertTrue(res[0]["action"].startswith("mask"))

        landline = detect(make_seq("số|bàn|024|3825|6789"))
        self.assertEqual([r["kind"] for r in landline], ["phone_landline"])
        self.assertEqual(landline[0]["action"], "mask")

        # Can disable landline detection explicitly
        no_ll = detect(
            make_seq("số|bàn|024|3825|6789"),
            config=RedactionConfig(entities=("phone",), include_landline=False),
        )
        self.assertEqual([r["kind"] for r in no_ll], ["ambiguous_numeric_span"])
        self.assertEqual(no_ll[0]["action"], "review")

    def test_back_to_back_phones_split_cleanly(self):
        res = detect(make_seq("0987654321|0912345678"))
        self.assertEqual(len(res), 2)
        self.assertEqual([r["kind"] for r in res], ["phone", "phone"])
        self.assertTrue(all(r["action"] == "mask_and_review" for r in res))

    def test_breath_pause_split_phone_candidate_vs_long_pause(self):
        # 0.85s breath pause (> 0.50s max_gap, <= 1.20s review_join_gap) -> flagged for review
        part1 = make_seq("0987", start=0.5)
        part2 = make_seq("654|321", start=part1[-1].end + 0.85)
        res = detect(part1 + part2)
        self.assertEqual([r["kind"] for r in res], ["split_phone_candidate"])
        self.assertEqual(res[0]["action"], "review")

        # 2.5s long pause -> NOT joined or flagged
        part3 = make_seq("654|321", start=part1[-1].end + 2.5)
        self.assertEqual(detect(part1 + part3), [])

    def test_context_missing_leading_zero_phone_flagged_for_review(self):
        res = detect(make_seq("số|điện|thoại|là|987|654|321"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["kind"], "ambiguous_numeric_span")
        self.assertEqual(res[0]["action"], "review")
        self.assertIn("context_phone_missing_leading_zero", res[0]["reasons"])

    def test_hesitation_bridge_escalates_to_mask_and_review(self):
        res = detect(make_seq("không|chín|tám|bảy|ờ|sáu|năm|bốn|ba|hai|một"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["kind"], "phone")
        self.assertEqual(res[0]["action"], "mask_and_review")
        self.assertIn("hesitation_bridged", res[0]["reasons"])

    def test_vietnamese_cccd_and_legacy_cmnd(self):
        # Valid 12-digit Hanoi CCCD (001 + gender 2 + 98 + 123456) with context -> mask
        res = detect(make_seq("số|căn|cước|001|298|123|456"))
        self.assertEqual([r["kind"] for r in res], ["cccd"])
        self.assertEqual(res[0]["action"], "mask")

        # Valid 12-digit HCMC CCCD (079 + gender 0 + 95 + 123456) without context -> mask_and_review
        res2 = detect(make_seq("079095123456"))
        self.assertEqual([r["kind"] for r in res2], ["cccd"])
        self.assertEqual(res2[0]["action"], "mask_and_review")

        # Invalid province 098 + invalid gender 7 -> NOT CCCD, stays review only
        bogus = detect(make_seq("098765432123"))
        self.assertEqual([r["kind"] for r in bogus], ["ambiguous_numeric_span"])
        self.assertEqual(bogus[0]["action"], "review")

        # Legacy 9-digit CMND ONLY with context
        cmnd = detect(make_seq("chứng|minh|nhân|dân|123456789"))
        self.assertEqual([r["kind"] for r in cmnd], ["cccd"])
        self.assertEqual(cmnd[0]["action"], "mask_and_review")
        self.assertEqual(detect(make_seq("mã|123456789")), [])

    def test_spoken_diacritic_and_written_emails(self):
        cases = [
            "email|của|tôi|là|minh|chấm|tran|chín|tám|a|còng|gmail|chấm|com|nhé",
            "gửi|về|mẫu|thử|a|còng|mail|chấm|example|chấm|org",
            "tài|khoản|alice.tester@example.org|ạ",
            "m|i|n|h|gạch|dưới|98|a|móc|yahoo|chấm|com",
        ]
        for src in cases:
            with self.subTest(src=src):
                res = detect(make_seq(src))
                self.assertEqual([r["kind"] for r in res], ["email"])
                self.assertTrue(res[0]["action"].startswith("mask"))

        # Non-email uses of "at" or "a còng" without valid domain+TLD
        self.assertEqual(detect(make_seq("meet|me|at|home|tomorrow")), [])
        self.assertEqual(detect(make_seq("gõ|dấu|a|còng|rồi|dừng")), [])

    def test_payment_cards_including_vietnamese_napas(self):
        self.assertTrue(luhn_check("4242424242424242"))
        self.assertFalse(luhn_check("4242424242424243"))

        visa = detect(make_seq("số|thẻ|visa|4242|4242|4242|4242"))
        self.assertEqual([r["kind"] for r in visa], ["payment_card"])
        self.assertEqual(visa[0]["action"], "mask")
        self.assertIn("card_network_visa", visa[0]["reasons"])

        napas = detect(make_seq("thẻ|napas|9704|1234|5678|9015"))
        self.assertEqual([r["kind"] for r in napas], ["payment_card"])
        self.assertTrue(napas[0]["action"].startswith("mask"))
        self.assertIn("card_network_napas", napas[0]["reasons"])

    def test_context_gated_otp_and_bank_account(self):
        otp = detect(make_seq("mã|otp|của|bạn|là|bốn|tám|hai|chín|một|sáu"))
        self.assertEqual([r["kind"] for r in otp], ["otp"])
        self.assertEqual(otp[0]["action"], "mask")

        # Without OTP context, 6 digits is NOT flagged
        self.assertEqual(detect(make_seq("có|bốn|tám|hai|chín|một|sáu|cái")), [])

        bank = detect(make_seq("chuyển|khoản|vào|số|tài|khoản|1903|4567|8901"))
        self.assertEqual([r["kind"] for r in bank], ["bank_account"])
        self.assertEqual(bank[0]["action"], "mask")

        # Toll-free hotlines and normal order codes stay unmasked
        self.assertEqual(detect(make_seq("tổng|đài|1800|1090|hoặc|1900|1234")), [])

    def test_raw_digits_baseline_misses_spoken_vietnamese(self):
        spoken = make_seq("không|chín|tám|bảy|sáu|năm|bốn|ba|hai|một")
        self.assertEqual(detect_raw_digits_baseline(spoken), [])
        vi = detect_findings(spoken, config=RedactionConfig(entities=("phone",)))
        self.assertEqual(len(vi), 1)
        self.assertEqual(vi[0].kind, "phone")


if __name__ == "__main__":
    unittest.main(verbosity=2)
