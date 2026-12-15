"""Fixtures are fictional diagnostic inputs. Do not use these as benchmark labels."""
from dataclasses import replace
import json
import unicodedata
import unittest

from phone_detector import VARIANTS, detect_variant
from redact import Word


def words(text, confidence=.95):
    return [Word(t, i * .2, i * .2 + .12, confidence)
            for i, t in enumerate(text.split("|"))]


def vi(text):
    return detect_variant(words(text), variant="vi_normalized")


class PhoneDetectorTests(unittest.TestCase):
    def test_shared_written_numbers(self):
        for variant in VARIANTS:
            for example in ("0987.654.321", "+84 (987) 654-321", "+|84|987|654|321",
                            "0987|,|654|–|321", "084|321|4567"):
                with self.subTest(variant=variant):
                    run = words(example)
                    self.assertEqual(detect_variant(run, variant=variant), [
                        {"start": run[0].start, "end": run[-1].end,
                         "kind": "phone", "action": "mask"}])

    def test_vi_words_not_available_to_digits_only(self):
        run = words("không|chín|tám|bảy|sáu|năm|bốn|ba|hai|một")
        self.assertEqual(detect_variant(run, variant="digits_only"), [])
        self.assertEqual(detect_variant(run, variant="vi_normalized")[0]["kind"], "phone")

    def test_vi_normalization(self):
        for example in ("không chín tám|bảy trăm sáu mươi lăm|bốn ba hai mốt",
                        "cộng tám mươi tư|987|sáu mươi lăm|bốn|321",
                        "cộng|tám|bốn|987|654|321",
                        "không|chín|tám|bẩy|sáu|lăm|tư|ba|hai|mốt",
                        "không|987|654321",
                        "098|bảy trăm linh một|hai mươi|ba mươi",
                        "098|bảy trăm lẻ một|1234",
                        "098|bảy trăm mười hai|34|56",
                        "098|bảy trăm|1234",
                        "098|mười|hai|34567",
                        "098|chín mươi tám mươi|123",
                        "098|bảy trăm sáu mươi|1234",
                        unicodedata.normalize("NFD", "KHÔNG|Chín|TÁM|7654321.")):
            with self.subTest(case=example):
                self.assertEqual([f["action"] for f in vi(example)], ["mask"])

    def test_only_timed_numeric_words_are_included(self):
        run = words("Số|điện|thoại|là|cộng|84|987|654|321.|Cảm|ơn")
        finding, = detect_variant(run, variant="vi_normalized")
        self.assertEqual((finding["start"], finding["end"]), (run[4].start, run[8].end))
        self.assertEqual(set(finding), {"start", "end", "kind", "action"})
        self.assertNotIn("987", json.dumps(finding))
        self.assertNotIn("thoại", json.dumps(finding, ensure_ascii=False))

    def test_multiple_separate_numbers(self):
        result = vi("0987654321|hoặc|+84|987|654|321")
        self.assertEqual([f["action"] for f in result], ["mask", "mask"])

    def test_gap_limit(self):
        run = [Word("0987", 0, .5), Word("654321", 1, 2)]
        for variant in VARIANTS:
            self.assertEqual(detect_variant(run, variant=variant)[0]["kind"], "phone")
            self.assertEqual(detect_variant(run, variant=variant, max_gap=.49), [])
            self.assertEqual(detect_variant([run[0], replace(run[1], start=1.01)],
                                            variant=variant), [])

    def test_uncertain_word_marks_whole_number(self):
        for confidence in (None, .3):
            run = words("không|987|654|321")
            run[1] = replace(run[1], confidence=confidence)
            self.assertEqual(detect_variant(run, variant="vi_normalized")[0]["action"],
                             "mask_and_review")

    def test_explicit_non_phone_cues_flag_not_mask(self):
        for text in ("mã|đơn|hàng|là|0987654321", "MÃ|ĐƠN:|0987654321",
                     "giá|tiền|là|0987654321", "0987654321|đồng",
                     "mã|giao|dịch|0987654321", "số|tài|khoản|0987654321"):
            for variant in VARIANTS:
                result = detect_variant(words(text), variant=variant)
                self.assertEqual([f["action"] for f in result], ["review"])

    def test_date_price_long_id_and_malformed_runs(self):
        for text in ("hẹn|09:15|ngày|05/10/2026", "1.250.000|đồng", "AB0987654321",
                     "09876543211234", "7|0987654321", "0987654321|trăm|lẻ",
                     "không|chín|trăm|linh", "mã|1234567890", "không có số"):
            self.assertFalse(any(f["action"].startswith("mask") for f in vi(text)))

    def test_near_miss_and_wrong_country_prefix_need_review(self):
        for text in ("098765432", "098765432112", "+0987654321"):
            self.assertEqual(vi(text)[0]["action"], "review")

    def test_invalid_parameters_fail(self):
        with self.assertRaises(ValueError):
            detect_variant([], variant="unsupported")
        for gap in (-.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                detect_variant([], variant="digits_only", max_gap=gap)


if __name__ == "__main__":
    unittest.main()
