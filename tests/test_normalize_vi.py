"""Unit tests for Vietnamese spoken-form & number normalization."""

import unittest

from voice_privacy_qa.models import Word
from voice_privacy_qa.normalize_vi import digits, extract_numeric_runs


def make_seq(tokens: str, *, start: float = 0.5, step: float = 0.2, dur: float = 0.14, conf: float = 0.95):
    return [
        Word(tok, round(start + i * step, 4), round(start + i * step + dur, 4), conf)
        for i, tok in enumerate(tokens.split("|"))
    ]


class TestNormalizeVi(unittest.TestCase):
    def test_single_token_digits_backwards_compat(self):
        self.assertEqual(digits("không"), "0")
        self.assertEqual(digits("linh"), "0")
        self.assertEqual(digits("lẻ"), "0")
        self.assertEqual(digits("mốt"), "1")
        self.assertEqual(digits("tư"), "4")
        self.assertEqual(digits("lăm"), "5")
        self.assertEqual(digits("nhăm"), "5")
        self.assertEqual(digits("bẩy"), "7")
        self.assertEqual(digits("+84.987-654"), "84987654")
        self.assertEqual(digits("(098)"), "098")
        self.assertIsNone(digits("chào"))

    def test_compound_tens_and_hundreds(self):
        cases = {
            "không|chín|tám|bảy|sáu|mươi|lăm|bốn|mươi|ba|hai|mươi|mốt": "0987654321",
            "không|chín|không|ba|mười|lăm|hai|mươi|tư|ba|mươi|sáu": "0903152436",
            "không|chín|một|hai|ba|trăm|bốn|lăm|sáu|trăm|bảy|tám": "0912345678",
            "không|chín|tám|tám|bốn|trăm|linh|năm|hai|trăm|lẻ|một": "0988405201",
            "không|chín|không|không|ba|trăm|hai|trăm|rưỡi": "0900300250",
            "không|chín|tám|mười|hai|mươi|ba|trăm": "0981020300",
            "không|chín|linh|ba|hai|chục|ba|trăm|mười|lăm": "090320315",
        }
        for spoken, expected in cases.items():
            with self.subTest(spoken=spoken):
                runs = extract_numeric_runs(make_seq(spoken))
                self.assertEqual([r.digits for r in runs], [expected])

    def test_repeat_shorthands(self):
        cases = {
            "không|chín|tám|tám|đôi|không|tứ|quý|chín": "0988009999",
            "không|chín|một|hai|tam|hoa|sáu|ba|số|tám": "0912666888",
            "không|chín|ba|bốn|đúp|năm|kép|sáu|hai|con|bảy": "0934556677",
            "không|chín|một|double|hai|ngũ|quý|tám": "0912288888",
            "không|chín|triple|ba|bốn|con|không": "093330000",
        }
        for spoken, expected in cases.items():
            with self.subTest(spoken=spoken):
                runs = extract_numeric_runs(make_seq(spoken))
                self.assertEqual([r.digits for r in runs], [expected])
                self.assertTrue(runs[0].has_repeat_shorthand)

    def test_spoken_country_code_includes_plus_word(self):
        ws = make_seq("gọi|cộng|tám|tư|chín|tám|bảy|sáu|năm|bốn|ba|hai|một")
        runs = extract_numeric_runs(ws)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].digits, "84987654321")
        self.assertTrue(runs[0].had_plus)
        self.assertEqual(runs[0].start_idx, 1)  # starts at "cộng"

        ws2 = make_seq("dấu|cộng|84|912|345|678")
        runs2 = extract_numeric_runs(ws2)
        self.assertEqual(runs2[0].digits, "84912345678")
        self.assertEqual(runs2[0].start_idx, 0)  # starts at "dấu"

    def test_separators_and_hesitation_bridge(self):
        ws = make_seq("không|chín|tám|bảy|chấm|sáu|năm|bốn|gạch|ngang|ba|hai|một")
        runs = extract_numeric_runs(ws)
        self.assertEqual([r.digits for r in runs], ["0987654321"])
        self.assertFalse(runs[0].has_hesitation_bridge)

        ws_hes = make_seq("không|chín|tám|bảy|ờ|sáu|năm|bốn|ba|hai|một")
        runs_hes = extract_numeric_runs(ws_hes, allow_hesitation_bridge=True)
        self.assertEqual([r.digits for r in runs_hes], ["0987654321"])
        self.assertTrue(runs_hes[0].has_hesitation_bridge)

        runs_no_hes = extract_numeric_runs(ws_hes, allow_hesitation_bridge=False)
        self.assertEqual([r.digits for r in runs_no_hes], ["0987", "654321"])

    def test_vietnamese_homonym_exclusions_prevent_phone_corruption(self):
        cases = [
            ("gọi|chị|linh|0987|654|321", ["0987654321"]),
            ("anh|tư|0912|345|678", ["0912345678"]),
            ("thứ|hai|0987|654|321", ["0987654321"]),
            ("được|không|0987|654|321", ["0987654321"]),
            ("sinh|năm|1995", ["1995"]),
            ("năm|2026", ["2026"]),
        ]
        for spoken, expected in cases:
            with self.subTest(spoken=spoken):
                runs = extract_numeric_runs(make_seq(spoken))
                self.assertEqual([r.digits for r in runs], expected)

    def test_parenthesized_and_plus_zero_formats(self):
        runs = extract_numeric_runs(make_seq("+84|(0)|912|345|678"))
        self.assertEqual([r.digits for r in runs], ["840912345678"])
        self.assertTrue(runs[0].had_plus)

        runs2 = extract_numeric_runs(make_seq("(098)|765-4321"))
        self.assertEqual([r.digits for r in runs2], ["0987654321"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
