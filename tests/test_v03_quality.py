"""Tests for v0.3 quality upgrades: ASR resilience, NFD Unicode, snap-to-silence, inspect & audit-score."""

from array import array
import json
import math
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile
import unicodedata
import unittest
import wave

from voice_privacy_qa.audio import analyze_audio_masking, inspect_wav, mask_pcm16
from voice_privacy_qa.detectors import detect, detect_findings
from voice_privacy_qa.models import MaskMode, RedactionConfig, Word
from voice_privacy_qa.qa_eval import (
    compare_snap_to_silence,
    compute_blind_audit_metrics,
    run_asr_wer_stress_test,
)
from voice_privacy_qa.review import generate_review_html

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


def make_seq(tokens, *, start: float = 0.5, step: float = 0.2, dur: float = 0.14, conf: float = 0.95):
    if isinstance(tokens, str):
        tokens = tokens.split("|")
    return [
        Word(tok, round(start + i * step, 4), round(start + i * step + dur, 4), conf)
        for i, tok in enumerate(tokens)
    ]


def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REDACT_PY), *args],
        capture_output=True,
        text=True,
        check=check,
    )


class TestV03Quality(unittest.TestCase):
    def test_merged_tokens_bilingual_and_nfd_vietnamese(self):
        # Prefix-colon merged phone & email
        r1 = detect(make_seq(["sđt:0987654321", "và", "email:alice@example.org"]))
        self.assertEqual([r["kind"] for r in r1], ["phone", "email"])
        # Payload preserves full merged word timestamp (no clipped start)
        self.assertEqual(r1[0]["start"], 0.5)
        self.assertEqual(r1[0]["end"], 0.64)

        # Hyphen-joined spoken Vietnamese phone
        r2 = detect(make_seq(["không-chín-tám-bảy-sáu-năm-bốn-ba-hai-một"]))
        self.assertEqual([r["kind"] for r in r2], ["phone"])

        # Bilingual English spoken phone
        r3 = detect(make_seq("zero|nine|eight|seven|six|five|four|three|two|one"))
        self.assertEqual([r["kind"] for r in r3], ["phone"])

        # Decomposed Unicode NFD Vietnamese (common on macOS / some ASR tokenizers)
        nfd_tokens = [
            unicodedata.normalize("NFD", t)
            for t in "không|chín|tám|bảy|sáu|năm|bốn|ba|hai|một".split("|")
        ]
        r4 = detect(make_seq(nfd_tokens))
        self.assertEqual([r["kind"] for r in r4], ["phone"])

    def test_single_token_asr_corruption_recovery_and_opt_out(self):
        # Known phonetic confusion: "chín" -> "chính"
        r1 = detect(make_seq("không|chính|tám|bảy|sáu|năm|bốn|ba|hai|một"))
        self.assertEqual([r["kind"] for r in r1], ["phone"])
        self.assertEqual(r1[0]["action"], "mask_and_review")
        self.assertIn("asr_phonetic_confusion_recovered", r1[0]["reasons"])

        # Arbitrary interior syllable corruption with valid 09 prefix
        r2 = detect(make_seq("không|chín|tám|bảy|sáu|phần|bốn|ba|hai|một"))
        self.assertEqual([r["kind"] for r in r2], ["phone"])
        self.assertEqual(r2[0]["action"], "mask_and_review")
        self.assertIn("asr_single_token_corruption_recovered", r2[0]["reasons"])

        # Can disable ASR corruption recovery cleanly
        cfg_off = RedactionConfig(entities=("phone",), allow_asr_corruption_recovery=False)
        self.assertEqual(detect_findings(make_seq("không|chín|tám|bảy|sáu|phần|bốn|ba|hai|một"), config=cfg_off), [])

        # Stop word between two unrelated runs MUST NOT merge
        self.assertEqual(detect(make_seq("0987|và|654321")), [])

        # Single-token corruption in 12-digit CCCD with valid province+gender prefix
        cccd = detect(make_seq("001298|phần|23456"))
        self.assertEqual([r["kind"] for r in cccd], ["cccd"])
        self.assertEqual(cccd[0]["action"], "mask_and_review")

    def test_opt_in_extended_dob_and_person_name_detectors(self):
        dob_words = make_seq("ngày|sinh|của|em|là|mười|lăm|tháng|tám|năm|1998")
        # Not triggered in default entities
        self.assertEqual(detect(dob_words), [])
        # Triggered when opted in
        dob_res = detect(dob_words, entities=("dob",))
        self.assertEqual([r["kind"] for r in dob_res], ["dob"])
        self.assertTrue(dob_res[0]["action"].startswith("mask"))

        # Slash date after DOB cue
        dob_slash = detect(make_seq("sinh|ngày|15/08/1998"), entities=("dob",))
        self.assertEqual([r["kind"] for r in dob_slash], ["dob"])

        # Normal calendar date NOT flagged as DOB
        self.assertEqual(detect(make_seq("hôm|nay|ngày|15|12|2026"), entities=("dob",)), [])

        # Opt-in person name cue -> always action="review"
        name_words = make_seq("họ|và|tên|là|Nguyễn|Văn|An|ạ")
        self.assertEqual(detect(name_words), [])
        name_res = detect(name_words, entities=("person_name",))
        self.assertEqual([r["kind"] for r in name_res], ["person_name"])
        self.assertEqual(name_res[0]["action"], "review")
        self.assertEqual(name_res[0]["token_count"], 3)

    def test_energy_aware_snap_to_silence_and_click_reduction(self):
        rate = 8000
        nframes = rate * 2
        arr = array("h", [0] * nframes)
        # Active speech tone from 0.45s to 1.25s; quiet before 0.45s and after 1.25s
        for i in range(int(0.45 * rate), int(1.25 * rate)):
            arr[i] = int(round(12000 * math.sin(2.0 * math.pi * 360.0 * i / rate)))
        raw = arr.tobytes()

        # ASR span drifts inward: [0.52s, 1.18s], pad=0 -> misses 70ms at each end
        finding = [{"start": 0.52, "end": 1.18, "action": "mask"}]
        _, ranges_no_snap = mask_pcm16(raw, rate, 1, finding, pad=0.0, snap_to_silence=False)
        masked_snap, ranges_snap = mask_pcm16(
            raw, rate, 1, finding, pad=0.0, snap_to_silence=True, max_snap_ms=120.0
        )

        # Snap expands strictly outward to cover [0.45s, 1.25s] silence valleys
        self.assertLessEqual(ranges_snap[0][0], int(0.45 * rate))
        self.assertGreaterEqual(ranges_snap[0][1], int(1.25 * rate))
        self.assertLess(ranges_snap[0][0], ranges_no_snap[0][0])
        self.assertGreater(ranges_snap[0][1], ranges_no_snap[0][1])

        ver_snap = analyze_audio_masking(raw, masked_snap, rate, 1, ranges_snap, mask_mode=MaskMode.SILENCE)
        self.assertTrue(ver_snap.silence_zero_verified)
        self.assertEqual(len(ver_snap.boundary_warnings), 0)

        # Outer anti-click fade measurably lowers boundary discontinuity jump
        masked_hard, r_hard = mask_pcm16(raw, rate, 1, finding, pad=0.0, fade_ms=0.0)
        masked_fade, r_fade = mask_pcm16(raw, rate, 1, finding, pad=0.0, fade_ms=12.0)
        ver_hard = analyze_audio_masking(raw, masked_hard, rate, 1, r_hard)
        ver_fade = analyze_audio_masking(raw, masked_fade, rate, 1, r_fade)
        self.assertLess(ver_fade.max_boundary_jump_ratio, ver_hard.max_boundary_jump_ratio)

    def test_wav_inspect_cli_valid_and_incompatible(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            good_wav = tmp / "good.wav"
            with wave.open(str(good_wav), "wb") as w:
                w.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
                w.writeframes(pack("<h", 4000) * 16000)

            res = run_cli("inspect", str(good_wav))
            info = json.loads(res.stdout)
            self.assertTrue(info["valid_wav"])
            self.assertTrue(info["pcm16_compatible"])
            self.assertEqual(info["framerate_hz"], 16000)
            self.assertEqual(len(info["sha256"]), 64)

            # 8-bit WAV -> exit code 2 with ffmpeg conversion hint
            wav8 = tmp / "eight_bit.wav"
            with wave.open(str(wav8), "wb") as w:
                w.setparams((1, 1, 8000, 8000, "NONE", "not compressed"))
                w.writeframes(b"\x80" * 8000)
            res8 = run_cli("inspect", str(wav8), check=False)
            self.assertEqual(res8.returncode, 2)
            info8 = json.loads(res8.stdout)
            self.assertFalse(info8["pcm16_compatible"])
            self.assertIn("ffmpeg", info8["conversion_hint"])

            # Non-WAV file -> clean valid_wav=False
            bad = tmp / "not_a_wav.wav"
            bad.write_bytes(b"not riff data")
            info_bad = inspect_wav(bad)
            self.assertFalse(info_bad["valid_wav"])

    def test_blind_audit_metrics_and_cli_and_stress_tests(self):
        sheet_a = [
            {"span_id": "S1", "audible_leak": True, "boundary_warning_present": True},
            {"span_id": "S2", "audible_leak": False, "boundary_warning_present": False},
            {"span_id": "S3", "audible_leak": True, "boundary_warning_present": True},
            {"span_id": "S4", "audible_leak": False, "boundary_warning_present": False},
            {"span_id": "S5", "audible_leak": False, "boundary_warning_present": False},
        ]
        sheet_b = [
            {"span_id": "S1", "audible_leak": True},
            {"span_id": "S2", "audible_leak": True},
            {"span_id": "S3", "audible_leak": True},
            {"span_id": "S4", "audible_leak": False},
            {"span_id": "S5", "audible_leak": False},
        ]
        m = compute_blind_audit_metrics(sheet_a, sheet_b)
        self.assertEqual(m["span_count"], 5)
        self.assertEqual(m["conservative_union_leak_rate"], 0.6)  # S1, S2, S3
        self.assertEqual(m["unanimous_leak_rate"], 0.4)           # S1, S3
        self.assertEqual(m["exact_agreement_rate"], 0.8)
        self.assertGreater(m["cohens_kappa"], 0.5)
        self.assertAlmostEqual(m["boundary_warning_recall_on_leaks"], 2 / 3, places=3)

        # CLI audit-score
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            pa, pb = tmp / "a.json", tmp / "b.json"
            pa.write_text(json.dumps(sheet_a), encoding="utf-8")
            pb.write_text(json.dumps(sheet_b), encoding="utf-8")
            out = run_cli("audit-score", str(pa), str(pb))
            parsed = json.loads(out.stdout)
            self.assertEqual(parsed["conservative_union_leak_rate"], 0.6)

        # WER stress test & silence snap A/B
        wer = run_asr_wer_stress_test()
        self.assertTrue(all(row["no_overlapping_flag_rate"] == 0.0 for row in wer))
        snap_ab = compare_snap_to_silence()
        self.assertGreater(
            snap_ab["without_snap"]["acoustic_leakage_rate"],
            snap_ab["with_snap"]["acoustic_leakage_rate"],
        )
        self.assertEqual(snap_ab["with_snap"]["acoustic_leakage_rate"], 0.0)

    def test_empty_inputs_zero_duration_words_and_upgraded_html_reviewer(self):
        self.assertEqual(detect([]), [])
        zero_dur = [Word("0987654321", 1.0, 1.0, 0.95)]
        res = detect(zero_dur)
        self.assertEqual([r["kind"] for r in res], ["phone"])

        html = generate_review_html({"state": "review_required", "findings": res})
        self.assertIn("default-src 'none'", html)
        self.assertIn("connect-src 'none'", html)
        self.assertIn("buildSimulatedBuffer", html)
        self.assertIn("importDecisionsFile", html)
        self.assertIn("undoBtn", html)
        self.assertNotIn("0987654321", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
