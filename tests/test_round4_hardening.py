"""Round-4 regression tests: numeric hardening, word-replay types, CLI package facade."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_review_and_cli import write_tone_wav

from voice_privacy_qa.audio import mask_pcm16, render_frame_mask
from voice_privacy_qa.models import Finding, MaskMode, RedactionConfig, ReviewDecision, parse_words_json

REPO_ROOT = Path(__file__).resolve().parent.parent
REDACT_PY = REPO_ROOT / "redact.py"


class TestNumericHardening(unittest.TestCase):
    def test_config_rejects_non_finite_numbers(self):
        cases = (
            {"max_gap": math.nan}, {"pad_before": math.inf}, {"pad_after": -math.inf},
            {"fade_ms": math.nan}, {"max_snap_ms": math.inf},
            {"beep_freq_hz": math.inf}, {"beep_dbfs": math.nan},
            {"noise_dbfs": -math.inf}, {"context_window_seconds": math.nan},
            {"low_confidence_threshold": math.nan},
        )
        for kw in cases:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                RedactionConfig(**kw)

    def test_config_rejects_bad_context_window_words_and_bools(self):
        for kw in (
            {"context_window_words": 0}, {"context_window_words": 2.5},
            {"context_window_words": True}, {"pad_before": True},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                RedactionConfig(**kw)

    def test_finding_and_decision_reject_non_finite_timestamps(self):
        with self.assertRaises(ValueError):
            Finding(start=0.0, end=math.nan, kind="phone", action="mask")
        with self.assertRaises(ValueError):
            Finding(start=0.0, end=0.5, kind="phone", action="mask", score=math.inf)
        with self.assertRaises(ValueError):
            ReviewDecision(start=math.inf, end=2.0)
        with self.assertRaises(ValueError):
            ReviewDecision(start=0.0, end=0.5, pad_before=math.nan)

    def test_audio_render_rejects_non_finite_tuning(self):
        raw = bytes(3200)  # 0.1 s, 16 kHz mono
        spans = [{"start": 0.01, "end": 0.05, "action": "mask"}]
        for kw in (
            {"beep_freq_hz": math.nan}, {"beep_freq_hz": math.inf},
            {"noise_dbfs": math.nan}, {"beep_dbfs": math.nan},
            {"fade_ms": math.nan}, {"pad": math.nan}, {"max_snap_ms": math.inf},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                mask_pcm16(raw, 16000, 1, spans, mode=MaskMode.BEEP, **kw)
        with self.assertRaises(ValueError):
            render_frame_mask(
                raw, 16000, 1, [], default_mode=MaskMode.SILENCE, fade_ms=math.nan
            )


class TestWordReplayTypeSafety(unittest.TestCase):
    def test_non_numeric_json_values_raise_valueerror(self):
        cases = (
            '[{"text":"x","start":null,"end":0.5}]',
            '[{"text":"x","start":true,"end":0.5}]',
            '[{"text":"x","start":{},"end":0.5}]',
            '[{"text":"x","start":0.0,"end":"nan"}]',
            '[{"text":123,"start":0.0,"end":0.5}]',
            '[{"text":"x","start":0.0,"end":0.5,"confidence":null}]',  # valid: null -> None
        )
        for raw in cases[:-1]:
            with self.subTest(raw=raw), self.assertRaises(ValueError) as ctx:
                parse_words_json(raw)
            self.assertIn("Word entry at index 0", str(ctx.exception))
        parsed = parse_words_json(cases[-1])
        self.assertIsNone(parsed[0].confidence)

    def test_cli_reports_bad_replay_type_without_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            wav = tmp / "clip.wav"
            write_tone_wav(wav, seconds=1.0)
            words = tmp / "clip.words.json"
            words.write_text('[{"text":"x","start":null,"end":0.5}]', encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(REDACT_PY), "redact", str(wav),
                 str(tmp / "out.wav"), "--words", str(words), "--report", str(tmp / "report.json")],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 2)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("Word entry at index 0", res.stderr)
            self.assertFalse((tmp / "out.wav").exists())


class TestCliPackageFacade(unittest.TestCase):
    def test_facade_reexports_every_legacy_name(self):
        from voice_privacy_qa import cli

        for name in cli.__all__:
            self.assertTrue(hasattr(cli, name), name)
        self.assertTrue(cli.__file__.replace("\\", "/").endswith("/voice_privacy_qa/cli/__init__.py"))

    def test_parser_exposes_all_subcommands(self):
        from voice_privacy_qa.cli import SUBCOMMANDS, build_parser

        parser = build_parser()
        actions = [a for a in parser._actions if hasattr(a, "choices") and a.dest == "command"]
        self.assertEqual(set(actions[0].choices), set(SUBCOMMANDS))
        self.assertEqual(len(SUBCOMMANDS), 11)

    def test_cli_module_invocation_still_works(self):
        res = subprocess.run(
            [sys.executable, "-m", "voice_privacy_qa", "--version"],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("voice-privacy-qa", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
