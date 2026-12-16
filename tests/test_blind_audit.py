"""Contract tests for blind, timestamp-only listening QA on finalized v0.3 clips."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from voice_privacy_qa.cli import main

KEY_SCHEMA = "vpqa.blind-key.1"
ANSWER_SCHEMA = "vpqa.blind-answers.1"
A = ("azrblkagklof", "bmsgzpmgjlhk")
B = ("qrwiftpmpezx", "mnlgawrpstuv")


def key():
    return {
        "schema": KEY_SCHEMA, "evidence": "synthetic_practice",
        "clips": [
            {"a_code": A[0], "b_code": B[0], "rate": 100, "frames": 200,
             "digit_spans": [[29, 58], [90, 105]], "ordinary_spans": [[120, 145]]},
            {"a_code": A[1], "b_code": B[1], "rate": 100, "frames": 100,
             "digit_spans": [], "ordinary_spans": [[20, 70]]},
        ],
    }


def event(kind, time):
    return {"kind": kind, "time": time}


def sheet(clip_codes, first=(), second=()):
    return {"schema": ANSWER_SCHEMA, "answers": [
        {"clip": code, "complete": True, "events": list(events)}
        for code, events in zip(clip_codes, (first, second))
    ]}


def put(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return path


def cli(*args):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            status = main([str(a) for a in args])
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


class TestBlindAudit(unittest.TestCase):
    def test_forms_do_not_reveal_coordinator_data(self):
        with TemporaryDirectory() as d:
            private = put(Path(d) / "private-key.json", key())
            for listener, expected in (("A", A), ("B", B)):
                code, stdout, stderr = cli("audit-form", private, "--listener", listener)
                self.assertEqual(code, 0, stderr)
                payload = json.loads(stdout)
                self.assertEqual(set(payload), {"schema", "answers"})
                self.assertEqual(payload["schema"], ANSWER_SCHEMA)
                self.assertEqual({r["clip"] for r in payload["answers"]}, set(expected))
                for r in payload["answers"]:
                    self.assertEqual(set(r), {"clip", "complete", "events"})
                    self.assertIs(r["complete"], False)
                    self.assertEqual(r["events"], [])
                for secret in ("digit_spans", "ordinary_spans", "synthetic_practice", "rate", "frames"):
                    self.assertNotIn(secret, stdout)

    def run_score(self, manifest, a, b, *flags):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            k, pa, pb = (put(tmp / name, v) for name, v in zip(("key.json", "a.json", "b.json"), (manifest, a, b)))
            result = cli("audit-score", pa, pb, "--blind-key", k, "--json-out", tmp / "score.json", *flags)
            self.assertEqual((tmp / "score.json").exists(), result[0] == 0)
            return result

    def test_marker_counts_aggregate_and_keep_distinct_denominators(self):
        a = sheet(A, [event("digit", .29), event("digit", .42), event("digit", .58),
                      event("uncertain", 1), event("ordinary_loss", 1.3)], [event("digit", .3)])
        b = sheet(B, [event("digit", .54), event("digit", 1), event("ordinary_loss", 1.35)])
        # Same assigned items returned in a different listing order.
        b["answers"].reverse()
        code, stdout, stderr = self.run_score(key(), a, b)
        self.assertEqual(code, 0, stderr)
        data = json.loads(stdout)
        self.assertEqual(data["scope"], "synthetic_practice_only")
        self.assertIs(data["real_speech_measured"], False)
        self.assertIs(data["listener_independence_verified"], False)
        self.assertIs(data["audio_read"], False)
        self.assertEqual(data["digit_spans"], {
            "denominator": 2, "listener_a_reported": 1, "listener_b_reported": 2,
            "either_reported": 2, "both_reported": 1, "listener_a_uncertain": 1,
            "listener_b_uncertain": 0,
        })
        self.assertEqual(data["ordinary_spans"]["denominator"], 2)
        self.assertEqual(data["ordinary_spans"]["both_reported"], 1)
        self.assertEqual(data["negative_controls"]["listener_a_digit_reported"], 1)
        self.assertEqual(data["positive_clips_with_digit_outside_labels"]["listener_a"], 1)
        for secret in (*A, *B, "digit_spans_frames", "ordinary_loss_events"):
            self.assertNotIn(secret, stdout)

    def test_consented_mode_needs_strict_permission_and_never_claims_validation(self):
        manifest = key()
        manifest["evidence"] = "consented_targeted"
        for invalid in (None, "true", 1):
            manifest["consent_for_blind_listening"] = invalid
            code, _, err = self.run_score(manifest, sheet(A), sheet(B))
            self.assertEqual(code, 2)
            self.assertIn("consent_required", err)
        manifest["consent_for_blind_listening"] = True
        code, stdout, err = self.run_score(manifest, sheet(A), sheet(B))
        self.assertEqual(code, 0, err)
        report = json.loads(stdout)
        self.assertEqual(report["scope"], "submitted_blind_observations_unverified")
        self.assertIs(report["real_speech_measured"], False)

    def test_rejects_nonblind_duplicate_or_incomplete_inputs(self):
        a, b = sheet(A), sheet(B)
        bad = deepcopy(a)
        bad["answers"][0]["events"].append({"kind": "digit", "time": .4, "text": "DO_NOT_PRINT"})
        cases = [("invalid_event", bad, b), ("unknown_or_duplicate_clip", b, a)]
        bad = deepcopy(a)
        bad["answers"][0]["complete"] = "true"
        cases.append(("incomplete_clip", bad, b))
        bad = deepcopy(a)
        bad["answers"].pop()
        cases.append(("missing_clip_answers", bad, b))
        for expected, first, second in cases:
            with self.subTest(expected=expected):
                code, _, err = self.run_score(key(), first, second)
                self.assertEqual(code, 2)
                self.assertIn(expected, err)
                self.assertNotIn("DO_NOT_PRINT", err)

    def test_rejects_end_of_audio_and_bad_ground_truth(self):
        for invalid_time in (True, 2.0, -0.2, 10**200):
            with self.subTest(value=invalid_time):
                code, _, err = self.run_score(key(), sheet(A, [event("digit", invalid_time)]), sheet(B))
                self.assertEqual(code, 2)
                self.assertIn("event_outside_audio", err)
        manifest = key()
        manifest["clips"][0]["ordinary_spans"] = [[20, 40]]
        code, _, err = self.run_score(manifest, sheet(A), sheet(B))
        self.assertEqual(code, 2)
        self.assertIn("overlapping_truth", err)
        manifest["clips"][0]["ordinary_spans"] = []
        manifest["clips"][1]["a_code"] = A[0]
        code, _, err = self.run_score(manifest, sheet(A), sheet(B))
        self.assertEqual(code, 2)
        self.assertIn("duplicate_blind_code", err)

    def test_legacy_no_longer_coerces_string_false_or_counts_duplicate_id_once(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            pa = tmp / "a.json"
            pb = put(tmp / "b.json", [{"span_id": "span_a", "audible_leak": False}])
            for bad in (
                [{"span_id": "span_a", "audible_leak": "false"}],
                [{"span_id": "span_a", "audible_leak": True}, {"span_id": "span_a", "audible_leak": False}],
            ):
                code, _, err = cli("audit-score", put(pa, bad), pb)
                self.assertEqual(code, 2, err)
