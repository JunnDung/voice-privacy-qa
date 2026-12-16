"""End-to-end coverage for clustered uncertainty without reading any WAV."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from tests.test_blind_audit import ANSWER_SCHEMA, KEY_SCHEMA, cli, event, key, put, sheet, A, B


def code(prefix, i):
    """Opaque fixture codes made only of letters, distinct across the two forms."""
    return prefix + "".join(chr(97 + (i // (26 ** j)) % 26) for j in range(4)) + "abcdefg"


def fixture(*, clusters=20, unequal=False, all_zero=False, same_speaker=False):
    manifest = {"schema": KEY_SCHEMA, "evidence": "synthetic_practice", "clips": []}
    a, b = [{"schema": ANSWER_SCHEMA, "answers": []} for _ in range(2)]
    for i in range(clusters):
        detected = i < clusters // 2 and not all_zero
        span_count = 3 if unequal and detected else 5 if not unequal else 1
        ranges = [[20 * j, 20 * j + 9] for j in range(span_count)]
        manifest["clips"].append({
            "a_code": code("a", i), "b_code": code("b", i), "rate": 100, "frames": 200,
            "digit_spans": ranges, "ordinary_spans": [],
            "speaker_cluster": f"private_spk_{0 if same_speaker else i}",
        })
        # Both sets are fixed. Duplicated A/B marker events cannot increase the numerator.
        marks = [event("digit", (lo + 1) / 100) for lo, _ in ranges] if detected else []
        a["answers"].append({"clip": code("a", i), "complete": True, "events": marks})
        b["answers"].append({"clip": code("b", i), "complete": True, "events": marks})
    return manifest, a, b


def balanced_seed_oracle(good_spans, missed_spans):
    """Independent two-type oracle: each draw is a 20-trial coin experiment."""
    rng = Random(20261216)
    cluster_hits = sorted(sum(rng.random() >= .5 for _ in range(20)) for _ in range(4000))
    values = []
    for k in (cluster_hits[100], cluster_hits[3900]):
        hits, misses = k * good_spans, (20 - k) * missed_spans
        values.append(round(hits / (hits + misses), 6))
    return values


class TestSpeakerBootstrap(unittest.TestCase):
    def audit(self, manifest, a, b):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            files = [put(tmp / fn, payload) for fn, payload in zip(("key.json", "a.json", "b.json"), (manifest, a, b))]
            status, report, errors = cli("audit-score", files[1], files[2], "--blind-key", files[0])
            self.assertEqual(status, 0, errors)
            self.assertNotIn("private_spk_", report)
            payload = json.loads(report)
            self.assertTrue("digit_span_uncertainty" in payload)
            return payload

    def test_many_markers_are_not_counted_as_independent_speakers(self):
        payload = self.audit(*fixture(same_speaker=True))
        u = payload["digit_span_uncertainty"]
        self.assertEqual((u["numerator"], u["denominator"]), (50, 100))
        self.assertEqual(u["declared_cluster_count"], 1)
        self.assertEqual(u["status"], "insufficient_speaker_clusters")
        self.assertIsNone(u["interval_95"])

    def test_ratio_of_span_totals_and_fixed_seed_keep_whole_clusters(self):
        manifest, a, b = fixture(unequal=True)
        u = self.audit(manifest, a, b)["digit_span_uncertainty"]
        self.assertEqual(u["status"], "exploratory_interval")
        self.assertEqual((u["numerator"], u["denominator"], u["point_rate"]), (30, 40, .75))
        self.assertEqual(u["declared_cluster_count"], 20)
        self.assertEqual(u["method"], "percentile_bootstrap_speaker_cluster")
        self.assertEqual(u["bootstrap_draws"], 4000)
        self.assertEqual(u["interval_95"], balanced_seed_oracle(3, 1))
        manifest["clips"].reverse()
        a["answers"].reverse()
        self.assertEqual(u, self.audit(manifest, a, b)["digit_span_uncertainty"])

    def test_balanced_example_clusters_not_spans_set_interval_width(self):
        u = self.audit(*fixture())["digit_span_uncertainty"]
        self.assertEqual(u["point_rate"], .5)
        self.assertEqual(u["interval_95"], balanced_seed_oracle(5, 5))
        self.assertGreaterEqual(u["interval_95"][1] - u["interval_95"][0], .36)
        self.assertEqual(u["sampling_unit"], "declared_speaker_cluster")

    def test_missing_cluster_is_not_guessed_and_form_does_not_disclose_cluster(self):
        manifest, a, b = fixture()
        manifest["clips"][0].pop("speaker_cluster")
        u = self.audit(manifest, a, b)["digit_span_uncertainty"]
        self.assertEqual(u["status"], "missing_speaker_clusters")
        self.assertEqual(u["declared_cluster_count"], 19)
        self.assertIsNone(u["interval_95"])
        with TemporaryDirectory() as d:
            private = put(Path(d) / "key.json", manifest)
            code_, result, err = cli("audit-form", private, "--listener", "A")
            self.assertEqual(code_, 0, err)
            self.assertNotIn("private_spk_", result)
            self.assertNotIn("speaker_cluster", result)

    def test_zero_hits_or_zero_denominator_cannot_display_zero_width_interval(self):
        result = self.audit(*fixture(all_zero=True))
        self.assertEqual(result["digit_span_uncertainty"]["status"], "degenerate_observations")
        self.assertIsNone(result["digit_span_uncertainty"]["interval_95"])
        self.assertIs(result["real_speech_measured"], False)
        manifest = key()
        manifest["clips"][0]["digit_spans"] = []
        u = self.audit(manifest, sheet(A), sheet(B))["digit_span_uncertainty"]
        self.assertEqual(u["status"], "no_target_spans")
        self.assertIsNone(u["point_rate"])

    def test_cluster_aliases_normalize_and_listeners_still_cannot_submit_them(self):
        manifest, a, b = fixture()
        manifest["clips"][1]["speaker_cluster"] = " PRIVATE_SPK_0 "
        u = self.audit(manifest, a, b)["digit_span_uncertainty"]
        self.assertEqual(u["declared_cluster_count"], 19)
        self.assertEqual(u["status"], "insufficient_speaker_clusters")
        with TemporaryDirectory() as d:
            tmp = Path(d)
            a = deepcopy(a)
            a["answers"][0]["speaker_cluster"] = "do-not-export"
            kp, pa, pb = [put(tmp / fn, val) for fn, val in zip(("key.json", "a.json", "b.json"), (manifest, a, b))]
            code_, text, err = cli("audit-score", pa, pb, "--blind-key", kp)
            self.assertEqual(code_, 2)
            self.assertIn("invalid_answer_row", err)
            self.assertNotIn("do-not-export", err + text)
