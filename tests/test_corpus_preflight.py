"""Acceptance tests: privacy-safe preflight before external timestamp evaluation."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.test_review_safety import cli

SCHEMA = "vpqa.corpus.1"


def row(idx, *, role="synthetic", split="test", speaker=None):
    data = {
        "case_id": f"private_case_{idx}",
        "speaker_id": speaker or f"private_slot_{idx}",
        "role": role, "split": split, "duration": 2,
        "words": [{"text": f"unexported_word_{idx}", "start": .1, "end": .8, "confidence": .9}],
        "ground_truth": [],
    }
    if role != "synthetic":
        data["source_pcm_sha256"] = hashlib.sha256(f"fixture_{idx}".encode()).hexdigest()
        data["rights_reviewed"] = True
    if role == "public_speech_control":
        data["negative_screened"] = True
    if role == "consented_targeted":
        data["fictitious_identifiers_only"] = True
        data["ground_truth"] = [{"start": .1, "end": .8, "kind": "phone"}]
    return data


class TestCorpusPreflight(unittest.TestCase):
    def prepare(self, tmp, *rows):
        path = tmp / "private_manifest_name.json"
        path.write_text(json.dumps({"schema_version": SCHEMA, "cases": list(rows)}), encoding="utf-8")
        return path

    def run_check(self, *rows):
        with TemporaryDirectory() as d:
            manifest = self.prepare(Path(d), *rows)
            return cli("corpus-check", manifest)

    def check_rejected(self, result, code):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(code, result.stderr)
        self.assertNotIn("private_", result.stderr)
        self.assertNotIn("unexported", result.stderr)

    def test_preflight_returns_only_aggregate_counts_and_no_audio_claim(self):
        rows = [row(1, split="dev"), row(2, role="public_speech_control"), row(3, role="consented_targeted")]
        result = self.run_check(*rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["case_count"], 3)
        self.assertEqual(data["by_role"]["consented_targeted"]["test"]["annotated_spans"], 1)
        self.assertIs(data["audio_read"], False)
        self.assertIs(data["real_speech_measured"], False)
        self.assertIs(data["rights_or_identity_verified"], False)
        for token in ["private_case", "private_slot", "unexported_word", rows[1]["source_pcm_sha256"]]:
            self.assertNotIn(token, result.stdout)

    def test_same_speaker_identifier_cannot_straddle_splits_even_across_roles(self):
        a = row(1, split="dev", speaker="private_speaker_A")
        b = row(2, role="public_speech_control", speaker=" ＰＲＩＶＡＴＥ_speaker_a ")
        self.check_rejected(self.run_check(a, b), "speaker_across_splits")

    def test_duplicate_pcm_and_timed_replay_are_detected_independently(self):
        a = row(1, role="public_speech_control")
        b = row(2, role="consented_targeted")
        b["source_pcm_sha256"] = a["source_pcm_sha256"].upper()
        self.check_rejected(self.run_check(a, b), "duplicate_pcm_digest")
        b["source_pcm_sha256"] = "ab" * 32
        b["words"] = deepcopy(a["words"])
        b["words"][0]["text"] = "  UNEXPORTED_WORD_1  "
        self.check_rejected(self.run_check(a, b), "duplicate_timed_replay")

    def test_refuses_duplicate_case_ids(self):
        a, b = row(1), row(2)
        b["case_id"] = a["case_id"].upper()
        self.check_rejected(self.run_check(a, b), "duplicate_case_id")

    def test_public_controls_must_have_no_sensitive_ground_truth(self):
        a = row(1, role="public_speech_control")
        a["ground_truth"] = [{"start": .1, "end": .8, "kind": "phone"}]
        self.check_rejected(self.run_check(a), "public_control_positive")

    def test_required_provenance_attestations_are_strict_booleans(self):
        a = row(1, role="public_speech_control")
        a["negative_screened"] = "true"
        self.check_rejected(self.run_check(a), "public_control_not_screened")
        a["negative_screened"] = True
        del a["source_pcm_sha256"]
        self.check_rejected(self.run_check(a), "missing_pcm_digest")
        b = row(2, role="consented_targeted")
        b["rights_reviewed"] = False
        self.check_rejected(self.run_check(b), "rights_not_attested")
        b["rights_reviewed"] = True
        b["fictitious_identifiers_only"] = 1
        self.check_rejected(self.run_check(b), "targeted_not_fictitious")

    def test_bad_timestamps_or_unknown_metadata_are_not_silently_discarded(self):
        a = row(1)
        a["words"][0]["end"] = 20
        self.check_rejected(self.run_check(a), "invalid_word_interval")
        a["words"][0]["end"] = .8
        a["private_key"] = "unexported metadata"
        self.check_rejected(self.run_check(a), "unexpected_case_field")

    def test_eval_validates_whole_manifest_before_filtering_and_does_not_pool_roles(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            a, b, c = row(1, split="dev"), row(2, role="public_speech_control"), row(3, role="consented_targeted")
            out = tmp / "summary.json"
            manifest = self.prepare(tmp, a, b, c)
            mixed = cli("eval", "--corpus", manifest, "--json-out", out)
            self.check_rejected(mixed, "select_role")
            self.assertFalse(out.exists())
            result = cli("eval", "--corpus", manifest, "--role", "consented_targeted", "--split", "test",
                         "--json-out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["corpus_input"]["role"], "consented_targeted")
            self.assertEqual(data["corpus_input"]["split"], "test")
            self.assertEqual(data["multi_entity_vietnamese"]["case_count"], 1)
            self.assertEqual(data["multi_entity_vietnamese"]["audio_evidence"], "none")
            self.assertFalse(data["multi_entity_vietnamese"]["real_speech_measured"])
            self.assertNotIn("unexported_word", out.read_text(encoding="utf-8"))
            a["speaker_id"] = c["speaker_id"]
            manifest = self.prepare(tmp, a, b, c)
            rejected = cli("eval", "--corpus", manifest, "--role", "consented_targeted", "--split", "test")
            self.check_rejected(rejected, "speaker_across_splits")

    def test_public_negative_only_evaluation_has_no_positive_recall(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            manifest = self.prepare(tmp, row(1, role="public_speech_control"))
            output = tmp / "results.json"
            result = cli("eval", "--corpus", manifest, "--json-out", output)
            self.assertEqual(result.returncode, 0, result.stderr)
            scores = json.loads(output.read_text(encoding="utf-8"))["multi_entity_vietnamese"]
            self.assertEqual(scores["gt_sensitive_spans"], 0)
            self.assertIsNone(scores["full_coverage_recall"])
            self.assertIsNone(scores["uncovered_span_rate"])
            self.assertIn("N/A", result.stdout)

    def test_legacy_replay_is_unverified_and_arbitrary_categories_do_not_leak(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            a = row(1)
            a.pop("role")
            a["category"] = "unexported_category"
            manifest, out = tmp / "legacy.json", tmp / "result.json"
            manifest.write_text(json.dumps([a]), encoding="utf-8")
            result = cli("eval", "--corpus", manifest, "--json-out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = out.read_text(encoding="utf-8")
            meta = json.loads(payload)["corpus_input"]
            self.assertEqual(meta["preflight"], "legacy_unverified")
            self.assertNotIn("unexported_category", payload)
