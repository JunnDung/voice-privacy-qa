"""No real voices or phone numbers: all WAV inputs here are PCM markers."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import benchmark
import corpus_intake as intake


class CorpusIntake(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "private-manifest-marker.json"
        self.rows = intake.make_plan()

    def save(self):
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8")

    def mock_wav(self, index, reverse=False):
        path = self.root / self.rows[index]["wav"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as sound:
            sound.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            sound.writeframes(struct.pack("<h", (-1 if reverse else 1) * (index + 101)) * 8000)
        return path

    def annotate(self, index):
        row = self.rows[index]
        if row["case"] in intake.POSITIVE_CASES:
            row["spans"] = [[.30, .70]]
            row["ordinary"] = [[.0, .25], [.75, 1.]]
        else:
            row["spans"] = []
            row["ordinary"] = [[.0, 1.]]
        return self.mock_wav(index)

    def small(self):
        self.rows = [self.rows[i] for i in (0, 7, 30, 37)]
        for i in range(len(self.rows)):
            self.annotate(i)
        self.save()

    def invoke(self, *args):
        return subprocess.run([sys.executable, intake.__file__, *map(str, args)],
                              capture_output=True, text=True)

    def test_plan_is_balanced_and_nothing_is_prelabelled(self):
        result = self.invoke("plan", "--out", self.manifest)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.manifest.read_text()), self.rows)
        self.assertEqual(len({row["wav"] for row in self.rows}), 60)
        self.assertTrue(all(row["spans"] is None for row in self.rows))
        for split in intake.SPLITS:
            group = [row for row in self.rows if row["split"] == split]
            self.assertEqual(len(group), 30)
            self.assertEqual(len({row["speaker"] for row in group}), 3)
            self.assertEqual(sum(row["case"] in intake.POSITIVE_CASES for row in group), 20)
        same = self.manifest.read_bytes()
        duplicate = self.invoke("plan", "--out", self.manifest)
        self.assertEqual(duplicate.returncode, 2)
        self.assertEqual(same, self.manifest.read_bytes())

    def test_unlabeled_is_not_counted_as_a_negative_and_incomplete_exit(self):
        self.mock_wav(0)
        self.save()
        result = self.invoke("check", "--manifest", self.manifest, "--consented")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout)
        self.assertEqual(report["issue_row_counts"], {"missing_wav": 59, "pending_phone_labels": 60})
        self.assertEqual(report["splits"]["tune"]["readable_pcm16_wavs"], 1)
        self.assertEqual(report["splits"]["tune"]["negative_ready_clips"], 0)
        self.assertNotIn("private_manifest_row_positions_1_based", report)
        self.assertFalse(report["basic_benchmark_intake_ready"])
        self.assertFalse(report["target_sixty_clip_plan_met"])
        self.assertFalse(report["asr_used"])

    def test_small_valid_manifest_matches_benchmark_and_report_is_scrubbed(self):
        self.small()
        for split in intake.SPLITS:
            clips, _, count = benchmark.validate_corpus(self.manifest, split)
            self.assertEqual((len(clips), count), (2, 1))
        before = {p: p.read_bytes() for p in self.root.rglob("*.wav")}
        result = self.invoke("check", "--manifest", self.manifest, "--consented")
        self.assertEqual(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertTrue(report["basic_benchmark_intake_ready"])
        self.assertFalse(report["target_sixty_clip_plan_met"])
        self.assertFalse(report["consent_speaker_identity_or_label_accuracy_verified"])
        for value in (self.root.name, "private-manifest-marker", "t01", "h01", ".wav"):
            self.assertNotIn(value, result.stdout + result.stderr)
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_full_valid_manifest_meets_plan(self):
        for index in range(len(self.rows)):
            self.annotate(index)
        self.save()
        report = intake.summarize(self.manifest)
        self.assertTrue(report["basic_benchmark_intake_ready"])
        self.assertTrue(report["target_sixty_clip_plan_met"])
        for group in report["splits"].values():
            self.assertEqual(group["positive_ready_clips"], 20)
            self.assertEqual(group["negative_ready_clips"], 10)
            self.assertEqual(group["ready_clips_with_ordinary_labels"], 30)
            self.assertEqual(group["ready_audio_seconds"], 30)

    def test_detects_duplicate_pcm_and_reused_speaker_slots(self):
        self.small()
        a, b = (self.root / self.rows[i]["wav"] for i in (0, 2))
        shutil.copyfile(a, b)
        self.rows[2]["speaker"] = " " + self.rows[0]["speaker"].upper() + " "
        self.save()
        report = intake.summarize(self.manifest, local_row_hints=True)
        self.assertEqual(report["duplicate_pcm_group_count"], 1)
        self.assertEqual(report["cross_split_speaker_slot_count"], 1)
        self.assertEqual(report["issue_row_counts"], {"duplicate_pcm": 2, "speaker_across_splits": 3})
        self.assertEqual(report["private_manifest_row_positions_1_based"]["duplicate_pcm"], [1, 3])
        self.assertFalse(report["basic_benchmark_intake_ready"])

    def test_detects_positive_case_with_accidentally_empty_labels(self):
        self.small()
        self.rows[0]["spans"] = []
        self.rows[0].pop("ordinary")
        self.save()
        report = intake.summarize(self.manifest)
        self.assertEqual(report["issue_row_counts"], {"case_label_conflict": 1})
        self.assertEqual(report["splits"]["tune"]["negative_ready_clips"], 1)

    def test_detects_wrong_bounds_overlapping_labels_and_invalid_audio(self):
        self.small()
        self.rows[0]["ordinary"] = [[.5, .9]]
        self.rows[2]["spans"] = [[.30, 1.1]]
        (self.root / self.rows[1]["wav"]).write_bytes(b"not RIFF")
        self.save()
        report = intake.summarize(self.manifest)
        self.assertEqual(report["issue_row_counts"], {"invalid_ordinary_labels": 1,
                                                       "invalid_or_unreadable_wav": 1,
                                                       "invalid_phone_labels": 1})

    def test_outside_reference_not_read_and_windows_drive_rejected(self):
        self.small()
        self.rows[0]["wav"] = "../private-secret-marker.wav"
        self.rows[1]["wav"] = "D:/private-secret-marker.wav"
        self.save()
        result = self.invoke("check", "--manifest", self.manifest, "--consented")
        self.assertEqual(json.loads(result.stdout)["issue_row_counts"], {"invalid_wav_reference": 2})
        self.assertNotIn("private-secret-marker", result.stdout + result.stderr)

    def test_manifest_with_utf8_bom_and_optional_case_is_accepted(self):
        self.small()
        for row in self.rows:
            row.pop("case")
            row.pop("ordinary")
        self.manifest.write_text(json.dumps(self.rows), encoding="utf-8-sig")
        report = intake.summarize(self.manifest)
        self.assertTrue(report["basic_benchmark_intake_ready"])
        self.assertFalse(report["target_sixty_clip_plan_met"])
        self.assertEqual(report["splits"]["holdout"]["ready_clips_by_case"], {"unspecified": 2})
        self.assertEqual(report["splits"]["holdout"]["ready_clips_with_ordinary_labels"], 0)

    def test_explicit_pending_ordinary_annotation_not_treated_as_zero(self):
        self.small()
        del self.rows[0]["ordinary"]
        self.rows[2]["ordinary"] = None
        self.save()
        report = intake.summarize(self.manifest)
        self.assertEqual(report["issue_row_counts"], {"invalid_ordinary_labels": 1})
        self.assertEqual(report["splits"]["tune"]["ready_clips_with_ordinary_labels"], 1)

    def test_limits_manifest_size_and_row_count_without_parsing_wavs(self):
        self.manifest.write_bytes(b" " * (intake.MAX_MANIFEST_BYTES + 1))
        with self.assertRaisesRegex(intake.IntakeError, "2 MiB"):
            intake.load_manifest(self.manifest)
        self.rows = [self.rows[0]] * (intake.MAX_ROWS + 1)
        self.save()
        with self.assertRaisesRegex(intake.IntakeError, "512-row"):
            intake.load_manifest(self.manifest)

    def test_absent_consent_typo_and_duplicate_fields_keep_stderr_clean(self):
        self.manifest.write_text('[{"wav":"private-secret-marker", "wav":"other"}]')
        for args in (("check", "--manifest", self.manifest),
                     ("check", "--manifest", self.manifest, "--consented"),
                     ("check", "--manifest", self.manifest, "--consented", "private-bad-cli-marker")):
            result = self.invoke(*args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("private-", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
