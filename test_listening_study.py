from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
import wave

import benchmark as b
import listening_study as s
from redact import InputError, Word


class ListeningStudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = []
        for i in range(6):
            name = f"private-source-{i}.wav"
            with wave.open(str(self.root / name), "wb") as wav:
                wav.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes((i + 1, 29)) * 1000)
            rows.append({"wav": name, "speaker": f"private-speaker-{int(i >= 2)}",
                         "split": "holdout" if i >= 2 else "tune",
                         "spans": [[.25, .40], [.62, .78]] if i % 2 == 0 else []})
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        model = self.root / "model"
        model.mkdir()
        for name in ("model.bin", "config.json", "tokenizer.json"):
            (model / name).write_bytes(b"synthetic fake model")
        self.arg = Namespace(manifest=manifest, model_dir=model, lock=self.root / "pad.json",
                             output=self.root / "study", cold=False, synthetic=True)
        _, fingerprint, _ = b.validate_corpus(manifest, "holdout")
        s.put_json(self.arg.lock, dict(b.experiment(self.arg, fingerprint), pad_ms=0))

    def generate(self):
        asr = Mock(side_effect=[[Word("0987654321", .25, .40, .95)], [],
                                [Word("không chín tám bảy sáu năm bốn ba hai một", .62, .78, .9)], []])
        s.prepare(self.arg, asr, random.Random(2))
        self.assertEqual(asr.call_count, 4)
        d = self.arg.output
        return (s.read_json(d / "coordinator-only/key.json"),
                *(s.read_json(d / f"listener-{part}/answers.json") for part in s.LISTENERS))

    def fill(self, key, forms):
        for who, form in zip(s.LISTENERS, forms):
            for row in form["answers"]:
                pair = key["listeners"][who][row["clip"]]
                row["complete"] = True
                if pair == {"case": 0, "variant": "digits_only"}:
                    row["events"] = ([{"kind": "digit", "time": .3},
                                      {"kind": "digit", "time": .31},
                                      {"kind": "uncertain", "time": .65}] if who == "A"
                                     else [{"kind": "digit", "time": .65}])
                elif pair == {"case": 1, "variant": "vi_normalized"} and who == "B":
                    row["events"] = [{"kind": "digit", "time": .5}]

    def test_rendered_files_blind_and_sources_unchanged(self):
        originals = {f.name: f.read_bytes() for f in self.root.glob("*.wav")}
        key, a, b_form = self.generate()
        self.assertTrue(set(key["listeners"]["A"]).isdisjoint(key["listeners"]["B"]))
        for who, form in zip(s.LISTENERS, (a, b_form)):
            folder = self.arg.output / f"listener-{who}"
            text = (folder / "answers.json").read_text()
            self.assertTrue(all(x not in text for x in ("digits_only", "vi_normalized", "private-", "speaker", "spans")))
            self.assertEqual(len(list(folder.glob("*.wav"))), 8)
            items = [key["listeners"][who][row["clip"]] for row in form["answers"]]
            self.assertEqual({v["case"] for v in items[:4]}, {0, 1, 2, 3})
            self.assertTrue(all(x["case"] != y["case"] for x, y in zip(items, items[1:])))
            for row in form["answers"]:
                pair = key["listeners"][who][row["clip"]]
                with wave.open(str(folder / (row["clip"] + ".wav")), "rb") as wav:
                    pcm = wav.readframes(wav.getnframes())
                if pair["case"] == 0:
                    self.assertEqual(pcm[500:800], b"\0" * 300)
                if pair["case"] == 2:
                    val = pcm[1240:1560]
                    self.assertEqual(not any(val), pair["variant"] == "vi_normalized")
        self.assertEqual(originals, {f.name: f.read_bytes() for f in self.root.glob("*.wav")})

    def test_score_cli_reports_only_aggregate_and_does_not_overwrite(self):
        key, a, b_form = self.generate()
        self.fill(key, (a, b_form))
        paths = [self.root / (name + ".json") for name in ("first", "second", "report")]
        for path, form in zip(paths, (a, b_form)):
            s.put_json(path, form)
        argv = [sys.executable, s.__file__, "score", "--key",
                str(self.arg.output / "coordinator-only/key.json"), "--listener-a", str(paths[0]),
                "--listener-b", str(paths[1]), "--report", str(paths[2])]
        r = subprocess.run(argv, check=True, capture_output=True)
        self.assertFalse(r.stdout or r.stderr)
        first = paths[2].read_bytes()
        result = json.loads(first)
        self.assertEqual(result["scope"], "synthetic_practice_only")
        written = result["variants"]["digits_only"]
        for who in ("A", "B"):
            self.assertEqual(written["listener_" + who]["spans_with_audible_digit"], 1)
            self.assertEqual(written["listener_" + who]["total_phone_spans"], 4)
        self.assertEqual(written["listener_A"]["uncertain_spans"], 1)
        self.assertEqual(written["status_disagreements"], 2)
        self.assertEqual(written["either_listener_reported_digit"], 2)
        self.assertEqual(written["both_listeners_reported_digit"], 0)
        self.assertEqual(result["variants"]["vi_normalized"]["listener_B"]["negative_clips_with_digit_reported"], 1)
        self.assertNotIn(b"private-", first)
        self.assertNotIn(a["answers"][0]["clip"].encode(), first)
        r = subprocess.run(argv, capture_output=True)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(paths[2].read_bytes(), first)

    def test_reject_incomplete_duplicate_wrong_listener_and_notes(self):
        master, a, y = self.generate()
        with self.assertRaises(InputError):
            s.score(master, a, y)
        self.fill(master, (a, y))
        with self.assertRaises(InputError):
            s.score(master, a, deepcopy(a))
        for mutator in (lambda rows: rows.pop(),
                        lambda rows: rows.append(deepcopy(rows[0])),
                        lambda rows: rows[0]["events"].append({"kind":"digit", "time":9}),
                        lambda rows: rows[0]["events"].append({"kind":"digit", "time":.3, "notes":"private"})):
            broken = deepcopy(a)
            mutator(broken["answers"])
            with self.assertRaises(InputError):
                s.score(master, broken, y)

    def test_error_paths_do_not_publish_partial_study(self):
        broken = Mock(side_effect=[[], InputError("Local model failed.")])
        with self.assertRaises(InputError):
            s.prepare(self.arg, broken)
        self.assertFalse(self.arg.output.exists())
        self.assertFalse(list(self.root.glob(".voice-study-*")))
        self.arg.output.mkdir()
        marker = self.arg.output / "keep"
        marker.write_bytes(b"keep")
        with self.assertRaises(InputError):
            s.prepare(self.arg, Mock())
        self.assertEqual(marker.read_bytes(), b"keep")

    def test_wrong_lock_and_invalid_corpus_cli_fail_without_private_fields(self):
        changed = s.read_json(self.arg.lock)
        changed["implementation"] = "wrong"
        self.arg.lock.write_text(json.dumps(changed), encoding="utf-8")
        argv = [sys.executable, s.__file__, "prepare", "--synthetic", "--manifest",
                str(self.arg.manifest), "--model-dir", str(self.arg.model_dir), "--lock",
                str(self.arg.lock), "--output", str(self.arg.output)]
        for invalid_input in (False, True):
            if invalid_input:
                self.arg.manifest.write_text('[]', encoding="utf-8")
            r = subprocess.run(argv, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn(str(self.root).encode(), r.stderr)
            self.assertNotIn(b"Traceback", r.stderr)
            self.assertFalse(self.arg.output.exists())
