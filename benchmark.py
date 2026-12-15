"""Paired, local-only timestamp benchmark. It cannot tell whether a digit is audible."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import phone_detector
import redact


VARIANTS = ("digits_only", "vi_normalized")
PADS_MS = (0, 60, 120, 180, 240, 300)
GAP = .50
CASES = {"single_digits", "grouped", "plus84", "pause", "noise", "mixed",
         "date", "price", "order", "other"}


class Invalid(Exception):
    """Only use fixed messages here: never include filenames, words or speaker IDs."""


def require(condition, message="Invalid benchmark manifest or annotations."):
    if not condition:
        raise Invalid(message)


def frames(labels, params):
    """Manual seconds to half-open sample ranges; do not round away a short span."""
    require(isinstance(labels, list))
    result = []
    for pair in labels:
        require(isinstance(pair, list) and len(pair) == 2)
        start, end = pair
        require(all(type(v) in (int, float) for v in pair))
        rate = params.framerate
        require(0 <= start < end <= params.nframes / rate)
        lo, hi = math.floor(round(start * rate, 7)), math.ceil(round(end * rate, 7))
        require(lo < hi and (not result or lo >= result[-1][1]),
                "Annotations must be ordered, non-overlapping and inside the audio.")
        result.append((lo, hi))
    return result


def intersection(span, ranges):
    lo, hi = span
    return sum(max(0, min(hi, b) - max(lo, a)) for a, b in ranges)


def union(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if hi <= lo:
            continue
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def validate_corpus(path, mode):
    doc = path.read_bytes()
    rows = json.loads(doc)
    require(isinstance(rows, list) and rows)
    speakers = {}
    seen_pcm = set()
    digest = hashlib.sha256(doc)
    root = path.resolve().parent
    clips = []
    for row in rows:
        require(isinstance(row, dict) and {"wav", "split", "speaker", "spans"} <= row.keys())
        require(not row.keys() - {"wav", "split", "speaker", "spans", "case", "ordinary"})
        split = row["split"]
        require(split in ("tune", "holdout"))
        require(isinstance(row["speaker"], str))
        speaker = row["speaker"].strip().casefold()
        require(speaker and speakers.setdefault(speaker, split) == split,
                "Each speaker must belong to exactly one split.")
        case = row.get("case", "other")
        require(case in CASES, "Unknown case category.")
        require(isinstance(row["wav"], str) and not Path(row["wav"]).is_absolute())
        wav = (root / row["wav"]).resolve()
        require(wav.is_relative_to(root) and wav.suffix.lower() == ".wav" and wav.is_file(),
                "Use local WAVs inside the manifest directory.")
        with wav.open("rb") as stream:
            params, raw = redact.read_wav(stream)
        fingerprint = hashlib.sha256(raw).digest()
        require(fingerprint not in seen_pcm, "Duplicate PCM detected; do not reuse recordings.")
        seen_pcm.add(fingerprint)
        digest.update(fingerprint)
        digest.update(f"{params.framerate}:{params.nchannels};".encode("ascii"))
        truth = frames(row["spans"], params)
        ordinary = frames(row["ordinary"], params) if "ordinary" in row else None
        require(not any(intersection(s, truth) for s in ordinary or []),
                "Ordinary speech labels must not overlap phone labels.")
        if split == mode:
            clips.append((wav, truth, ordinary, case, fingerprint))
    require(clips, "Requested split is empty.")
    require(any(c[1] for c in clips) and any(not c[1] for c in clips),
            "Include both positive and negative clips in each evaluated split.")
    return clips, digest.hexdigest(), sum(split == mode for split in speakers.values())


def experiment(args, data_hash):
    """Bind the lock to code, model, manifest, audio, settings and ASR versions."""
    digest = hashlib.sha256()
    files = [Path(__file__), Path(redact.__file__), Path(phone_detector.__file__)]
    for name in ("model.bin", "config.json", "tokenizer.json"):
        path = args.model_dir / name
        require(path.is_file(), "Provide a complete, previously installed local ASR model.")
        files.append(path)
    for name in ("vocabulary.json", "vocabulary.txt", "preprocessor_config.json"):
        path = args.model_dir / name
        if path.is_file():
            files.append(path)
    for path in files:
        with path.open("rb") as handle:
            digest.update(path.name.encode())
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    for package in ("faster-whisper", "ctranslate2", "av", "numpy", "tokenizers"):
        try:
            digest.update(importlib.metadata.version(package).encode())
        except importlib.metadata.PackageNotFoundError:
            digest.update(b"missing")
    return {"schema": 1, "implementation": digest.hexdigest(), "corpus": data_hash,
            "synthetic": args.synthetic, "cold": args.cold, "gap_seconds": GAP}


class LocalASR:
    """One model and one transcript per clip, shared between both detectors."""
    def __init__(self, path, cold):
        self.path, self.cold, self.model = path, cold, None

    def __call__(self, stream):
        if self.cold:
            return redact.transcribe_local(stream, self.path)
        if self.model is None:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(str(self.path.resolve()), device="cpu", compute_type="int8",
                                      local_files_only=True)
        segments, _ = self.model.transcribe(stream, language="vi", word_timestamps=True)
        return [redact.Word(w.word, float(w.start), float(w.end),
                            None if w.probability is None else float(w.probability))
                for segment in segments for w in (segment.words or [])]


def p95_ms(values):
    return round(1000 * sorted(values)[math.ceil(.95 * len(values)) - 1], 3) if values else None


class Totals:
    def __init__(self):
        self.negative = self.false_masks = self.spans = self.uncovered = 0
        self.excess = self.ordinary_masked = self.missing_time = 0.
        self.ordinary_count = 0
        self.errors = []
        self.timings = []

    def add(self, index, case, rate, truth, ordinary, ranges, elapsed):
        masks = union(ranges)
        self.timings.append(elapsed)
        masked = sum(b - a for a, b in masks)
        covered = 0
        for ordinal, span in enumerate(truth, start=1):
            self.spans += 1
            size = span[1] - span[0]
            overlap = intersection(span, masks)
            covered += overlap
            if overlap < size:
                self.uncovered += 1
                self.missing_time += (size - overlap) / rate
                self.errors.append({"clip": index, "span": ordinal, "case": case,
                                    "type": "partial_coverage" if overlap else "missed_span"})
        if not truth:
            self.negative += 1
            if masked:
                self.false_masks += 1
                self.errors.append({"clip": index, "case": case, "type": "negative_masked"})
        self.excess += (masked - covered) / rate
        if ordinary is not None:
            self.ordinary_count += 1
            self.ordinary_masked += sum(intersection(s, masks) for s in ordinary) / rate

    def summary(self, cold):
        whole = self.ordinary_count == len(self.timings)
        return {
            "uncovered_spans_proxy": {"numerator": self.uncovered, "denominator": self.spans},
            "masked_negative_clips": {"numerator": self.false_masks, "denominator": self.negative},
            "excess_mask_seconds_including_silence": round(self.excess, 6),
            "uncovered_seconds_proxy": round(self.missing_time, 6),
            "ordinary_labeled_clips": self.ordinary_count,
            "ordinary_speech_masked_seconds": round(self.ordinary_masked, 6) if whole else None,
            "p95_pipeline_ms": p95_ms(self.timings),
            "first_clip_ms": round(1000 * self.timings[0], 3),
            "warm_p95_pipeline_ms": None if cold else p95_ms(self.timings[1:]),
            "errors": self.errors,
        }


def measure(clips, pads, asr):
    scores = {ms: {name: Totals() for name in VARIANTS} for ms in pads}
    for idx, (wav, truth, ordinary, case, fingerprint) in enumerate(clips, start=1):
        begin = perf_counter()
        with wav.open("rb") as stream:
            params, raw = redact.read_wav(stream)
            require(hashlib.sha256(raw).digest() == fingerprint, "Audio changed during the run.")
            stream.seek(0)
            words = tuple(asr(stream))
        rate = params.framerate
        redact.validate_words(words, params.nframes / rate)
        shared = perf_counter() - begin
        for name in VARIANTS:
            begin = perf_counter()
            findings = phone_detector.detect_variant(words, variant=name, max_gap=GAP)
            detect_time = perf_counter() - begin
            for ms in pads:
                begin = perf_counter()
                _, ranges = redact.mask_pcm16(raw, rate, params.nchannels, findings, pad=ms / 1000)
                elapsed = shared + detect_time + (perf_counter() - begin)
                scores[ms][name].add(idx, case, rate, truth, ordinary, ranges, elapsed)
    return scores


def objective(pair):
    return sum(t.uncovered for t in pair.values()), sum(t.excess for t in pair.values())


def publish(path, data):
    """Fail if output already exists; never partially replace a file."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")
            out.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def run(args, asr=None):
    tune = args.mode == "tune"
    require(args.lock.resolve() != args.report.resolve(), "Choose separate lock and report files.")
    for dest in ([args.report, args.lock] if tune else [args.report]):
        require(not dest.exists() and not dest.is_symlink() and dest.parent.is_dir(),
                "Use new output names in existing directories.")
    clips, corpus, speakers = validate_corpus(args.manifest, args.mode)
    config = experiment(args, corpus)
    pads = PADS_MS
    if not tune:
        frozen = json.loads(args.lock.read_text(encoding="utf-8"))
        pad = frozen.get("pad_ms")
        require(type(pad) is int and pad in PADS_MS and frozen == dict(config, pad_ms=pad),
                "Settings, code, labels, model or audio differ from the tuning lock.")
        pads = (pad,)
    scores = measure(clips, pads, asr or LocalASR(args.model_dir, args.cold))
    chosen = min(pads, key=lambda ms: (*objective(scores[ms]), ms))
    result = {
        "split": args.mode, "synthetic": args.synthetic, "clips": len(clips),
        "speakers": speakers, "pad_ms": chosen, "gap_seconds": GAP,
        "asr_load": "per_clip" if args.cold else "reuse",
        "timestamp_proxy_only": True, "independent_listener_results": None,
        "variants": {name: totals.summary(args.cold) for name, totals in scores[chosen].items()},
    }
    if tune:
        result["tuning_grid"] = [
            {"pad_ms": ms, "combined_uncovered_spans": objective(pair)[0],
             "combined_excess_seconds": round(objective(pair)[1], 6)}
            for ms, pair in scores.items()
        ]
        publish(args.lock, dict(config, pad_ms=chosen))
    publish(args.report, result)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid benchmark arguments. See --help.\n")


def main(argv=None):
    parser = Parser(description=__doc__)
    parser.add_argument("mode", choices=("tune", "holdout"))
    for flag in ("manifest", "model-dir", "report", "lock"):
        parser.add_argument("--" + flag, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Only artificial speech and test numbers.")
    source.add_argument("--consented", action="store_true",
                        help="I confirm permission, test numbers and ASR-independent manual labels.")
    parser.add_argument("--cold", action="store_true", help="Reload model per clip; default is model reuse.")
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", UCX_VFS_ENABLE="n")
    logging.getLogger("faster_whisper").disabled = True
    try:
        run(args)
    except Invalid as exc:
        parser.exit(2, f"Benchmark error: {exc}\n")
    except Exception:
        parser.exit(2, "Benchmark failed. Check the manifest, WAVs, local ASR, lock and output files.\n")


if __name__ == "__main__":
    main()
