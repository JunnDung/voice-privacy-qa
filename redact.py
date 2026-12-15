"""Voice Privacy QA: experimental offline Vietnamese phone redaction."""
import argparse
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
import wave
from contextlib import ExitStack

DIGITS = dict(zip("không một hai ba bốn năm sáu bảy tám chín".split(), "0123456789"))
DIGITS.update({"mốt":"1","tư":"4","lăm":"5","bẩy":"7"})
PHONE = re.compile(r"(?:0|84)[35789][0-9]{8}\Z")

@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    confidence: float | None = None

def digits(text):
    text = unicodedata.normalize("NFC", text.lower().strip(" \t.,:;!?"))
    if text in DIGITS:
        return DIGITS[text]
    if not re.fullmatch(r"\+?[0-9][0-9(). -]*", text):
        return None
    return re.sub(r"[^0-9]", "", text)

def detect(words, max_gap=.50):
    """Only full numeric runs are matched; never pick a substring of an ID."""
    findings, active = [], []
    def flush():
        if not active:
            return
        number = "".join(d for d, _ in active)
        start, end = active[0][1].start, active[-1][1].end
        scores = [w.confidence for _, w in active]
        if PHONE.fullmatch(number):
            warning = any(s is None or s < .70 for s in scores)
            findings.append({"start":start,"end":end,"kind":"phone",
                             "action":"mask_and_review" if warning else "mask"})
        elif len(number) in (9,10,11,12) and number.startswith(("0","84")):
            findings.append({"start":start,"end":end,"kind":"ambiguous_numeric_span",
                             "action":"review"})
        active.clear()
    for w in words:
        d = digits(w.text)
        if active and (d is None or w.start - active[-1][1].end > max_gap):
            flush()
        if d is not None:
            active.append((d,w))
    flush()
    return findings

def mask_pcm16(raw, rate, channels, findings, pad=.18):
    """Replace whole frames (all channels) with silence, never mix over speech."""
    total = len(raw) // (channels*2)
    buf = bytearray(raw)
    ranges = []
    for item in findings:
        if not item["action"].startswith("mask"):
            continue
        lo = max(0,min(total,math.floor((item["start"]-pad)*rate)))
        hi = max(lo,min(total,math.ceil((item["end"]+pad)*rate)))
        a,b = lo*channels*2,hi*channels*2
        buf[a:b] = b"\0"*(b-a)
        ranges.append((lo,hi))
    return bytes(buf), ranges

class InputError(Exception):
    """A user-facing error. Messages here must never contain input data or paths."""


def read_wav(fin):
    try:
        with wave.open(fin, "rb") as reader:
            params = reader.getparams()
            if params.sampwidth != 2 or params.comptype != "NONE":
                raise InputError("Use an uncompressed PCM 16-bit WAV.")
            if not params.nframes:
                raise InputError("Input WAV has no audio frames.")
            raw = reader.readframes(params.nframes)
    except (OSError, EOFError, wave.Error):
        raise InputError("Cannot read input WAV. Use a valid PCM 16-bit WAV.") from None
    if len(raw) != params.nframes * params.nchannels * 2:
        raise InputError("Input WAV is truncated.")
    return params, raw


def transcribe_local(audio, model_path):
    if not all((model_path / name).is_file() for name in
               ("model.bin", "tokenizer.json", "config.json")):
        raise InputError("Local model missing or incomplete; install it before going offline.")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise InputError("Local ASR needs faster-whisper and its dependencies installed.") from None

    # The default CLI never logs model internals, file paths, or recognized text.
    logger = logging.getLogger("faster_whisper")
    was_disabled = logger.disabled
    logger.disabled = True
    try:
        model = WhisperModel(str(model_path.resolve()), device="cpu", compute_type="int8",
                             local_files_only=True)
        segments, _ = model.transcribe(audio, language="vi", word_timestamps=True)
        return [Word(w.word, float(w.start), float(w.end),
                     None if w.probability is None else float(w.probability))
                for segment in segments for w in (segment.words or [])]
    except Exception:
        # The backend may include source paths or input details in exception messages.
        raise InputError("Local ASR failed. Check the installed model and WAV format.") from None
    finally:
        logger.disabled = was_disabled


def load_words(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError
        return [Word(**row) for row in data]
    except (OSError, ValueError, TypeError):
        raise InputError("Cannot read replay data; expected a word-timestamp JSON array.") from None


def validate_words(words, duration):
    def valid(w):
        numeric = (int, float)
        return (isinstance(w.text, str)
                and type(w.start) in numeric and type(w.end) in numeric
                and 0 <= w.start <= w.end <= duration + .05
                and (w.confidence is None or
                     (type(w.confidence) in numeric and 0 <= w.confidence <= 1)))
    if any(not valid(w) for w in words) or any(
            a.start > b.start for a, b in zip(words, words[1:])):
        raise InputError("Invalid or unordered word timestamps or confidence.")


def write_preview(preview, report_path, params, masked, report):
    """Publish only complete files, never overwrite, and only publish audio after the report."""
    with ExitStack() as cleanup:
        def stage(dest):
            handle = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
            path = Path(handle.name)
            cleanup.callback(path.unlink, missing_ok=True)
            return path, handle

        report_tmp, report_handle = stage(report_path)
        with report_handle as stream:
            stream.write((json.dumps(report, indent=2) + "\n").encode("utf-8"))
        audio_tmp, audio_handle = stage(preview)
        with audio_handle as stream:
            with wave.open(stream, "wb") as out:
                out.setparams(params)
                out.writeframes(masked)

        # Links are atomic per file and fail if a destination already exists.
        os.link(report_tmp, report_path)
        try:
            os.link(audio_tmp, preview)
        except OSError:
            if report_path.exists() and report_path.samefile(report_tmp):
                report_path.unlink()
            raise


def run(args):
    selected = [args.input_wav, args.masked_wav, args.report]
    if args.words is not None:
        selected.append(args.words)
    if len({p.resolve() for p in selected}) != len(selected):
        raise InputError("Input, word data, audio output and report must use separate paths.")
    if any(p.exists() or p.is_symlink() for p in (args.masked_wav, args.report)):
        raise InputError("Output already exists; use new paths for the preview and report.")
    if any(not p.parent.is_dir() for p in (args.masked_wav, args.report)):
        raise InputError("Preview and report directories must already exist.")

    # Keep one open input for both validation and decoding. Never open it for writing.
    try:
        with args.input_wav.open("rb") as fin:
            params, raw = read_wav(fin)
            if args.words is not None:
                words = load_words(args.words)
            else:
                fin.seek(0)
                words = transcribe_local(fin, args.model_dir)
    except OSError:
        raise InputError("Cannot read input WAV or local model.") from None

    validate_words(words, params.nframes / params.framerate)
    if args.detector == "legacy":
        findings = detect(words)
    else:
        from phone_detector import detect_variant
        findings = detect_variant(words, variant=args.detector)
    masked, ranges = mask_pcm16(raw, params.framerate, params.nchannels, findings)
    try:
        write_preview(args.masked_wav, args.report, params, masked, {
            "state": "review_required",
            "unmasked_audio_may_contain_sensitive_data": True,
            "source": "timestamp_replay" if args.words is not None else "local_asr",
            "findings": findings,
            "masked_sample_ranges": ranges,
        })
    except OSError:
        raise InputError("Could not publish preview and report. Use new paths on a local filesystem supporting hard links.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("masked_wav", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--words", type=Path, help="Replay JSON with text/start/end/confidence fields.")
    source.add_argument("--model-dir", type=Path, help="Offline Whisper model directory.")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--detector", choices=("legacy", "digits_only", "vi_normalized"),
                        default="legacy", help="Choose a preview detector (default: legacy).")
    args = parser.parse_args()
    try:
        run(args)
    except (InputError, OSError, RuntimeError) as exc:
        safe = str(exc) if isinstance(exc, InputError) else "Processing failed. Check the input and output locations."
        parser.exit(2, f"Error: {safe}\n")


if __name__ == "__main__":
    main()
