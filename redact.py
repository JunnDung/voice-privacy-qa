"""Voice Privacy QA: experimental offline Vietnamese phone redaction."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata
import wave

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

def transcribe_local(audio, model_path):
    from faster_whisper import WhisperModel
    path = Path(model_path)
    if not (path / "model.bin").is_file() or not (path / "tokenizer.json").is_file():
        raise ValueError("Use a previously installed local CTranslate2 model with model.bin and tokenizer.json.")
    model = WhisperModel(str(path.resolve()),device="cpu",compute_type="int8",local_files_only=True)
    segments, _ = model.transcribe(str(audio),language="vi",word_timestamps=True)
    return [Word(w.word,w.start,w.end,w.probability)
            for segment in segments for w in (segment.words or [])]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_wav",type=Path)
    parser.add_argument("masked_wav",type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--words",type=Path,help="Replay JSON with text/start/end/confidence fields.")
    source.add_argument("--model-dir",type=Path,help="Offline Whisper model directory.")
    parser.add_argument("--report",required=True,type=Path)
    args = parser.parse_args()
    paths = [args.input_wav,args.masked_wav,args.report] + ([args.words] if args.words else [])
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Input, word data, audio output and report must use separate paths.")
    with wave.open(str(args.input_wav),"rb") as reader:
        params=reader.getparams()
        if params.sampwidth != 2 or params.comptype != "NONE":
            parser.error("Use an uncompressed PCM 16-bit WAV.")
        raw=reader.readframes(params.nframes)
    ws = ([Word(**d) for d in json.loads(args.words.read_text(encoding="utf-8"))]
          if args.words else transcribe_local(args.input_wav,args.model_dir))
    end = params.nframes/params.framerate
    if any(not (0 <= w.start <= w.end <= end + .05) for w in ws) or any(
            a.start>b.start for a,b in zip(ws,ws[1:])):
        parser.error("Invalid or unordered timestamps; no output written.")
    findings=detect(ws)
    masked,ranges=mask_pcm16(raw,params.framerate,params.nchannels,findings)
    with wave.open(str(args.masked_wav),"wb") as out:
        out.setparams(params)
        out.writeframes(masked)
    args.report.write_text(json.dumps({"state":"review_required",
        "unmasked_audio_may_contain_sensitive_data":True,
        "source":"timestamp_replay" if args.words else "local_asr",
        "findings":findings,"masked_sample_ranges":ranges},indent=2),encoding="utf-8")

if __name__=="__main__":
    main()

