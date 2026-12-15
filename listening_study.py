"""Prepare and score a local, blinded two-listener study of phone redaction."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import secrets
import shutil
import tempfile
import wave

import benchmark as bench
import phone_detector
import redact
from review_session import wav_bytes


VARIANTS = bench.VARIANTS
LISTENERS = ("A", "B")
STATES = ("digit", "uncertain")
SCHEMA = "voice-privacy-qa/listening-v1"
DEFAULT_NOTICE = """Nghe toàn bộ các WAV theo thứ tự trong answers.json.
Đặt complete thành true sau khi đã nghe hết clip.
Nếu nghe rõ ít nhất một chữ số, thêm {"kind":"digit","time":1.23}
với thời điểm gần đúng (giây) của âm đó. Nếu không chắc dùng "uncertain".
Có thể thêm nhiều mục nếu nghe thấy ở nhiều đoạn, nhưng KHÔNG ghi chữ số,
nội dung lời nói, tên hay đường dẫn. Nếu không nghe thấy số nào thì dùng events=[].
Hai người làm độc lập, không xem WAV gốc, không trao đổi trước khi nộp.
Chỉ trả answers.json theo cách riêng tư đã thống nhất.
"""


def need(condition, message="Study input is invalid."):
    if not condition:
        raise redact.InputError(message)


def read_json(path):
    def unique_keys(items):
        obj = dict(items)
        need(len(obj) == len(items), "Repeated field in study JSON.")
        return obj
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def put_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_lock(args, corpus):
    model_lock = bench.experiment(args, corpus)
    fixed = read_json(args.lock)
    need(isinstance(fixed, dict), "Invalid tuning lock.")
    pad = fixed.get("pad_ms")
    need(type(pad) is int and pad in bench.PADS_MS
         and fixed == dict(model_lock, pad_ms=pad),
         "Tuning lock does not match the data, model, software or settings.")
    return pad


def randomized_orders(size, rng):
    """One rendering per source in each block; invert A/B order between listeners."""
    first = [rng.randrange(2) for _ in range(size)]
    for listener in LISTENERS:
        halves = [[(case, VARIANTS[which ^ block ^ (listener == "B")])
                   for case, which in enumerate(first)] for block in (0, 1)]
        for half in halves:
            rng.shuffle(half)
        if size > 1 and halves[0][-1][0] == halves[1][0][0]:
            halves[1][0], halves[1][1] = halves[1][1], halves[1][0]
        yield listener, halves[0] + halves[1]


def prepare(args, asr=None, rng=None):
    clips, fingerprint, _ = bench.validate_corpus(args.manifest, "holdout")
    pad = checked_lock(args, fingerprint)
    dest = args.output.resolve()
    need(not args.output.exists() and not args.output.is_symlink() and dest.parent.is_dir(),
         "Choose a new study folder under an existing private directory.")
    rng = rng or secrets.SystemRandom()
    engine = asr or bench.LocalASR(args.model_dir, args.cold)
    stage = Path(tempfile.mkdtemp(prefix=".voice-study-", dir=dest.parent))
    created = False
    try:
        master = {"schema": SCHEMA, "synthetic": args.synthetic, "pad_ms": pad,
                  "cases": [], "listeners": {}}
        outputs, used_codes = {}, set()
        for listener, ordered in randomized_orders(len(clips), rng):
            folder = stage / f"listener-{listener}"
            folder.mkdir()
            (folder / "HUONG-DAN.txt").write_text(DEFAULT_NOTICE, encoding="utf-8")
            form, master_ids = [], {}
            for case, variant in ordered:
                ident = secrets.token_hex(8)
                while ident in used_codes:
                    ident = secrets.token_hex(8)
                used_codes.add(ident)
                master_ids[ident] = {"case": case, "variant": variant}
                outputs[listener, case, variant] = folder / (ident + ".wav")
                form.append({"clip": ident, "complete": False, "events": []})
            put_json(folder / "answers.json", {"schema": SCHEMA, "answers": form})
            master["listeners"][listener] = master_ids
        for case, (wav, truth, _, _, pcm_digest) in enumerate(clips):
            with wav.open("rb") as fin:
                params, pcm = redact.read_wav(fin)
            need(hashlib.sha256(pcm).digest() == pcm_digest, "Audio changed before rendering.")
            # Use the same immutable PCM snapshot for analysis and both exports.
            words = tuple(engine(io.BytesIO(wav_bytes(params, pcm))))
            redact.validate_words(words, params.nframes / params.framerate)
            master["cases"].append({"rate": params.framerate, "frames": params.nframes,
                                    "spans": truth})
            for variant in VARIANTS:
                findings = phone_detector.detect_variant(words, variant=variant, max_gap=bench.GAP)
                masked, _ = redact.mask_pcm16(pcm, params.framerate, params.nchannels, findings, pad / 1000)
                audio = wav_bytes(params, masked)
                for listener in LISTENERS:
                    target = outputs[listener, case, variant]
                    with target.open("xb") as f:
                        f.write(audio)
        internal = stage / "coordinator-only"
        internal.mkdir()
        put_json(internal / "key.json", master)
        dest.mkdir(mode=0o700)  # exclusive: never replace an existing study
        created = True
        for child in stage.iterdir():
            child.rename(dest / child.name)
    except BaseException:
        if created:
            shutil.rmtree(dest)
        raise
    finally:
        shutil.rmtree(stage)


def answers(master, payload, listener):
    need(payload.get("schema") == SCHEMA and set(payload) == {"schema", "answers"}
         and isinstance(payload["answers"], list), "Invalid listener answer file.")
    assigned = master["listeners"][listener]
    seen, results, outside, negative = set(), {}, dict.fromkeys(VARIANTS, 0), dict.fromkeys(VARIANTS, 0)
    for row in payload["answers"]:
        need(isinstance(row, dict) and set(row) == {"clip", "complete", "events"})
        ident = row["clip"]
        need(isinstance(ident, str) and ident in assigned and ident not in seen,
             "Unassigned or repeated clip code.")
        need(row["complete"] is True and isinstance(row["events"], list),
             "Every assigned clip must be marked complete.")
        seen.add(ident)
        case, variant = assigned[ident]["case"], assigned[ident]["variant"]
        entry = master["cases"][case]
        spans = entry["spans"]
        status = [0] * len(spans)
        unrelated = False
        for event in row["events"]:
            need(isinstance(event, dict) and set(event) == {"kind", "time"} and event["kind"] in STATES,
                 "Record only a decision and its time; never enter identified text or digits.")
            t = event["time"]
            need(type(t) in (int, float) and 0 <= t < entry["frames"] / entry["rate"],
                 "Listener event is outside the audio.")
            frame = math.floor(t * entry["rate"])
            matches = [i for i, (a, b) in enumerate(spans) if a <= frame < b]
            kind = 2 if event["kind"] == "digit" else 1
            if not matches and kind == 2:
                unrelated = True
            for i in matches:
                status[i] = max(status[i], kind)
        for i, value in enumerate(status):
            results[variant, case, i] = value
        if unrelated:
            (outside if spans else negative)[variant] += 1
    need(seen == set(assigned), "Some assigned clips are missing.")
    return results, outside, negative


def score(master, a, b):
    need(master.get("schema") == SCHEMA and type(master.get("synthetic")) is bool
         and type(master.get("pad_ms")) is int and master["pad_ms"] in bench.PADS_MS
         and set(master["listeners"]) == set(LISTENERS), "Wrong coordinator key.")
    expected = {(i, variant) for i in range(len(master["cases"])) for variant in VARIANTS}
    need(bool(expected) and not (set(master["listeners"]["A"]) & set(master["listeners"]["B"])),
         "Listener assignments must use disjoint codes.")
    for assignment in master["listeners"].values():
        pairs = [(v["case"], v["variant"]) for v in assignment.values()]
        need(len(pairs) == len(expected) and set(pairs) == expected,
             "Each listener needs exactly one copy of each rendering.")
    for case in master["cases"]:
        need(type(case["rate"]) is int and case["rate"] > 0
             and type(case["frames"]) is int and case["frames"] > 0)
        last = 0
        for start, end in case["spans"]:
            need(type(start) is int and type(end) is int and last <= start < end <= case["frames"])
            last = end
    ra, oa, na = answers(master, a, "A")
    rb, ob, nb = answers(master, b, "B")
    need(ra.keys() == rb.keys(), "Listener assignments do not match.")
    neg_count = sum(not c["spans"] for c in master["cases"])
    result = {"schema": SCHEMA, "synthetic": master["synthetic"], "pad_ms": master["pad_ms"],
              "scope": "synthetic_practice_only" if master["synthetic"] else "submitted_listener_answers",
              "variants": {}}
    for variant in VARIANTS:
        keys = [k for k in ra if k[0] == variant]
        def per(values, outside, negative):
            return {"spans_with_audible_digit": sum(values[k] == 2 for k in keys),
                    "total_phone_spans": len(keys),
                    "uncertain_spans": sum(values[k] == 1 for k in keys),
                    "negative_clips_with_digit_reported": negative[variant],
                    "total_negative_clips": neg_count,
                    "positive_clips_with_digit_report_outside_labels": outside[variant]}
        result["variants"][variant] = {
            "listener_A": per(ra, oa, na), "listener_B": per(rb, ob, nb),
            "status_disagreements": sum(ra[k] != rb[k] for k in keys),
            "either_listener_reported_digit": sum(2 in (ra[k], rb[k]) for k in keys),
            "both_listeners_reported_digit": sum(ra[k] == rb[k] == 2 for k in keys),
        }
    return result


def main(argv=None):
    parser = bench.Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=bench.Parser)
    start = commands.add_parser("prepare", help="Create two private listener packages and a coordinator key.")
    for flag in ("manifest", "model-dir", "lock", "output"):
        start.add_argument("--" + flag, type=Path, required=True)
    source = start.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--consented", action="store_true")
    start.add_argument("--cold", action="store_true", help="Match a lock created with benchmark --cold.")
    finish = commands.add_parser("score", help="Check two completed forms and publish counts only.")
    for flag in ("key", "listener-a", "listener-b", "report"):
        finish.add_argument("--" + flag, type=Path, required=True)
    opts = parser.parse_args(argv)
    try:
        if opts.command == "prepare":
            prepare(opts)
        else:
            need(opts.listener_a.resolve() != opts.listener_b.resolve(), "Two separate forms are required.")
            data = score(read_json(opts.key), read_json(opts.listener_a), read_json(opts.listener_b))
            bench.publish(opts.report, data)
    except (redact.InputError, bench.Invalid) as exc:
        parser.exit(2, f"Error: {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RuntimeError):
        parser.exit(2, "Error: Could not complete local study. Check inputs and choose a new output.\n")


if __name__ == "__main__":
    main()
