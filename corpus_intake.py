"""Prepare a private 60-clip recording plan and check its benchmark readiness offline."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sys
import tempfile
import unicodedata

from benchmark import CASES, Invalid, frames, intersection
from redact import InputError, read_wav


SPLITS = ("tune", "holdout")
POSITIVE_CASES = frozenset({"single_digits", "grouped", "plus84", "pause", "noise", "mixed"})
NEGATIVE_CASES = frozenset({"date", "price", "order"})
BASE_TEN = (
    "single_digits", "single_digits", "grouped", "plus84", "pause",
    "noise", "mixed", "date", "price", "order",
)
THIRD_TEN = (
    "single_digits", "single_digits", "grouped", "grouped", "plus84", "pause",
    "date", "price", "order", "other",
)
RECIPE = (BASE_TEN, BASE_TEN, THIRD_TEN)
CASE_GOALS = Counter(case for slot in RECIPE for case in slot)
FIELDS = {"wav", "speaker", "split", "spans", "case", "ordinary"}
REQUIRED = {"wav", "speaker", "split", "spans"}
MAX_WAV_BYTES = 32 * 1024 * 1024
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_ROWS = 512


class IntakeError(Exception):
    """Errors emitted to users must contain fixed text only."""


@dataclass
class Row:
    ordinal: int
    split: str | None = None
    speaker: str | None = None
    case: str = "unspecified"
    pcm: bytes | None = field(default=None, repr=False)
    duration: float = 0
    positive: bool | None = None
    ordinary_labeled: bool = False
    issues: set[str] = field(default_factory=set)


def make_plan():
    """Null spans mean unlabelled. Even planned negative rows must be checked."""
    plan = []
    for split, prefix in zip(SPLITS, ("t", "h")):
        for speaker, cases in enumerate(RECIPE, start=1):
            slot = f"{prefix}{speaker:02d}"
            for i, case in enumerate(cases, start=1):
                plan.append({"wav": f"wav/{slot}-{i:02d}.wav", "split": split,
                             "speaker": slot, "spans": None, "case": case})
    return plan


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise IntakeError("Manifest contains a duplicate JSON field.")
        result[key] = value
    return result


def load_manifest(path):
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_MANIFEST_BYTES + 1)
        if len(data) > MAX_MANIFEST_BYTES:
            raise IntakeError("Manifest exceeds the 2 MiB intake limit.")
        parsed = json.loads(data, object_pairs_hook=_unique_object)
    except (OSError, ValueError, RecursionError):
        raise IntakeError("Cannot read the manifest. Use a local JSON array.") from None
    if not isinstance(parsed, list) or not parsed:
        raise IntakeError("Manifest must contain at least one row.")
    if len(parsed) > MAX_ROWS:
        raise IntakeError("Manifest exceeds the 512-row intake limit.")
    return parsed


def inspect_row(obj, root, ordinal):
    row = Row(ordinal)
    if not isinstance(obj, dict) or not REQUIRED <= obj.keys() or obj.keys() - FIELDS:
        row.issues.add("invalid_schema")
        return row
    if isinstance(obj["split"], str) and obj["split"] in SPLITS:
        row.split = obj["split"]
    else:
        row.issues.add("invalid_split")
    if isinstance(obj["speaker"], str) and obj["speaker"].strip():
        row.speaker = unicodedata.normalize("NFKC", obj["speaker"].strip()).casefold()
    else:
        row.issues.add("invalid_speaker_slot")
    if "case" in obj:
        if isinstance(obj["case"], str) and obj["case"] in CASES:
            row.case = obj["case"]
        else:
            row.issues.add("invalid_case")

    spans = obj["spans"]
    if spans is None:
        row.issues.add("pending_phone_labels")
    elif not isinstance(spans, list):
        row.issues.add("invalid_phone_labels")
    else:
        row.positive = bool(spans)
        if ((row.case in POSITIVE_CASES and not row.positive)
                or (row.case in NEGATIVE_CASES and row.positive)):
            row.issues.add("case_label_conflict")

    name = obj["wav"]
    if not isinstance(name, str) or not name:
        row.issues.add("invalid_wav_reference")
        return row
    local = Path(name)
    try:
        portable = PureWindowsPath(name)
        if (local.is_absolute() or portable.drive or ":" in name
                or ".." in portable.parts or local.suffix.lower() != ".wav"):
            row.issues.add("invalid_wav_reference")
            return row
        path = (root / local).resolve()
        if not path.is_relative_to(root):
            row.issues.add("invalid_wav_reference")
            return row
        if not path.is_file():
            row.issues.add("missing_wav")
            return row
        if path.stat().st_size > MAX_WAV_BYTES:
            row.issues.add("wav_exceeds_intake_size_limit")
            return row
        with path.open("rb") as sound:
            params, pcm = read_wav(sound)
    except (ValueError, OSError, RuntimeError, InputError):
        row.issues.add("invalid_or_unreadable_wav")
        return row
    # Same PCM basis as benchmark.validate_corpus, stored only in memory.
    row.pcm = hashlib.sha256(pcm).digest()
    row.duration = params.nframes / params.framerate

    if not isinstance(spans, list):
        return row
    try:
        phone = frames(spans, params)
    except Invalid:
        row.issues.add("invalid_phone_labels")
        return row

    if "ordinary" in obj:
        try:
            labels = frames(obj["ordinary"], params)
            if any(intersection(label, phone) for label in labels):
                raise Invalid
            row.ordinary_labeled = True
        except Invalid:
            row.issues.add("invalid_ordinary_labels")
    return row


def _tag_duplicates(rows):
    speakers = defaultdict(list)
    clips = defaultdict(list)
    for row in rows:
        if row.speaker is not None and row.split is not None:
            speakers[row.speaker].append(row)
        if row.pcm is not None:
            clips[row.pcm].append(row)
    reused = [members for members in speakers.values()
              if len({row.split for row in members}) > 1]
    copies = [members for members in clips.values() if len(members) > 1]
    for groups, tag in ((reused, "speaker_across_splits"), (copies, "duplicate_pcm")):
        for members in groups:
            for row in members:
                row.issues.add(tag)
    return len(reused), len(copies)


def summarize(path, local_row_hints=False):
    manifest = load_manifest(path)
    root = path.resolve().parent
    rows = [inspect_row(obj, root, i) for i, obj in enumerate(manifest, start=1)]
    reused, copies = _tag_duplicates(rows)
    issues = Counter(issue for row in rows for issue in row.issues)
    per_split = {}
    for split in SPLITS:
        subset = [row for row in rows if row.split == split]
        ready = [row for row in subset if not row.issues]
        cases = Counter(row.case for row in ready)
        # Only a verified negative "other" counts for the recording template.
        if "other" in cases:
            eligible_other = sum(row.case == "other" and row.positive is False for row in ready)
        else:
            eligible_other = 0
        needed = {case: max(0, target - (eligible_other if case == "other" else cases[case]))
                  for case, target in sorted(CASE_GOALS.items())}
        per_split[split] = {
            "manifest_rows": len(subset),
            "readable_pcm16_wavs": sum(row.pcm is not None for row in subset),
            "ready_clips": len(ready),
            "ready_pseudonymous_speaker_slots": len({row.speaker for row in ready}),
            "positive_ready_clips": sum(row.positive is True for row in ready),
            "negative_ready_clips": sum(row.positive is False for row in ready),
            "ready_clips_with_ordinary_labels": sum(row.ordinary_labeled for row in ready),
            "ready_audio_seconds": round(sum(row.duration for row in ready), 3),
            "ready_clips_by_case": dict(sorted(cases.items())),
            "remaining_clips_by_plan_case": needed,
        }

    can_run = not issues and all(s["positive_ready_clips"] and s["negative_ready_clips"]
                                 for s in per_split.values())
    plan_met = can_run and all(s["ready_pseudonymous_speaker_slots"] >= 3
                               and not any(s["remaining_clips_by_plan_case"].values())
                               for s in per_split.values())
    output = {
        "schema": 1,
        "manifest_rows": len(rows),
        "basic_benchmark_intake_ready": can_run,
        "target_sixty_clip_plan_met": plan_met,
        "consent_speaker_identity_or_label_accuracy_verified": False,
        "asr_used": False,
        "cross_split_speaker_slot_count": reused,
        "duplicate_pcm_group_count": copies,
        "issue_row_counts": dict(sorted(issues.items())),
        "splits": per_split,
    }
    if local_row_hints:
        # Ordinals are positions, not participant IDs. Never include a filename or value.
        output["private_manifest_row_positions_1_based"] = {
            issue: [row.ordinal for row in rows if issue in row.issues] for issue in sorted(issues)
        }
    return output


def write_new(path, data):
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise IntakeError("Choose a new plan filename in an existing private directory.")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     newline="\n", delete=False) as destination:
        temporary = Path(destination.name)
        try:
            json.dump(data, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
            destination.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class SafeParser(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid intake arguments. See --help.\n")


def main(argv=None):
    cli = SafeParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Create an unlabelled draft for 60 local WAVs.")
    plan.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("check", help="Read local PCM and report aggregate completeness.")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--consented", action="store_true", required=True,
                       help="I have permission to process these recordings locally.")
    check.add_argument("--local-row-hints", action="store_true",
                       help="Include private manifest row positions (keep this result local).")
    opts = cli.parse_args(argv)
    try:
        if opts.command == "plan":
            write_new(opts.out, make_plan())
            print("Created 60 clip slots. All phone annotations are pending.")
            return 0
        output = summarize(opts.manifest, opts.local_row_hints)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if output["basic_benchmark_intake_ready"] else 1
    except IntakeError as exc:
        cli.exit(2, f"Intake error: {exc}\n")
    except (OSError, ValueError, RuntimeError, OverflowError):
        cli.exit(2, "Intake failed. Check the manifest, local WAVs and output directory.\n")


if __name__ == "__main__":
    sys.exit(main())
