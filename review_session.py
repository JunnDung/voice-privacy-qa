"""Offline, in-memory review state. No transcript survives the analysis step."""
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path
import tempfile
import wave

import redact


DRAFT_SUFFIX = ".vpqa-draft.json"
DRAFT_SCHEMA = "voice-privacy-qa.review-draft.v1"
MAX_DRAFT_BYTES = 1_048_576
MAX_DRAFT_REGIONS = 10_000
MAX_REVIEW_WAV_BYTES = 64 * 1024 * 1024
KINDS = frozenset(("auto", "low", "suspect", "manual"))
ANALYSIS_STATES = frozenset(("local_asr", "replay", "manual", "failed"))


class DraftError(ValueError):
    """User-visible draft failure. Never includes private data or paths."""


class DraftSourceMismatch(DraftError):
    """Draft belongs to different original WAV bytes."""


@dataclass(frozen=True)
class Region:
    """Half-open PCM frame bounds. Display and output use these exact bounds."""

    start: int
    end: int
    kind: str  # auto / low / suspect / manual

    @property
    def masked(self):
        return self.kind != "suspect"


def wav_bytes(params, pcm):
    out = BytesIO()
    with wave.open(out, "wb") as stream:
        stream.setparams(params)
        stream.writeframes(pcm)
    return out.getvalue()


def read_source(path):
    """Fingerprint the same immutable WAV bytes used to derive playback/export PCM."""
    try:
        source = Path(path).resolve()
        if not source.is_file():
            raise redact.InputError("Source must be a regular WAV file.")
        with source.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise redact.InputError("Source must be a regular WAV file.")
            if info.st_size < 12:
                raise redact.InputError("Cannot read source WAV. Use uncompressed PCM 16-bit.")
            if info.st_size > MAX_REVIEW_WAV_BYTES:
                raise redact.InputError("Review WAV exceeds the 64 MiB desktop limit.")
            header = stream.read(12)
            if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
                raise redact.InputError("Cannot read source WAV. Use uncompressed PCM 16-bit.")
            # Keep one bounded snapshot so the fingerprint and PCM are derived from
            # the same bytes, even if the selected path changes after opening.
            encoded = header + stream.read(info.st_size - len(header))
            if len(encoded) != info.st_size or stream.read(1):
                raise redact.InputError("Source WAV changed while reading.")
        source_sha256 = hashlib.sha256(encoded).hexdigest()
        params, raw = redact.read_wav(BytesIO(encoded))
    except (OSError, RuntimeError):
        raise redact.InputError("Cannot read source WAV.") from None
    return source, params, raw, source_sha256


def analyze(path, *, model_dir=None, words_path=None, allow_manual_fallback=False):
    """Run the same local detector as the CLI; bind ASR to the exact preview PCM."""
    if model_dir is not None and words_path is not None:
        raise ValueError("Choose at most one analysis source.")
    source, params, raw, source_sha256 = read_source(path)
    if model_dir is None and words_path is None:
        return ReviewSession(source, params, raw, [], analysis="manual",
                             source_sha256=source_sha256)
    try:
        if words_path is not None:
            words = redact.load_words(Path(words_path))
        else:
            words = redact.transcribe_local(BytesIO(wav_bytes(params, raw)), Path(model_dir))
        redact.validate_words(words, params.nframes / params.framerate)
    except redact.InputError:
        if not allow_manual_fallback:
            raise
        return ReviewSession(source, params, raw, [], analysis="failed",
                             source_sha256=source_sha256)
    return ReviewSession(source, params, raw, redact.detect(words),
                         analysis="replay" if words_path is not None else "local_asr",
                         source_sha256=source_sha256)


def decode_draft(path):
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise DraftError("Invalid draft file.")
            result[key] = value
        return result

    try:
        path = Path(path)
        if not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            data = stream.read(MAX_DRAFT_BYTES + 1)
        if len(data) > MAX_DRAFT_BYTES:
            raise DraftError("Draft exceeds the size limit.")
        payload = json.loads(data.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except OSError:
        raise DraftError("Cannot read draft file.") from None
    except (UnicodeError, ValueError, RecursionError):
        raise DraftError("Invalid draft file.") from None

    if not isinstance(payload, dict) or set(payload) != {
            "schema", "source_sha256", "analysis", "regions"} or payload["schema"] != DRAFT_SCHEMA:
        raise DraftError("Unsupported or invalid draft format.")
    digest, analysis = payload["source_sha256"], payload["analysis"]
    if (type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(analysis) is not str or analysis not in ANALYSIS_STATES):
        raise DraftError("Invalid draft source or analysis state.")
    rows = payload["regions"]
    if not isinstance(rows, list) or len(rows) > MAX_DRAFT_REGIONS:
        raise DraftError("Invalid draft range list.")
    regions = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3
                or type(row[0]) is not int or type(row[1]) is not int
                or not 0 <= row[0] < row[1]
                or type(row[2]) is not str or row[2] not in KINDS
                or (regions and row[0] < regions[-1].start)
                or (analysis in ("manual", "failed") and row[2] != "manual")):
            raise DraftError("Invalid draft range.")
        regions.append(Region(*row))
    return digest, analysis, regions


def restore_draft(draft_path, wav_path):
    """Reopen stored regions against an explicitly selected, byte-exact WAV."""
    digest, analysis, regions = decode_draft(draft_path)
    source, params, raw, source_sha256 = read_source(wav_path)
    if digest != source_sha256:
        raise DraftSourceMismatch("The selected WAV does not match this draft.")
    if any(region.end > params.nframes for region in regions):
        raise DraftError("Draft range exceeds the source recording.")
    session = ReviewSession(source, params, raw, [], analysis=analysis, source_sha256=source_sha256)
    session._regions = regions
    return session  # Confirmation is never serialized and cannot be restored.



class ReviewSession:
    def __init__(self, source, params, raw, findings, *, analysis="local_asr", source_sha256=None):
        self.source = source
        self.params = params
        self.original = raw
        self.analysis = analysis
        self._source_sha256 = source_sha256
        self._revision = 0
        self._confirmed = None
        self._regions = []
        # Reuse the CLI's real padded sample ranges, then edit at frame precision.
        masked_ranges = iter(redact.mask_pcm16(raw, self.rate, params.nchannels, findings)[1])
        for finding in findings:
            if finding["action"] == "review":
                # Show unmasked candidates separately until the reviewer decides.
                start = math.floor(finding["start"] * self.rate)
                end = math.ceil(finding["end"] * self.rate)
                kind = "suspect"
            else:
                start, end = next(masked_ranges)
                kind = {"mask": "auto", "mask_and_review": "low"}[finding["action"]]
            start = max(0, min(start, params.nframes - 1))
            end = min(params.nframes, max(start + 1, end))
            self._regions.append(Region(start, end, kind))
        self._regions.sort(key=lambda item: item.start)

    @property
    def rate(self):
        return self.params.framerate

    @property
    def regions(self):
        return tuple(self._regions)

    @property
    def unresolved(self):
        return sum(not item.masked for item in self._regions)

    @property
    def approved(self):
        return self._revision == self._confirmed

    def unconfirm(self):
        self._confirmed = None

    def confirm(self):
        if self.unresolved:
            raise ValueError("Review all ambiguous candidates before confirming.")
        self._confirmed = self._revision

    def _edit(self):
        self._revision += 1
        self.unconfirm()

    def set_mask(self, start, end, index=None):
        """Add or replace a mask. An edited range never receives a second pad."""
        self._edit()
        if type(start) is not int or type(end) is not int or not (
                0 <= start < end <= self.params.nframes):
            raise ValueError("Choose a nonempty range inside this recording.")
        if index is not None:
            if not 0 <= index < len(self._regions):
                raise ValueError("Invalid region.")
            self._regions.pop(index)
        item = Region(start, end, "manual")
        self._regions.append(item)
        self._regions.sort(key=lambda region: region.start)
        return next(i for i, r in enumerate(self._regions) if r is item)

    def remove(self, index):
        self._edit()
        if not 0 <= index < len(self._regions):
            raise ValueError("Invalid region.")
        self._regions.pop(index)

    def preview_pcm(self):
        masked = bytearray(self.original)
        frame_size = self.params.nchannels * 2
        for item in self._regions:
            if item.masked:
                lo, hi = item.start * frame_size, item.end * frame_size
                masked[lo:hi] = bytes(hi - lo)
        return bytes(masked)

    def save_draft(self, dest):
        """Persist regions and source fingerprint only, independent of approval."""
        dest = Path(dest)
        if not dest.name.lower().endswith(DRAFT_SUFFIX):
            raise DraftError("Choose a review draft filename.")
        if self._source_sha256 is None:
            raise DraftError("Reload the source WAV before saving a draft.")
        if len(self._regions) > MAX_DRAFT_REGIONS:
            raise DraftError("Draft exceeds the region limit.")
        if dest.is_symlink() or dest.exists() or dest.resolve() == self.source:
            raise FileExistsError("Choose a new draft filename.")
        data = (json.dumps({
            "schema": DRAFT_SCHEMA,
            "source_sha256": self._source_sha256,
            "analysis": self.analysis,
            "regions": [[r.start, r.end, r.kind] for r in self._regions],
        }, separators=(",", ":")) + "\n").encode("utf-8")
        if len(data) > MAX_DRAFT_BYTES:
            raise DraftError("Draft exceeds the size limit.")

        try:
            stage = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
            try:
                with stage:
                    stage.write(data)
                os.link(stage.name, dest)
            finally:
                Path(stage.name).unlink(missing_ok=True)
        except FileExistsError:
            raise FileExistsError("Choose a new draft filename.") from None
        except OSError:
            raise DraftError("Cannot write draft.") from None

    def export(self, dest):
        """Write the approved audio only. Never replace the original or any prior file."""
        if not self.approved:
            raise ValueError("Confirmation required for these edits.")
        dest = Path(dest)
        if dest.suffix.lower() != ".wav":
            raise ValueError("Choose a WAV file.")
        if dest.is_symlink() or dest.exists() or dest.resolve() == self.source:
            raise FileExistsError("Choose a new WAV filename.")
        stage = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
        try:
            with stage, wave.open(stage, "wb") as out:
                out.setparams(self.params)
                out.writeframes(self.preview_pcm())
            os.link(stage.name, dest)
        finally:
            Path(stage.name).unlink(missing_ok=True)
