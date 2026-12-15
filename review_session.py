"""Offline, in-memory review state. No transcript survives the analysis step."""
from dataclasses import dataclass
from io import BytesIO
import math
import os
from pathlib import Path
import tempfile
import wave

import redact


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


def analyze(path, *, model_dir=None, words_path=None, allow_manual_fallback=False):
    """Run the same local detector as the CLI; bind ASR to the exact preview PCM."""
    if model_dir is not None and words_path is not None:
        raise ValueError("Choose at most one analysis source.")
    source = Path(path).resolve()
    with source.open("rb") as stream:
        params, raw = redact.read_wav(stream)
    if model_dir is None and words_path is None:
        return ReviewSession(source, params, raw, [], analysis="manual")
    try:
        if words_path is not None:
            words = redact.load_words(Path(words_path))
        else:
            words = redact.transcribe_local(BytesIO(wav_bytes(params, raw)), Path(model_dir))
        redact.validate_words(words, params.nframes / params.framerate)
    except redact.InputError:
        if not allow_manual_fallback:
            raise
        return ReviewSession(source, params, raw, [], analysis="failed")
    return ReviewSession(source, params, raw, redact.detect(words),
                         analysis="replay" if words_path is not None else "local_asr")


class ReviewSession:
    def __init__(self, source, params, raw, findings, *, analysis="local_asr"):
        self.source = source
        self.params = params
        self.original = raw
        self.analysis = analysis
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
