"""Strictly offline local ASR adapter (optional faster-whisper integration).

This module has zero import-time third-party dependencies. `faster_whisper`
is imported lazily only when `--model-dir` is explicitly requested.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from voice_privacy_qa.models import Word, sanitize_asr_words

REQUIRED_MODEL_FILES = ("model.bin", "tokenizer.json")
OPTIONAL_MODEL_FILES = ("config.json", "vocabulary.json", "vocabulary.txt")


@dataclass(frozen=True)
class LocalASRResult:
    """Result of an offline ASR run with timestamp sanitizer diagnostics."""

    words: tuple[Word, ...]
    warnings: tuple[str, ...]
    language: str
    model_dir_name: str  # basename only; avoids leaking full local user paths in reports


def validate_local_model_dir(model_path: Path) -> Path:
    """Verify that a pre-installed local CTranslate2 Whisper directory is complete."""
    path = Path(model_path)
    if not path.is_dir():
        raise ValueError(
            f"Local model directory does not exist: {path}. "
            "Download a CTranslate2 Whisper model offline before running."
        )
    missing = [name for name in REQUIRED_MODEL_FILES if not (path / name).is_file()]
    if missing:
        raise ValueError(
            "Use a previously installed local CTranslate2 model with "
            "model.bin and tokenizer.json (missing: " + ", ".join(missing) + ")."
        )
    return path.resolve()


def transcribe_local(
    audio_path: Path,
    model_path: Path,
    *,
    language: str = "vi",
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
    beam_size: int = 5,
    audio_duration: float | None = None,
) -> list[Word]:
    """Run strictly-offline local faster-whisper transcription returning Words."""
    result = transcribe_local_detailed(
        audio_path,
        model_path,
        language=language,
        device=device,
        compute_type=compute_type,
        vad_filter=vad_filter,
        beam_size=beam_size,
        audio_duration=audio_duration,
    )
    return list(result.words)


def transcribe_local_detailed(
    audio_path: Path,
    model_path: Path,
    *,
    language: str = "vi",
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
    beam_size: int = 5,
    audio_duration: float | None = None,
) -> LocalASRResult:
    """Run strictly-offline faster-whisper with env offline locks and timestamp hygiene."""
    resolved_model = validate_local_model_dir(model_path)

    # Enforce offline HuggingFace / Hub flags during local model loading.
    prev_hf = os.environ.get("HF_HUB_OFFLINE")
    prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install optional ASR support with "
                "`pip install -e .[asr]` or use `--words` replay mode (zero dependencies)."
            ) from exc

        model = WhisperModel(
            str(resolved_model),
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
        segments, _info = model.transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True,
            vad_filter=vad_filter,
            beam_size=beam_size,
        )
        raw_words = [
            Word(
                text=w.word,
                start=float(w.start),
                end=float(w.end),
                confidence=None if w.probability is None else float(w.probability),
            )
            for segment in segments
            for w in (segment.words or [])
        ]
    finally:
        if prev_hf is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf
        if prev_tf is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = prev_tf

    warnings: list[str] = []
    words = raw_words
    if audio_duration is not None:
        words, warnings = sanitize_asr_words(raw_words, duration=audio_duration)

    return LocalASRResult(
        words=tuple(words),
        warnings=tuple(warnings),
        language=language,
        model_dir_name=resolved_model.name,
    )
