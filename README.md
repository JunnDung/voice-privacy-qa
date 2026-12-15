# Voice Privacy QA

An offline-first CLI for previewing Vietnamese phone-number redaction in PCM16 WAV audio. The preview is **not approved for release**. An empty findings list is not a safety guarantee; listen to the whole export before using it.

## Install while online

Use Python 3.12 for the tested ASR setup. The replay mode and unit tests use only the standard library (Python 3.10+).

```sh
python -m pip install -r requirements-asr.txt
hf download Systran/faster-whisper-small \
  --revision 536b0662742c02347bc0e980a01041f333bce120 \
  --local-dir models/faster-whisper-small \
  --include model.bin config.json tokenizer.json vocabulary.txt
```

## Run after disconnecting

```sh
python -m unittest -v
python redact.py sample.wav preview.wav --model-dir models/faster-whisper-small --report review.json
```

The original WAV is never written to. Use separate, unused output names on a local filesystem that supports hard links (e.g., NTFS or ext4). The CLI publishes the complete JSON report before the complete audio preview and refuses to replace existing files. The report contains review status, time intervals, and mask sample ranges, not recognized speech, recognized numbers, or input paths. Treat both files as private: audio outside the marked intervals has not been cleaned, and time intervals still describe the recording.

To replay existing local timestamp data without ASR, replace `--model-dir …` with `--words words.json`. The JSON is an array of objects with `text`, `start`, `end`, and optional `confidence`; keep it off GitHub. Time values are in seconds.

On Linux with libseccomp, run the [milestone smoke check](docs/offline-smoke.md) for evidence with sockets blocked. Only phone numbers are in scope. A human-listener benchmark has not been run.

## Review, listen, correct, then export

Run on a graphical desktop with Python's Tk support. Windows uses native WAV playback; Linux and macOS need FFmpeg's `ffplay` on PATH and a working local audio device.

```sh
python review_app.py --model-dir models/faster-whisper-small
```

Open a PCM16 WAV, compare the original and masked playback, then edit or add ranges on the waveform or by entering seconds. Amber rows need attention. Ambiguous candidates remain unmasked until you choose to mask or dismiss them. Listen to the whole current masked version even when no candidates were found. Confirm to enable export. An edit clears confirmation. Export uses a new WAV filename and never changes the source.

### Resume a review locally

The desktop review app accepts PCM16 WAV containers up to 64 MiB. Save a review draft to pause before export. Reopen the draft with the exact original WAV; a byte-for-byte copy works even if renamed. The draft contains frame ranges, their review state, and a source fingerprint, not audio, transcripts, or the source path. Keep it private. Reopening a draft never restores export approval: listen again, resolve any ambiguous ranges, and confirm the current result.

## Compare detectors

The preset remains `legacy` in both the CLI and review app. For experiments, the CLI accepts `--detector digits_only` and `--detector vi_normalized`. See the [benchmark protocol](docs/benchmark-method.md) and [v0.2 synthetic results](docs/v0.2-results.md). These results measure mask time coverage only; there is no verified audible leakage rate on real voices yet.

### Manual review without a model

Run `python review_app.py` without a model to mark regions yourself. If ASR or replay fails on a valid WAV, the review app opens it in clearly labeled manual mode with **no automatic masks** and export still locked until explicit confirmation. A malformed audio file is not opened. Confirming is not proof that no digits remain.

### Prepare the corpus offline

Use the [recording and intake protocol](docs/corpus-intake.md) to create a 60-clip plan and check WAV validity, pending annotations, speaker-slot separation and duplicate audio before running ASR. The checker prints aggregate counts, not filenames, participant IDs or spoken content. Keep all actual study materials in `private/`. Structural readiness does not establish consent, label accuracy or redaction performance.

### Measure what listeners can hear

Follow the [private, blinded listening workflow](docs/listening-study.md). It prepares two separate listener folders from the frozen holdout and scores independently completed forms. No service receives audio or transcripts.
