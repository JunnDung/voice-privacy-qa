# Offline paired benchmark

This benchmark measures **time coverage**, not what a listener can still hear. It compares two detectors on exactly the same local ASR words and time boundaries. Neither the transcript nor the recognized number is written to a file. Keep the audio, manifest, generated reports, lock and any listening copies private.

## Prepare labels before running ASR

For a real evaluation, collect about 60 short, self-recorded or explicitly consented Vietnamese PCM16 WAVs. Use fictional test numbers only. Assign each person to **either** tuning **or** holdout, including all rerecordings, microphones, cuts and noisy variants of that person. Include positive and negative clips on each side. Cover digit sequences, colloquial groups, country prefixes, pauses, mixed readings and background noise. Include negatives such as prices, dates and order codes. Do not infer regional accuracy from a small or synthetic sample.

A human annotator who has not seen ASR predictions marks each complete phone number independently, from the onset of its first sound to the end of its last. Leave within-number pauses inside the interval. A second annotator should resolve uncertain boundaries before tuning. For a speech-only collateral measurement, also label **all** ordinary speech on every clip, excluding silence and phone intervals. If this has not been done, omit the optional field. For synthetic smoke checks, known component offsets may substitute for independent human labels; never describe that as a manual benchmark.

Use a private JSON array, e.g. `private/manifest.json`. The following rows illustrate the **schema**, not a sufficient corpus:

```json
[
  {"wav":"a.wav","speaker":"sA","split":"tune","case":"grouped","spans":[[0.54,3.11]],"ordinary":[[0.02,0.49],[3.26,4.16]]},
  {"wav":"b.wav","speaker":"sB","split":"holdout","case":"date","spans":[]}
]
```

- `wav`: relative to the manifest and within its directory. Do not use personal filenames.
- `speaker`: stable pseudonym, not a name; case-insensitive. Distinct speaker IDs and distinct PCM content are enforced across splits. This cannot check actual speaker identity or consent.
- `spans`: half-open intervals in seconds, ordered and disjoint. Use one entry per phone number, or an empty list for a negative clip. `ordinary`, if provided, has the same format without overlaps with phone intervals.
- Optional `case`: `single_digits`, `grouped`, `plus84`, `pause`, `noise`, `mixed`, `date`, `price`, `order`, `other`. Do not add transcripts, numbers, contact details or notes.

## Freeze, then evaluate

Install dependencies and download the pinned ASR snapshot as in the README. Disconnect the device. Run from the repository with the **same** model, files, library versions and code for both commands. Use new destinations in an existing private directory:

```sh
python benchmark.py tune --consented --manifest private/manifest.json --model-dir models/faster-whisper-small --lock private/params.json --report private/tune.json
python benchmark.py holdout --consented --manifest private/manifest.json --model-dir models/faster-whisper-small --lock private/params.json --report private/holdout.json
```

Use `--synthetic` instead of `--consented` for generated speech. Do not combine these data sources in a run. The default reuses a CPU INT8 Vietnamese model with word timestamps. To reproduce per-clip model loading, use `--cold` in **both** commands. A tuning-only manifest is allowed for exploration; add an independent holdout before the final tuning run.

The preflight validates both splits, fingerprints input data and checks for duplicate PCM. **Only the selected split goes through ASR.** Tuning evaluates a shared pad of 0–300 ms in 60 ms steps at a fixed 0.50 s gap. It minimizes, across both variants, the number of incompletely covered phone spans, then total excess masking, then pad size. The lock records the chosen value and experiment fingerprints. Keep the lock read-only: it catches accidental input drift, not deliberate tampering. Score holdout only after fixing all detector changes on tuning. If you later tune against a holdout result, collect a new independent holdout.

## Read results

- `uncovered_spans_proxy`: phone spans with **any** unmasked frame / all annotated phone spans. Even a silent gap can count. A fully covered annotation cannot rule out audible digits outside inaccurate labels.
- `masked_negative_clips`: negative clips with any nonempty actual mask / all negative clips. Review-only warnings are not masks.
- `excess_mask_seconds_including_silence`: duration of the union of masks minus its intersection with the phone annotations. Overlapping pads count once. `ordinary_speech_masked_seconds` is reported only if every clip has explicit ordinary-speech annotations; otherwise it is null, not zero.
- `p95_pipeline_ms`: nearest-rank p95 of WAV reading, PCM consistency check, local ASR and timestamp validation, then that detector and in-memory PCM rendering at the chosen pad. The shared work is timed once per clip and charged equally to both variants. This excludes initial corpus preflight, lock hashing, disk export, GUI and human time. `first_clip_ms` includes initial model startup; `warm_p95_pipeline_ms` excludes that clip in reuse mode. For 12 clips, p95 is the maximum, not a reliable production latency estimate.
- `errors`: one-based clip index within the selected split, optional span index, fixed case category and outcome. Keep at least three distinct error examples when available, including losses and ties. Diagnose and add regression cases only from tuning.

## Separate listening study (opt in)

1. Before inspecting outcomes, freeze the sample and listening protocol. A coordinator renders the initial, uncorrected masks for both variants on the same sample, including negatives. Verify the chosen padding in each render; do not silently substitute the CLI default. Keep each variant's playback level identical.
2. Assign random, opaque IDs and independently randomize playback order for each of two listeners. Do not reveal original audio, transcript, expected digits, timestamps, split or detector to the listeners. Keep the identity map separate and private. Use only audio covered by consent for this review.
3. Have each listener independently record whether **at least one digit can be understood**, with its approximate location if needed, but not the digit itself. Record uncertainty separately. Only after both finish, map locations back to annotated spans. Report each listener's numerator and denominator, disagreements and uncertain cases; document how disagreements were resolved. Negative-clip decisions and excess time remain separate metrics.
4. Do not publish listening copies. Delete them under the agreed retention policy. Until that study exists, leave `independent_listener_results` null and explicitly report that audibility is unknown.
