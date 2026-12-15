# Corpus intake: 60 consented Vietnamese WAVs

This is a collection template and an offline data-quality check, **not** a recorded corpus, an accuracy report or a consent system. No models, cloud services, personal data, real contacts, or network access are needed.

## 1. Agree on recording and listening rights before collecting

Recruit six consenting speakers if possible. Before recording, agree who may record, annotate and listen; how and where the files will be stored; and when the original recordings, review copies and private notes will be deleted. If a two-listener study is planned, explain that those listeners may hear mistakes left in intentionally masked clips. Participation is voluntary. Manage any withdrawal before analyzing or sharing the results.

Keep consent records and the speaker-code key **separate** from the audio and manifest, in your agreed private storage. The manifest holds only random codes, file references and intervals. No names, contact details, recording scripts, transcripts or sensitive examples belong in the repo. Never record someone else's unscripted conversation or copy a number from contacts or a real order. Do not submit demo audio that was authorized only for testing.

## 2. Assign whole speakers before recording

From a checkout, create a private local directory and a plan (PowerShell, cmd or POSIX shell):

```sh
mkdir private
python corpus_intake.py plan --out private/manifest.json
```

Create `private/wav/` and save each recording under its planned role. If a directory already exists, keep it; the tool does not replace an existing manifest. The generated names (`t01-01.wav` etc.) are slots, not participant identities. Privately assign each speaker to one slot. Keep each speaker in one split even across retakes, converted copies, or a changed microphone. Do not move clips across splits after looking at results.

Each split has three speakers, 30 clips, 20 positive clips and 10 controls. The plan gives each split six individual-digit, four grouped, three prefix, three pause, two noise and two mixed positives; it also gives three date, three price, three order-code and one other negative. If fewer speakers consent, create a smaller, honest development split and report that limitation. Do not turn two recordings of one person into two participant IDs or claim regional generalization from six people. Aim for a range of natural speaking styles without putting private demographic attributes in this manifest.

## 3. Record short, clearly labelled cases locally

Use short clips (about 3–10 seconds), mono PCM16 WAV at a consistent sample rate if possible (16 kHz is adequate). Turn off cloud backup in the recorder or use a private local recording location. Use a bit of ordinary speech before and after the target. Keep different clips genuinely independent; do not create a holdout by recoding a tuning clip. For the noise condition use benign background noise without incidental speech, names or contact data.

For positives, use only a test sequence reserved or approved for the local exercise, in a shape that the phone detector is meant to support. Do not dial or send a message to any sequence. A random real-looking sequence is not evidence of being non-dialable; if no safe test sequence is available yet, record negatives first and leave positive slots pending. Partial fragments below illustrate delivery, **not** full phone fixtures:

| Case | Example to guide delivery |
| --- | --- |
| `single_digits` | “Đây là số thử: [đọc từng chữ số từ kịch bản giả lập]. Anh ghi lại nhé.” |
| `grouped` | Read the permitted fixture in chunks, including a fragment like “bốn mươi hai”, rather than repeating digit-by-digit. |
| `plus84` | “Cộng tám bốn…” plus the authorized fictional fixture for the branch; never substitute a real national number. |
| `pause` / `noise` / `mixed` | Add a natural breath between chunks, use soft non-speech background noise, or mix grouped and single-digit readings. |
| `date` | “Hẹn thứ Hai, ngày mười hai tháng sáu.” |
| `price` | “Cuốn này giá một trăm hai mươi nghìn đồng.” |
| `order` / `other` | “Mã mẫu là ZP-TEST-17.” / “Nhớ đóng cửa sổ.” No phone should be present in a negative recording. |

## 4. Annotate without ASR

Listen in a local waveform editor or the project's offline review screen in manual-only mode. Mark, by hand, the time from the phone span's first audible sound to the end of its last sound. Keep an internal pause inside the span; separate multiple phone sequences. Ask another person to resolve ambiguous cases without showing them ASR. Do not use the review application's exported masks as ground truth. Copy the resulting **time boundaries only** to the manifest.

Replace a draft `"spans": null` with `"spans": [[0.47, 3.21]]` (positive example), or with `"spans": []` **only after listening and verifying a negative**. Keep spans ordered, in seconds, within audio and non-overlapping. If annotation intervals abut and exporter rounding makes them overlap by one sample, snap the shared boundary to a sample in the editor rather than shrinking the phone annotation. Review each label again before locking the split.

To measure loss of ordinary speech rather than excess masking that could include silence, use optional `"ordinary": [[0.02, 0.45], [3.35, 4.14]]` on every clip with speech, or `"ordinary": []` if independently confirmed none. Those intervals must not overlap phone spans. Omit `ordinary` when not yet labelled; the benchmark will not report unknown loss as zero.

## 5. Preflight and keep reports private

Only run the following when you have permission for local processing. The flag is your commitment to handle the recordings properly, not proof of consent:

```sh
python corpus_intake.py check --manifest private/manifest.json --consented
```

The command reads local PCM and reports aggregate counts only. It does not run ASR, change the manifest, store fingerprints, or output recognized text, recordings, paths or speaker codes. Optional `--local-row-hints` includes only 1-based row positions to repair issues; do not send that report outside the study. The manifest intake cap is 2 MiB or 512 rows; the WAV intake cap is 32 MiB per clip. Keep recordings short.

- **Exit 0**: both splits have valid positive and negative clips, no flagged issue rows. If `target_sixty_clip_plan_met` is false, the set is usable for development, not enough for the planned collection.
- **Exit 1**: inspect `issue_row_counts` and per-split counts. Pending labels are not negatives; missing files, exact PCM duplicates, cross-split speaker-code reuse, invalid WAVs/intervals and case-label contradictions are blocking. In a positive test with an approved fictional phone fixture, choose the relevant positive case rather than labeling it as a negative.
- **Exit 2**: invalid invocation or manifest could not be read. The tool never prints the failing path.

The check spots exact duplicates, not rerecordings and near-duplicates. A passed collection target does not establish actual speaker identity, consent, annotation accuracy, regional generalization, audibility or completed ordinary-speech labels. Without independent ordinary-speech labels for every measured clip, there is no measured ordinary-speech loss. Account for identities, consent and accuracy manually. Once the set is ready, run the [frozen paired benchmark](benchmark-method.md) without changing the data between splits, then the [blind listening study](listening-study.md) only with two consenting, independent listeners.
