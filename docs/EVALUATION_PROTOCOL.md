# Real-Speech Privacy QA Evaluation Protocol

This document defines the measurable validation procedure required before using Voice Privacy QA on real Vietnamese recordings. Synthetic tests in `voice_privacy_qa/qa_eval.py` verify logic and audio mechanics only; they **do not** measure real-speech privacy risk.

---

## 1. Corpus Design & Ethics

1. **Consent & Synthetic Content Only**:
   - Record consenting speakers reading **100% fictitious** phone numbers, CCCD-formatted numbers, emails, test card numbers, and non-PII negative sentences.
   - **Never** commit real audio files, real personal numbers, or private ASR transcripts to Git. Keep evaluation data under `private/` or `recordings/` (already ignored in `.gitignore`).
2. **Speaker-Disjoint Splits**:
   - Partition speakers cleanly into `dev` (used to tune `max_gap`, `pad_before`, `pad_after`, `low_confidence_threshold`) and `test` (held out strictly for final reporting).
   - Include regional accent diversity (Northern, Central, Southern Vietnamese) and realistic acoustic conditions (clean mic, phone-band 8 kHz, background office/cafe noise).
3. **Required Scenario Coverage**:
   - Digit-by-digit spoken phones (`không chín tám bảy...`)
   - Regional variants (`linh`, `lẻ`, `nhăm`, `lăm`, `mốt`, `tư`, `bẩy`)
   - Compound spoken numbers (`sáu mươi lăm`, `bốn trăm linh năm`, `ba trăm bốn lăm`)
   - Repeated-digit shorthands (`đôi không`, `tam hoa sáu`, `tứ quý chín`)
   - International `+84` / `cộng tám tư` and Vietnamese landlines (`024...`, `028...`)
   - Breath pauses, hesitations (`ờ`, `à`, `ừm`), and fast speech
   - Non-PII negative recordings (dates, money amounts, order codes, toll-free `1800`/`1900`, personal names like `chị Linh` / `anh Tư`, days of week `thứ hai..bảy`)

---

## 2. Independent Ground-Truth Labeling

Ground-truth sensitive audio spans MUST be annotated **directly on the waveform** (e.g., in Audacity), **independently of ASR output**:

1. Load each recording into Audacity.
2. Mark the exact acoustic onset (first audible phoneme) and offset (last audible phoneme/release) of every sensitive utterance on a label track.
3. Export labels and build a local manifest in the layout of [the synthetic example](../examples/corpus.synthetic.json). It has a top-level schema version of `vpqa.corpus.1` and a list of cases. Each case requires a unique pseudonymous case ID, consistent speaker slot, split, role, duration in seconds, timestamped words, and independent ground-truth spans (empty for a verified negative). Scope identifiers by dataset as appropriate; if the same speaker is known to occur in several sources, use one slot across them. Do not substitute clip IDs for missing speaker IDs.
4. Use role `public_speech_control` only for screened negative examples: provide `rights_reviewed: true`, `negative_screened: true` and no sensitive spans. For `consented_targeted`, attest `rights_reviewed: true` and `fictitious_identifiers_only: true`. Both require `source_pcm_sha256`: SHA-256 of the source audio's decoded little-endian PCM16 frame bytes (not the WAV container). Compute these consistently before optional noise perturbation or re-encoding. Keep the digests, labels and recordings local; the tool never verifies the audio or the legal/ethical attestations.
5. Keep train/dev/test separate. The preflight rejects repeated normalized IDs, speaker slots across splits, repeated supplied PCM digests, equal normalized timed-word replays, and malformed or overlapping annotations. It cannot see aliases, near-duplicate audio, or incorrect metadata; do not present a pass as evidence of identical people being excluded when identity information is unavailable.

```bash
python redact.py corpus-check private/corpus.json --json-out private/preflight.json
python redact.py eval --corpus private/corpus.json --role consented_targeted --split test --json-out private/eval.json
```

The second command validates the *entire* manifest before selecting one role and split, so a cross-split duplicate cannot be hidden by filtering. Both commands emit aggregate counts only; they do not open WAVs. Metadata attestation is not verification of rights, identity, annotation quality or audio contents. Legacy JSON arrays still replay with a clear `legacy_unverified` marker. A negative-only cohort reports recall as N/A, not 100%. These runs report `real_speech_measured: false`: even a manifest from recorded speech is only timestamp replay. The separate built-in acoustic test operates on synthesized tones.

---

## 3. Two-Listener Blind Audible-Leakage Audit

Use the offline [Vietnamese blind listening walkthrough](KIEM_NGHE_MU.md). Start from Stage 2 exports, not WaveForm Review previews. Keep the coordinator key (labels and opaque A/B clip mapping) private. Each listener receives only neutral clip IDs and timestamp marker forms. Do not capture the actual digits, content, identity or paths. In practice, the moderator must verify the correct WAV copies, permissions, and listener independence; JSON validation cannot establish those facts.

For the digit-span union endpoint, report both its numerator/denominator and the number of declared independent speaker clusters. The scorer can produce an exploratory speaker-cluster bootstrap interval; when the cluster information or effective sample is inadequate, retain the counts without an interval. Do not treat multiple spans from one clip or speaker, or reports by the two fixed listeners, as independent replicates.

The legacy span-flag scorer still accepts two JSON lists of span_id, audible_leak and optional boundary_warning_present. It rejects string booleans and repeated IDs, and labels the output legacy_unverified_span_flags. This route does **not** blind listeners to the positions of sensitive intervals; prefer the timestamp-only forms.

---

## 4. Minimum Reporting Checklist

Any benchmark claim published for Voice Privacy QA should report all of the following side-by-side (comparing `raw_digits_baseline` vs. `vietnamese_detector` on the held-out `test` split):

1. `real_speech_measured` (`true` / `false`) + number of clips, total audio minutes, and number of disjoint test speakers
2. ASR model name/size/quantization and Vietnamese WER on the test split
3. **Uncovered sensitive-span rate** (time coverage), a separately named synthetic acoustic proxy if used, and **Two-Listener Blind Audible Leakage Rate** from the finalized WAVs
4. Total and maximum single-span residual leaked duration (ms)
5. **False-Redaction Rate** and **Negative-Case FP Rate**
6. **Over-Redaction Duration** (seconds and `%` of non-sensitive speech lost)
7. End-to-end latency (ASR + detection + masking, RTF on target CPU)
