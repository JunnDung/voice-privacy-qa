# Architecture & Threat Model — Voice Privacy QA

## 1. Pipeline Overview

Voice Privacy QA separates **automated detection** (Stage 1: untrusted preview) from **human-approved export** (Stage 2: audited release).

```mermaid
flowchart LR
    A["Input WAV (PCM16)"] --> B["ASR Adapter (Local faster-whisper)\nor Replay JSON (--words)"]
    B --> C["Vietnamese Spoken Normalizer\n(normalize_vi.py)"]
    C --> D["Modular PII Detectors\n(phone, cccd, email, card, otp, bank)"]
    D --> E["Destructive PCM16 Masking\n(silence / beep / comfort_noise)"]
    A --> E
    E --> F["Acoustic Verifier\n(Zero-check + Boundary Energy Warnings)"]
    F --> G["Privacy Guard\n(assert_privacy_safe_payload)"]
    G --> H1["preview.wav"]
    G --> H2["review.json\n(state: review_required)"]
    G --> H3["review.html\n(CSP Offline-Locked)"]
    G --> H4["labels.txt\n(Audacity)"]
    H3 --> I["Human QA Reviewer\n(Listen ±1.5s, Adjust, Approve)"]
    H4 -. reference only .-> I
    I --> J["finalize CLI\n(Requires bound decisions and review report)"]
    A --> J
    J --> K["final.wav + audit.json (SHA-256)"]
```

## 2. Module Responsibilities

| Module | Purpose | Third-Party Deps |
| --- | --- | --- |
| `voice_privacy_qa/models.py` | Immutable `Word`, `Finding`, `ReviewDecision`, `RedactionConfig`, fail-closed timestamp validator, live-ASR timestamp sanitizer. | None |
| `voice_privacy_qa/privacy_guard.py` | Runtime anti-leakage guard rejecting forbidden keys (`text`, `transcript`, `value`), raw emails, long digit runs, and matched secrets; atomic file writes and path-collision refusal. | None |
| `voice_privacy_qa/normalize_vi.py` | Vietnamese spoken-number parser: single/regional/bilingual digits, compound tens/hundreds, repeated-digit shorthands, merged-token splitting (`sđt:...`, hyphenated words), Unicode NFD/NFC normalization, spoken `+84`, separators/hesitations, homonym exclusions (`chị Linh`, `thứ hai`, `sinh năm 1995`). | None |
| `voice_privacy_qa/detectors/` | Composable Presidio-style detectors (`phone`, `cccd`, `email`, `payment_card`, `otp`, `bank_account`, plus opt-in `dob` & review-only `person_name`, `address`), bank-name/OTP/email cue coverage, non-Luhn card review fallback, 1-token ASR corruption recovery, overlap resolution, and raw-digits baseline for QA comparison. Split into one module per detector family (`core`, `phone`, `cards`, `email`, `names`, `api`); `__init__.py` re-exports the original public API. | None |
| `voice_privacy_qa/audio.py` | Destructive multi-channel PCM16 replacement (`silence`, `beep`, `comfort_noise`), privacy-monotonic `--snap-to-silence` edge expansion, outer anti-click micro-fades, range merging, click-jump & boundary speech-energy verification, RIFF metadata-chunk detection (`LIST`/`INFO`/`bext`), and pre-flight `inspect_wav`. | None |
| `voice_privacy_qa/asr.py` | Strictly offline `faster-whisper` wrapper (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, pre-flight `model.bin` + `tokenizer.json` validation). | Optional (`faster-whisper`) |
| `voice_privacy_qa/review.py` + `review_template.html` | Audacity label export/import, CSP-locked offline HTML5 waveform reviewer (with live simulated-mask preview, filter bar, undo stack, `±50ms` nudges, session resume), and Stage-2 review via `review_contract.py` with source-bound integer-frame decisions and SHA-256 audit logging. The HTML shell lives in `review_template.html` (loaded via `importlib.resources`, shipped as package data) so UI markup is editable without touching Python. | None |
| `voice_privacy_qa/qa_eval/` | Audio-level QA evaluation metrics (peak 25ms-window acoustic RMS), built-in synthetic Vietnamese corpus, raw-digits vs. Vietnamese benchmark, alignment-drift sweep, ASR WER corruption stress test, silence-snap A/B, synthetic regression gate (`eval --gate`), and a separate two-listener audit scorer (Cohen’s κ). Split into `models`, `metrics`, `evaluator`, `corpus`, `benchmarks`, `reporting`, `blind_audit_metrics`; `__init__.py` re-exports the original public API. | None |
| `voice_privacy_qa/leak_probe.py` | Post-finalize ASR round-trip leak probe (`verify-final`): re-runs the detectors on words transcribed from the final WAV and exports only counts, kinds and timestamps (zero-transcript); optional `--audit` SHA-256 binding. A clear probe is a smoke alarm, not proof of no audible PII. | Optional (`faster-whisper`) |
| `voice_privacy_qa/cli/` & `redact.py` | Unified CLI (`redact`, `finalize`, `review-ui`, `inspect`, `eval`, `verify-final`, `audit-score`, `audit-form`, `corpus-check`, `batch`, `demo`) with 100% backwards compatibility for v0.1 direct CLI and Python imports. Split into `options.py` (shared flag schema + early numeric validation), `stage1.py`, `commands.py`, `batch.py` (batch/demo) and `parser.py` (parser + dispatcher); `__init__.py` re-exports the original API. All Stage-1 and probe numeric flags are finite/range validated before ASR or filesystem writes. | None |

## 3. Enforced Security & Privacy Invariants

1. **Zero-Transcript / Zero-PII Serialization Barrier**:
   - Every exported JSON report, template, audit log, and HTML UI payload is passed through `assert_privacy_safe_payload()` before touching disk.
   - During Stage 1, matched PII strings are passed in-memory as `forbidden_values` to confirm they never leak into the serialized report, and then discarded.
   - Reviewer `note_code` fields only accept controlled enum-like identifiers (`^[a-z0-9_.-]{1,64}$`), preventing reviewers from accidentally typing PII into free-text notes.
2. **Destructive Replacement Only (Never Mix)**:
   - Every masking mode overwrites all channels in `[lo, hi)` without reading original samples.
   - `silence` mode is verified sample-by-sample to be strictly `0`.
   - `beep` and `comfort_noise` modes are verified to have near-zero correlation with original audio inside masked regions.
   - Outer anti-click fades (`--fade-ms`) operate strictly *outside* `[lo, hi)`, never revealing samples inside the masked span.
3. **Fail-Closed Path & Timestamp Safety**:
   - All input/output paths must resolve to distinct files (input audio is never overwritten in place).
   - Writes are atomic (`tempfile` + `fsync` + `os.replace`) so crashes never leave half-written artifacts.
   - Unordered or out-of-bounds replay timestamps abort before writing any output.
4. **Offline Network Isolation**:
   - Core toolkit has zero network code.
   - Offline HTML reviewer enforces `Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob: data:; img-src data:; connect-src 'none'; form-action 'none'; base-uri 'none';`.
   - Local ASR forces `local_files_only=True` and sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`.

## 4. Threat Model & Out-of-Scope Risks

**Defends against:**
- Accidental export of raw transcripts or matched PII values in QA reports, label files, or review UIs.
- Partial/mixed audio masking that could be reversed by spectral subtraction or phase cancellation.
- Forced-alignment boundary clipping (mitigated via configurable padding + post-mask boundary speech-energy warnings + mandatory human preview).
- Accidental release with the wrong source, a pending detection, or a stale approval. Stage 2 requires the Stage 1 report, a matching WAV digest/layout, an explicit Mask or Unmask for every proposed finding, and a checksum of the current decision content after sign-off.
- Regrowing a masked interval due to different defaults. The Stage 1 plan stores first and exclusive end frame indices after padding/silence snap. Browser decisions edit those indices; Stage 2 renders them without extra timing transformations. Overlapping chosen ranges are merged; an Unmask choice does not subtract from another chosen Mask range.

**Out of scope (not solved by v0.3):**
- The sign-off checksum is a stale-state safeguard, not an authenticated signature or proof that a reviewer listened. A human-reviewed WAV can still contain missed sensitive speech.
- The browser's live A/B simulation uses the same boundaries but approximate replacement sound. Blind listeners should hear the final WAV, not the browser simulation.
- **Speaker voice biometrics / voiceprint re-identification**: timbre and prosody remain intact outside masked spans.
- **Unstructured conversational PII**: names, street addresses, workplaces, or rare contextual identifiers outside the implemented detector classes.
- **Compromised local workstation or OS swap/memory forensics**: this tool assumes a trusted local machine.
- **Audio codec metadata outside WAV PCM16**: callers converting from MP3/M4A should strip container metadata (ID3 tags, EXIF/QuickTime atoms) before conversion.

## 5. Adding a Custom Detector

Implement the `Detector` protocol in the matching `voice_privacy_qa/detectors/` module (`phone.py`, `cards.py`, `email.py`, `names.py`, or a new module imported from `api.py`) and register it in `DETECTOR_REGISTRY` (defined in `detectors/api.py`):

```python
class CustomDetector:
    name = "custom_vietnamese_ner"
    entity = "person_name"

    def detect(self, ctx: DetectionContext) -> list[_Candidate]:
        # Inspect ctx.words / ctx.tokens locally.
        # Return _Candidate(finding=Finding(...), priority=85, secret_value=...)
        # NEVER store raw text in Finding.reasons or any exported field.
        return []
```
