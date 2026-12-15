# Milestone 1: offline ASR smoke check

**Result: passed on Linux with two Vietnamese synthetic-speech WAVs.** This shows that the local ASR → candidate detection → audio preview → review JSON path runs without network access. It does not measure how many digits a person can still hear. Human-voice coverage, independent listener scores, false positives on a holdout set, and p95 latency are not measured.

## Setup and evidence

- Baseline: main at `7af6d5b`; all 8 existing unit tests passed before changes. Final suite: 18/18, including those same 8 tests.
- Tested on Debian GNU/Linux 13, x86-64, AMD EPYC 9V45, 9 logical CPUs visible, Python 3.12.16. No GPU.
- ASR model: [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small), CTranslate2 snapshot `536b0662742c02347bc0e980a01041f333bce120`. faster-whisper 1.2.1, CTranslate2 4.6.2, PyAV 16.1.0, NumPy 2.5.5 and Hub 2.7.0 in the test environment. Vietnamese (`vi`), CPU INT8, local files only, word timestamps enabled, other transcription settings unchanged. The existing 0.18 s mask pad was not tuned.
- Fixture source: locally synthesized with Piper 1.9.1, [vi_VN/vais1000/medium voice](https://huggingface.co/rhasspy/piper-voices/tree/58a8b9408e89ae616f72cdef2df05ebce43aa58d/vi/vi_VN/vais1000/medium), mono PCM16, 22,050 Hz. No real contact data; no recordings or transcripts checked into Git.
- The harness applies a Linux seccomp filter before spawning the actual CLI, explicitly checks that both IPv4 and IPv6 socket creation fail with EPERM, and denies connection and io_uring setup calls. It disables the backend's optional UCX VFS diagnostic socket in the child. Neither an offline environment variable nor a replay simulates the ASR run.

| Local fixture | Result |
| --- | --- |
| One number read digit by digit, with ordinary words on either side (4.50 s) | One mask interval; reported samples zeroed, all other samples unchanged. 3.04 s wall clock, including process/model startup. |
| Ordinary sentence with a price, no phone number (2.86 s) | No mask intervals; PCM unchanged. Still marked `review_required`. 2.21 s wall clock. |
| Empty valid WAV, corrupt WAV, complete WAV with missing model | Nonzero exit with a clear message, no preview or report. Unit tests also covered a zero-byte file and a truncated WAV. |

For both successful cases the original file digest was unchanged. The CLI produced no stdout or stderr; the review JSON was checked for its allowlisted fields and value shapes, with no transcript, recognized number or private path. One example per type is a smoke check, not an accuracy rate.

## Re-run

Install dependencies and provision the pinned model before disabling network (see the README). Obtain two local Vietnamese PCM16 WAVs: one reading a fictional mobile number steadily inside ordinary speech, and one mentioning a price and no phone. Use only synthesized or consented audio. Keep the fixtures local and pass their actual filenames in place of the examples below.

```sh
python -m unittest -v
python scripts/check_offline.py --wav private-fixtures/positive.wav --model-dir models/faster-whisper-small
python scripts/check_offline.py --wav private-fixtures/negative.wav --model-dir models/faster-whisper-small --expect no-mask
```

The harness requires Linux with `libseccomp.so.2` and fails rather than silently continuing when the filter cannot be applied. It verifies temporary preview/report files and removes them on exit. To retain a local preview for listening, run the README CLI command on a disconnected machine with new output names. The Linux smoke results do not certify Windows deployment; repeat the CLI check offline there separately.

## Issues found during the first run

1. An unpinned PyAV release rejected the decoder argument used by the selected faster-whisper version. Pinned the verified compatible version.
2. Real ASR produced NumPy timestamp scalars. Normalize ASR values to Python floats before checking ranges; keep malformed replay JSON rejected.
3. v0.1 could write a preview before discovering that the report was not writable. Complete both files in temporary staging and publish the preview only after the report. No overwrite on reruns.

Next milestone: collect the consented, speaker-separated benchmark, freeze padding on the tuning split, then measure audible leakage with independent listeners before making performance claims.
