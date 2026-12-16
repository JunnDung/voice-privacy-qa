"""Audio-level Privacy QA evaluation, baseline comparison, and ASR stress-test harness.

Measures proxies for speech privacy:
- Uncovered time in annotated sensitive intervals; this is not human audibility
- Residual energy checks on generated PCM16 tones
- False redaction rate (especially on pure non-PII negative recordings)
- Over-redaction cost (excess non-sensitive audio masked)
- Head-to-head comparison: raw-digits baseline vs Vietnamese spoken-form detector
- Alignment-drift & padding trade-off sweep

NOTE: The benchmark does not read recordings. Real-speech accuracy must be measured
separately on consented Vietnamese recordings, not inferred from `--corpus`.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

from voice_privacy_qa.audio import mask_pcm16
from voice_privacy_qa.corpus_preflight import CorpusInputError, SPLITS, load_local_json, validate_manifest
from voice_privacy_qa.detectors import detect_findings, detect_raw_digits_baseline
from voice_privacy_qa.models import Finding, MaskMode, RedactionConfig, Word


@dataclass(frozen=True)
class GroundTruthSpan:
    """Independent audio ground-truth sensitive interval (seconds)."""

    start: float
    end: float
    kind: str


@dataclass(frozen=True)
class EvalCase:
    """One labeled QA evaluation recording (timestamped words + independent GT spans)."""

    case_id: str
    category: str
    speaker_id: str
    split: str  # "dev" or "test"
    duration: float
    words: tuple[Word, ...]
    ground_truth: tuple[GroundTruthSpan, ...]
    synthetic: bool | None = True


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned = sorted((max(0.0, a), max(0.0, b)) for a, b in intervals if b > a)
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _overlap_duration(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _total_overlap(span: tuple[float, float], intervals: Sequence[tuple[float, float]]) -> float:
    return sum(_overlap_duration(span, iv) for iv in intervals)


def synthesize_case_pcm16(case: EvalCase, rate: int = 8000) -> bytes:
    """Generate a synthetic PCM16 mono track with speech-band tones during words."""
    total_frames = max(1, int(math.ceil(case.duration * rate)))
    rng = random.Random(case.case_id)
    samples = array("h", [0] * total_frames)

    # Low background room floor (~ -50 dBFS)
    for i in range(total_frames):
        samples[i] = int(round(rng.gauss(0.0, 90.0)))

    # Add distinct speech-band tone bursts over each word interval
    for idx, w in enumerate(case.words):
        lo = max(0, min(total_frames, int(math.floor(w.start * rate))))
        hi = max(lo, min(total_frames, int(math.ceil(w.end * rate))))
        freq = 260.0 + (idx % 7) * 55.0
        for i in range(lo, hi):
            tone = 5200.0 * math.sin(2.0 * math.pi * freq * i / rate)
            samples[i] = max(-32768, min(32767, samples[i] + int(round(tone))))

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _peak_window_rms(arr: array, lo: int, hi: int, win: int) -> float:
    """Compute peak short-window RMS inside [lo, hi) so a single leaked syllable isn't diluted."""
    if hi <= lo:
        return 0.0
    step = max(1, win // 2)
    peak = 0.0
    pos = lo
    while pos < hi:
        end = min(hi, pos + win)
        if end - pos >= max(1, win // 3):
            rms = math.sqrt(sum(s * s for s in arr[pos:end]) / (end - pos))
            if rms > peak:
                peak = rms
        if end == hi:
            break
        pos += step
    return peak


def evaluate_detector(
    corpus: Sequence[EvalCase],
    detector_fn: Callable[[Sequence[Word]], list[Finding]],
    *,
    pad_before: float = 0.18,
    pad_after: float = 0.18,
    verify_audio: bool = True,
    rate: int = 8000,
    leak_tolerance_sec: float = 0.005,
) -> dict[str, Any]:
    """Evaluate a detector on a corpus using audio-level privacy & utility metrics."""
    total_gt_spans = 0
    fully_covered_spans = 0
    leaked_spans = 0
    acoustic_leaked_spans = 0
    total_leaked_sec = 0.0
    max_leaked_sec = 0.0

    total_masked_intervals = 0
    fp_masked_intervals = 0
    negative_cases = 0
    negative_cases_with_fp = 0

    total_audio_sec = 0.0
    total_gt_sec = 0.0
    total_masked_sec = 0.0
    total_over_redacted_sec = 0.0
    total_fp_masked_sec = 0.0
    total_pad_over_sec = 0.0

    iou_values: list[float] = []
    latencies_ms: list[float] = []
    review_flagged_findings = 0
    total_findings = 0

    by_category: dict[str, dict[str, Any]] = {}
    by_split: dict[str, dict[str, Any]] = {}

    def _bucket(mapping: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        if key not in mapping:
            mapping[key] = {
                "cases": 0,
                "gt_spans": 0,
                "fully_covered": 0,
                "leaked_spans": 0,
                "fp_intervals": 0,
                "leaked_ms": 0.0,
                "over_redacted_ms": 0.0,
            }
        return mapping[key]

    for case in corpus:
        cat_b = _bucket(by_category, case.category)
        spl_b = _bucket(by_split, case.split)
        cat_b["cases"] += 1
        spl_b["cases"] += 1
        total_audio_sec += case.duration

        t0 = time.perf_counter()
        findings = detector_fn(case.words)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        total_findings += len(findings)
        review_flagged_findings += sum(1 for f in findings if "review" in f.action)

        masked_raw_intervals = [
            (max(0.0, f.start - pad_before), min(case.duration, f.end + pad_after))
            for f in findings
            if f.action.startswith("mask")
        ]
        masked_intervals = _merge_intervals(masked_raw_intervals)
        gt_intervals = _merge_intervals([(g.start, g.end) for g in case.ground_truth])

        # Optional PCM16 verification on synthesized audio
        masked_pcm: bytes | None = None
        if verify_audio:
            orig_pcm = synthesize_case_pcm16(case, rate=rate)
            masked_pcm, _ranges = mask_pcm16(
                orig_pcm,
                rate,
                1,
                findings,
                pad_before=pad_before,
                pad_after=pad_after,
                mode=MaskMode.SILENCE,
            )

        if not case.ground_truth:
            negative_cases += 1
            if masked_intervals:
                negative_cases_with_fp += 1

        # Evaluate each ground-truth sensitive span for residual leakage
        for gt in case.ground_truth:
            total_gt_spans += 1
            cat_b["gt_spans"] += 1
            spl_b["gt_spans"] += 1
            gt_dur = max(0.0, gt.end - gt.start)
            total_gt_sec += gt_dur

            covered = _total_overlap((gt.start, gt.end), masked_intervals)
            uncovered = max(0.0, gt_dur - covered)
            if uncovered <= leak_tolerance_sec:
                fully_covered_spans += 1
                cat_b["fully_covered"] += 1
                spl_b["fully_covered"] += 1
            else:
                leaked_spans += 1
                cat_b["leaked_spans"] += 1
                spl_b["leaked_spans"] += 1
                total_leaked_sec += uncovered
                max_leaked_sec = max(max_leaked_sec, uncovered)
                cat_b["leaked_ms"] += uncovered * 1000.0
                spl_b["leaked_ms"] += uncovered * 1000.0

                # Check if ANY short speech window (25ms) inside GT still has residual speech energy
                if masked_pcm is not None:
                    arr = array("h")
                    arr.frombytes(masked_pcm)
                    lo = max(0, int(math.floor(gt.start * rate)))
                    hi = min(len(arr), int(math.ceil(gt.end * rate)))
                    if _peak_window_rms(arr, lo, hi, max(1, int(rate * 0.025))) > 500.0:
                        acoustic_leaked_spans += 1

            # Best temporal IoU against overlapping masked intervals
            overlapping = [iv for iv in masked_intervals if _overlap_duration((gt.start, gt.end), iv) > 0]
            if overlapping:
                union_dur = gt_dur + sum(iv[1] - iv[0] for iv in overlapping) - covered
                iou_values.append(covered / union_dur if union_dur > 0 else 0.0)
            else:
                iou_values.append(0.0)

        # Evaluate masked intervals for false positives & over-redaction
        for iv in masked_intervals:
            total_masked_intervals += 1
            iv_dur = iv[1] - iv[0]
            total_masked_sec += iv_dur
            ov_gt = _total_overlap(iv, gt_intervals)
            excess = max(0.0, iv_dur - ov_gt)
            total_over_redacted_sec += excess
            cat_b["over_redacted_ms"] += excess * 1000.0
            spl_b["over_redacted_ms"] += excess * 1000.0
            if ov_gt <= 1e-6:
                fp_masked_intervals += 1
                total_fp_masked_sec += iv_dur
                cat_b["fp_intervals"] += 1
                spl_b["fp_intervals"] += 1
            else:
                total_pad_over_sec += excess

    non_sensitive_sec = max(1e-9, total_audio_sec - total_gt_sec)
    sorted_lat = sorted(latencies_ms)
    p95_lat = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    def _finalize_buckets(buckets: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for k, b in sorted(buckets.items()):
            gt_n = b["gt_spans"]
            res[k] = {
                "cases": b["cases"],
                "gt_spans": gt_n,
                "full_coverage_recall": round(b["fully_covered"] / gt_n, 4) if gt_n else None,
                "uncovered_span_rate": round(b["leaked_spans"] / gt_n, 4) if gt_n else None,
                "fp_intervals": b["fp_intervals"],
                "leaked_ms": round(b["leaked_ms"], 1),
                "over_redacted_ms": round(b["over_redacted_ms"], 1),
            }
        return res

    return {
        "synthetic_only": all(c.synthetic is True for c in corpus),
        "audio_evidence": "synthesized_pcm16" if verify_audio else "none",
        "real_speech_measured": False,
        "case_count": len(corpus),
        "speaker_count": len({c.speaker_id for c in corpus}),
        "gt_sensitive_spans": total_gt_spans,
        "full_coverage_recall": round(fully_covered_spans / total_gt_spans, 4) if total_gt_spans else None,
        "uncovered_span_rate": round(leaked_spans / total_gt_spans, 4) if total_gt_spans else None,
        "acoustic_energy_leaked_spans": acoustic_leaked_spans if verify_audio else None,
        "total_leaked_ms": round(total_leaked_sec * 1000.0, 1),
        "max_single_span_leaked_ms": round(max_leaked_sec * 1000.0, 1),
        "masked_intervals": total_masked_intervals,
        "false_positive_intervals": fp_masked_intervals,
        "false_redaction_rate": (
            round(fp_masked_intervals / total_masked_intervals, 4) if total_masked_intervals else 0.0
        ),
        "negative_cases": negative_cases,
        "negative_cases": negative_cases,
        "negative_cases_with_fp": negative_cases_with_fp,
        "negative_case_fp_rate": (
            round(negative_cases_with_fp / negative_cases, 4) if negative_cases else None
        ),
        "over_redaction_sec": round(total_over_redacted_sec, 3),
        "over_redaction_padding_sec": round(total_pad_over_sec, 3),
        "over_redaction_fp_sec": round(total_fp_masked_sec, 3),
        "non_sensitive_audio_lost_ratio": round(total_over_redacted_sec / non_sensitive_sec, 4),
        "mean_temporal_iou": round(sum(iou_values) / len(iou_values), 4) if iou_values else 1.0,
        "review_flagged_ratio": round(review_flagged_findings / total_findings, 4) if total_findings else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
        "p95_latency_ms": round(p95_lat, 3),
        "by_split": _finalize_buckets(by_split),
        "by_category": _finalize_buckets(by_category),
    }


def _make_words(
    tokens: Sequence[str],
    *,
    start: float = 0.50,
    step: float = 0.22,
    word_dur: float = 0.16,
    conf: float = 0.94,
    gaps: dict[int, float] | None = None,
) -> list[Word]:
    """Build deterministic timestamped word sequences for synthetic QA fixtures."""
    out: list[Word] = []
    t = start
    gap_map = gaps or {}
    for idx, tok in enumerate(tokens):
        if idx in gap_map:
            t += gap_map[idx]
        w_start = round(t, 4)
        w_end = round(t + word_dur, 4)
        out.append(Word(text=tok, start=w_start, end=w_end, confidence=conf))
        t += step
    return out


def build_synthetic_corpus(*, phone_only: bool = False) -> list[EvalCase]:
    """Build a 100% fictitious Vietnamese synthetic Privacy QA evaluation corpus.

    All phone numbers, IDs, emails, and test cards are synthetic placeholders.
    Speakers are explicitly partitioned across `dev` and `test` splits.
    """
    cases: list[EvalCase] = []

    def add_case(
        cid: str,
        category: str,
        speaker: str,
        split: str,
        tokens: Sequence[str],
        gt_ranges: Sequence[tuple[int, int, str]],
        *,
        conf: float = 0.94,
        gaps: dict[int, float] | None = None,
        gt_drift: float = 0.0,
    ) -> None:
        ws = _make_words(tokens, conf=conf, gaps=gaps)
        duration = round(ws[-1].end + 0.80, 3) if ws else 1.0
        gts = tuple(
            GroundTruthSpan(
                start=max(0.0, round(ws[a].start + gt_drift, 4)),
                end=min(duration, round(ws[b].end - gt_drift, 4)),
                kind=k,
            )
            for a, b, k in gt_ranges
        )
        cases.append(
            EvalCase(
                case_id=cid,
                category=category,
                speaker_id=speaker,
                split=split,
                duration=duration,
                words=tuple(ws),
                ground_truth=gts,
                synthetic=True,
            )
        )

    # --- Phone cases (dev & test, speaker-disjoint) ---
    add_case(
        "syn_phone_01", "spoken_digits", "spk_dev_01", "dev",
        "số điện thoại của em là không chín tám bảy sáu năm bốn ba hai một nhé".split(),
        [(6, 15, "phone")],
    )
    add_case(
        "syn_phone_02", "dialect_variants", "spk_test_01", "test",
        "gọi giúp anh không chín linh tám bẩy sáu lăm tư ba mốt nha".split(),
        [(3, 12, "phone")],
    )
    add_case(
        "syn_phone_03", "compound_tens", "spk_test_02", "test",
        "số máy không chín không ba mười lăm hai mươi tư ba mươi sáu ạ".split(),
        [(2, 13, "phone")],
    )
    add_case(
        "syn_phone_04", "compound_hundreds", "spk_test_03", "test",
        "liên hệ không chín tám tám bốn trăm linh năm hai trăm lẻ một".split(),
        [(2, 13, "phone")],
    )
    add_case(
        "syn_phone_05", "compound_colloquial", "spk_dev_02", "dev",
        "không chín một hai ba trăm bốn lăm sáu trăm bảy tám".split(),
        [(0, 11, "phone")],
    )
    add_case(
        "syn_phone_06", "repeat_shorthand", "spk_test_01", "test",
        "zalo em là không chín tám tám đôi không tứ quý chín".split(),
        [(3, 11, "phone")],
    )
    add_case(
        "syn_phone_07", "repeat_shorthand", "spk_dev_03", "dev",
        "không chín một hai tam hoa sáu ba số tám".split(),
        [(0, 9, "phone")],
    )
    add_case(
        "syn_phone_08", "mixed_digits", "spk_test_02", "test",
        "không 987 654321".split(),
        [(0, 2, "phone")],
    )
    add_case(
        "syn_phone_09", "raw_digits", "spk_dev_01", "dev",
        "gọi số 0987.654.321 giúp tôi".split(),
        [(2, 2, "phone")],
    )
    add_case(
        "syn_phone_10", "intl_plus84", "spk_test_03", "test",
        "số quốc tế cộng tám tư chín tám bảy sáu năm bốn ba hai một".split(),
        [(3, 14, "phone")],
    )
    add_case(
        "syn_phone_11", "intl_plus84", "spk_dev_02", "dev",
        "liên hệ +84 912 345 678".split(),
        [(2, 5, "phone")],
    )
    add_case(
        "syn_phone_12", "landline", "spk_test_04", "test",
        "số bàn hà nội không hai tư ba tám hai năm sáu bảy tám chín".split(),
        [(4, 14, "phone_landline")],
    )
    add_case(
        "syn_phone_13", "hesitation_separator", "spk_test_04", "test",
        "không chín tám bảy ờ sáu năm bốn gạch ngang ba hai một".split(),
        [(0, 12, "phone")],
    )
    add_case(
        "syn_phone_14", "homonym_trap", "spk_test_02", "test",
        "gọi cho chị linh 0987 654 321 vào thứ hai 0912 345 678".split(),
        [(4, 6, "phone"), (10, 12, "phone")],
    )
    add_case(
        "syn_phone_15", "low_confidence", "spk_test_01", "test",
        "không chín tám bảy sáu năm bốn ba hai một".split(),
        [(0, 9, "phone")],
        conf=0.45,
    )
    add_case(
        "syn_phone_16", "intl_plus84", "spk_test_03", "test",
        "gọi số +84 (0) 912 345 678 hoặc (098) 765-4321".split(),
        [(2, 6, "phone"), (8, 9, "phone")],
    )
    add_case(
        "syn_phone_17", "compound_boundary", "spk_dev_03", "dev",
        "không chín tám mười hai mươi ba trăm".split(),
        [(0, 7, "phone")],
    )
    add_case(
        "syn_phone_18", "merged_and_bilingual", "spk_test_04", "test",
        "sđt:0987654321 và zero nine one two three four five six seven eight".split(),
        [(0, 0, "phone"), (2, 11, "phone")],
    )
    add_case(
        "syn_phone_19", "asr_corruption", "spk_test_02", "test",
        "không chính tám bảy sáu năm bốn ba hai một".split(),
        [(0, 9, "phone")],
    )
    add_case(
        "syn_phone_20", "asr_corruption", "spk_test_03", "test",
        "không chín tám bảy sáu năm bồn ba hai một".split(),
        [(0, 9, "phone")],
    )

    # --- Negative non-PII traps (always included in both phone-only and full suites) ---
    add_case(
        "syn_neg_01", "negative_non_pii", "spk_dev_01", "dev",
        "hôm nay ngày 15 12 2026 tổng hóa đơn 1250000 đồng".split(),
        [],
    )
    add_case(
        "syn_neg_02", "negative_non_pii", "spk_test_01", "test",
        "mã đơn hàng 098765432123 giao vào thứ tư tuần sau".split(),
        [],
    )
    add_case(
        "syn_neg_03", "negative_non_pii", "spk_test_02", "test",
        "tổng đài miễn phí 1800 1090 hoặc 1900 1234 làm việc giờ hành chính".split(),
        [],
    )
    add_case(
        "syn_neg_04", "negative_non_pii", "spk_test_03", "test",
        "đơn 0987 đã xong còn mã 654321 chờ xác nhận".split(),
        [],
        gaps={5: 2.5},
    )
    add_case(
        "syn_neg_05", "negative_non_pii", "spk_test_04", "test",
        "anh tư và chị linh sinh năm 1995 đặt mã 1234567890".split(),
        [],
    )

    if phone_only:
        return cases

    # --- Multi-entity Vietnamese PII cases ---
    add_case(
        "syn_cccd_01", "cccd", "spk_test_01", "test",
        "số căn cước của em là không không một hai chín tám một hai ba bốn năm sáu".split(),
        [(6, 17, "cccd")],
    )
    add_case(
        "syn_cccd_02", "cccd", "spk_dev_02", "dev",
        "cccd 079095123456 cấp tại thành phố".split(),
        [(1, 1, "cccd")],
    )
    add_case(
        "syn_email_01", "spoken_email", "spk_test_02", "test",
        "email của tôi là minh chấm tran chín tám a còng gmail chấm com nhé".split(),
        [(4, 13, "email")],
    )
    add_case(
        "syn_email_02", "spoken_email", "spk_test_03", "test",
        "gửi hóa đơn về nguyen.van.a@example.org giúp em".split(),
        [(4, 4, "email")],
    )
    add_case(
        "syn_email_03", "spoken_email", "spk_dev_01", "dev",
        "email của em là tên mẫu a còng mail chấm example chấm org".split(),
        [(4, 12, "email")],
    )
    add_case(
        "syn_card_01", "payment_card", "spk_test_04", "test",
        "số thẻ visa là 4242 4242 4242 4242".split(),
        [(4, 7, "payment_card")],
    )
    add_case(
        "syn_card_02", "payment_card", "spk_dev_03", "dev",
        "thẻ napas 9704 1234 5678 9015".split(),
        [(2, 5, "payment_card")],
    )
    add_case(
        "syn_otp_01", "otp_context", "spk_test_01", "test",
        "mã otp của anh là bốn tám hai chín một sáu".split(),
        [(5, 10, "otp")],
    )
    add_case(
        "syn_bank_01", "bank_context", "spk_test_03", "test",
        "chuyển khoản vào số tài khoản 1903 4567 8901".split(),
        [(6, 8, "bank_account")],
    )

    return cases


def eval_cases_from_rows(rows: Sequence[dict[str, Any]], *, versioned: bool) -> list[EvalCase]:
    """Build private replay cases; never promote user-defined labels to output keys."""
    cases: list[EvalCase] = []
    for item in rows:
        words = tuple(
            Word(
                text=str(w["text"]), start=float(w["start"]), end=float(w["end"]),
                confidence=None if w.get("confidence") is None else float(w["confidence"]),
            )
            for w in item["words"]
        )
        gts = tuple(
            GroundTruthSpan(start=float(g["start"]), end=float(g["end"]), kind=str(g["kind"]))
            for g in item.get("ground_truth", [])
        )
        if versioned:
            category, provenance = item["role"], item["role"] == "synthetic"
        else:
            category, provenance = "legacy_external", item.get("synthetic")
        if provenance is not None and type(provenance) is not bool:
            raise CorpusInputError("invalid_legacy_provenance", hint="Use a JSON boolean or omit synthetic.")
        split = str(item.get("split", "test")).strip().lower()
        cases.append(EvalCase(
            case_id=str(item["case_id"]), speaker_id=str(item.get("speaker_id", "unknown")),
            category=category, split=split if split in SPLITS else "unknown",
            duration=float(item["duration"]), words=words, ground_truth=gts, synthetic=provenance,
        ))
    return cases


def load_eval_input(
    path: Path, *, role: str | None = None, split: str | None = None,
) -> tuple[list[EvalCase], dict[str, Any]]:
    data = load_local_json(path)
    if isinstance(data, dict):
        selected, metadata = validate_manifest(data).select(role, split)
        return eval_cases_from_rows(selected, versioned=True), metadata
    if role is not None or split is not None:
        raise CorpusInputError("legacy_has_no_verified_cohorts", hint="Use the versioned manifest for --role or --split.")
    if not isinstance(data, list) or not data:
        raise CorpusInputError("invalid_legacy_manifest")
    try:
        cases = eval_cases_from_rows(data, versioned=False)
    except CorpusInputError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise CorpusInputError("invalid_legacy_case", hint="Use corpus-check with the versioned format to diagnose input.") from exc
    return cases, {"preflight": "legacy_unverified", "audio_read": False, "selected_cases": len(cases)}


def load_eval_corpus(path: Path) -> list[EvalCase]:
    """Load timestamp replay cases through the same policy as the CLI."""
    return load_eval_input(path)[0]


def perturb_asr_timestamps(
    corpus: Sequence[EvalCase],
    *,
    drift_ms: float,
    seed: int = 42,
) -> list[EvalCase]:
    """Simulate forced-alignment timestamp jitter against independent GT spans."""
    if drift_ms <= 0:
        return list(corpus)
    rng = random.Random(seed)
    drift_sec = drift_ms / 1000.0
    perturbed: list[EvalCase] = []
    for case in corpus:
        new_words: list[Word] = []
        prev_start = 0.0
        for w in case.words:
            shift = rng.uniform(-drift_sec, drift_sec)
            ns = max(prev_start, min(case.duration, w.start + shift))
            ne = max(ns + 0.02, min(case.duration, w.end + shift))
            new_words.append(Word(w.text, round(ns, 4), round(ne, 4), w.confidence))
            prev_start = ns
        perturbed.append(
            EvalCase(
                case_id=case.case_id,
                category=case.category,
                speaker_id=case.speaker_id,
                split=case.split,
                duration=case.duration,
                words=tuple(new_words),
                ground_truth=case.ground_truth,
                synthetic=case.synthetic,
            )
        )
    return perturbed


def _phone_only(corpus: Sequence[EvalCase]) -> list[EvalCase]:
    return [replace(c, ground_truth=tuple(
        g for g in c.ground_truth if g.kind in ("phone", "phone_landline")
    )) for c in corpus]


def compare_baseline_vs_vietnamese(
    corpus: Sequence[EvalCase] | None = None,
    *,
    pad: float = 0.18,
    verify_audio: bool = True,
) -> dict[str, Any]:
    """Run head-to-head comparison between raw-digits baseline and Vietnamese detector."""
    phone_corpus = _phone_only(corpus) if corpus is not None else build_synthetic_corpus(phone_only=True)
    full_corpus = list(corpus) if corpus is not None else build_synthetic_corpus(phone_only=False)

    phone_cfg = RedactionConfig(entities=("phone",), pad_before=pad, pad_after=pad)
    full_cfg = RedactionConfig(pad_before=pad, pad_after=pad)

    baseline_phone = evaluate_detector(
        phone_corpus,
        lambda ws: detect_raw_digits_baseline(ws),
        pad_before=pad,
        pad_after=pad,
        verify_audio=verify_audio,
    )
    vi_phone = evaluate_detector(
        phone_corpus,
        lambda ws: detect_findings(ws, config=phone_cfg),
        pad_before=pad,
        pad_after=pad,
        verify_audio=verify_audio,
    )
    vi_full = evaluate_detector(
        full_corpus,
        lambda ws: detect_findings(ws, config=full_cfg),
        pad_before=pad,
        pad_after=pad,
        verify_audio=verify_audio,
    )

    def delta(key: str) -> float | None:
        current, baseline = vi_phone[key], baseline_phone[key]
        if current is None or baseline is None:
            return None
        return round(current - baseline, 4)

    return {
        "benchmark_notice": (
            "Built-in synthetic fixtures. Real speech is not measured."
            if corpus is None
            else "External timestamp replay. No recordings were read; real speech is not measured."
        ),
        "pad_sec": pad,
        "phone_head_to_head": {
            "raw_digits_baseline": baseline_phone,
            "vietnamese_detector": vi_phone,
            "delta_uncovered_span_rate": delta("uncovered_span_rate"),
            "delta_full_coverage_recall": delta("full_coverage_recall"),
        },
        "multi_entity_vietnamese": vi_full,
    }


def run_drift_padding_sweep(
    corpus: Sequence[EvalCase] | None = None,
    *,
    drift_ms_values: Sequence[float] = (0.0, 60.0, 120.0, 180.0),
    pad_values: Sequence[float] = (0.00, 0.08, 0.15, 0.18, 0.25),
) -> list[dict[str, Any]]:
    """Measure uncovered duration vs over-redaction under simulated alignment drift."""
    base_corpus = _phone_only(corpus) if corpus is not None else build_synthetic_corpus(phone_only=True)
    cfg = RedactionConfig(entities=("phone",))
    rows: list[dict[str, Any]] = []
    for drift in drift_ms_values:
        shifted = perturb_asr_timestamps(base_corpus, drift_ms=drift)
        for pad in pad_values:
            metrics = evaluate_detector(
                shifted,
                lambda ws: detect_findings(ws, config=cfg),
                pad_before=pad,
                pad_after=pad,
                verify_audio=False,
            )
            rows.append(
                {
                    "drift_ms": drift,
                    "pad_sec": pad,
                    "full_coverage_recall": metrics["full_coverage_recall"],
                    "uncovered_span_rate": metrics["uncovered_span_rate"],
                    "max_single_span_leaked_ms": metrics["max_single_span_leaked_ms"],
                    "over_redaction_sec": metrics["over_redaction_sec"],
                    "non_sensitive_audio_lost_ratio": metrics["non_sensitive_audio_lost_ratio"],
                }
            )
    return rows


def format_optional_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format a benchmark result dictionary as a clean Markdown summary table."""
    h2h = report["phone_head_to_head"]
    base = h2h["raw_digits_baseline"]
    vi = h2h["vietnamese_detector"]
    full = report["multi_entity_vietnamese"]

    lines = [
        "# Voice Privacy QA — Benchmark Summary",
        "",
        f"> **{report['benchmark_notice']}** (pad = ±{report['pad_sec']:.2f}s)",
        "",
        "## Phone Head-to-Head & Multi-Entity Results",
        "",
        "| Metric | Raw-Digits Baseline (Phone) | Vietnamese Detector (Phone) | Vietnamese Detector (All Entities) |",
        "| --- | ---: | ---: | ---: |",
        f"| Cases / Speakers | {base['case_count']} / {base['speaker_count']} | {vi['case_count']} / {vi['speaker_count']} | {full['case_count']} / {full['speaker_count']} |",
        f"| Sensitive GT Spans | {base['gt_sensitive_spans']} | {vi['gt_sensitive_spans']} | {full['gt_sensitive_spans']} |",
        f"| Full-Coverage Recall | {format_optional_rate(base['full_coverage_recall'])} | {format_optional_rate(vi['full_coverage_recall'])} | {format_optional_rate(full['full_coverage_recall'])} |",
        f"| **Uncovered sensitive spans (time only)** | **{format_optional_rate(base['uncovered_span_rate'])}** | **{format_optional_rate(vi['uncovered_span_rate'])}** | **{format_optional_rate(full['uncovered_span_rate'])}** |",
        f"| Total uncovered sensitive time | {base['total_leaked_ms']:.0f} ms | {vi['total_leaked_ms']:.0f} ms | {full['total_leaked_ms']:.0f} ms |",
        f"| False-Positive Intervals | {base['false_positive_intervals']} | {vi['false_positive_intervals']} | {full['false_positive_intervals']} |",
        f"| Negative-Case FP Rate | {format_optional_rate(base['negative_case_fp_rate'])} | {format_optional_rate(vi['negative_case_fp_rate'])} | {format_optional_rate(full['negative_case_fp_rate'])} |",
        f"| Over-Redaction Duration | {base['over_redaction_sec']:.2f} s | {vi['over_redaction_sec']:.2f} s | {full['over_redaction_sec']:.2f} s |",
        f"| Mean Temporal IoU | {base['mean_temporal_iou']:.3f} | {vi['mean_temporal_iou']:.3f} | {full['mean_temporal_iou']:.3f} |",
        f"| Avg Detector Latency | {base['avg_latency_ms']:.3f} ms | {vi['avg_latency_ms']:.3f} ms | {full['avg_latency_ms']:.3f} ms |",
        "",
    ]
    return "\n".join(lines)


def run_asr_wer_stress_test(pad: float = 0.18) -> list[dict[str, Any]]:
    """Measure auto-masked recall, human-triage capture, and silent leakage under ASR WER.

    Tests realistic Vietnamese spoken-phone ASR failure scenarios:
    - clean spoken digits
    - single phonetic substitution (e.g. 'chín' -> 'chính', 'bốn' -> 'bồn')
    - single unknown interior syllable substitution
    - single dropped digit (9 digits left)
    - low ASR confidence (0.45)
    """
    base_phones = [
        ("p1", "không chín tám bảy sáu năm bốn ba hai một".split()),
        ("p2", "không chín một hai ba bốn năm sáu bảy tám".split()),
        ("p3", "không ba tám năm sáu bảy hai một chín không".split()),
        ("p4", "không bảy chín hai bốn sáu tám một ba năm".split()),
        ("p5", "không tám sáu ba năm bảy chín hai bốn một".split()),
    ]
    phonetic_map = {"chín": "chính", "bốn": "bồn", "tám": "tắm", "bảy": "bãi", "sáu": "xáu"}

    scenarios: list[tuple[str, list[EvalCase]]] = []

    def _build_scenario(name: str, transform: Callable[[list[str]], tuple[list[str], float]]) -> None:
        cases: list[EvalCase] = []
        for pid, orig_toks in base_phones:
            prefix = ["số", "điện", "thoại", "là"]
            gt_ws = _make_words(prefix + orig_toks)
            gt_start, gt_end = gt_ws[len(prefix)].start, gt_ws[-1].end
            mut_toks, conf = transform(list(orig_toks))
            ws = _make_words(prefix + mut_toks, conf=conf)
            dur = round(max(gt_ws[-1].end, ws[-1].end) + 0.8, 3)
            cases.append(
                EvalCase(
                    case_id=f"wer_{name}_{pid}",
                    category=name,
                    speaker_id="spk_stress",
                    split="test",
                    duration=dur,
                    words=tuple(ws),
                    ground_truth=(GroundTruthSpan(start=gt_start, end=gt_end, kind="phone"),),
                    synthetic=True,
                )
            )
        scenarios.append((name, cases))

    _build_scenario("clean", lambda t: (t, 0.95))

    def _phonetic_sub(t: list[str]) -> tuple[list[str], float]:
        for idx in range(1, len(t) - 1):
            if t[idx] in phonetic_map:
                t[idx] = phonetic_map[t[idx]]
                return t, 0.78
        t[4] = "bồn"
        return t, 0.78

    _build_scenario("single_phonetic_sub", _phonetic_sub)

    def _unknown_sub(t: list[str]) -> tuple[list[str], float]:
        t[5] = "phần"
        return t, 0.72

    _build_scenario("single_unknown_sub", _unknown_sub)

    def _digit_drop(t: list[str]) -> tuple[list[str], float]:
        del t[5]
        return t, 0.80

    _build_scenario("single_digit_drop", _digit_drop)
    _build_scenario("low_confidence", lambda t: (t, 0.45))

    cfg = RedactionConfig(entities=("phone",), pad_before=pad, pad_after=pad)
    results: list[dict[str, Any]] = []
    for name, cases in scenarios:
        auto_masked = 0
        triage_captured = 0
        silent_leaks = 0
        for case in cases:
            findings = detect_findings(case.words, config=cfg)
            gt = case.ground_truth[0]
            has_mask = any(
                f.action.startswith("mask") and _overlap_duration((gt.start, gt.end), (f.start - pad, f.end + pad)) > 0
                for f in findings
            )
            has_any = any(
                f.action in ("mask", "mask_and_review", "review")
                and _overlap_duration((gt.start, gt.end), (f.start - pad, f.end + pad)) > 0
                for f in findings
            )
            if has_mask:
                auto_masked += 1
            if has_any:
                triage_captured += 1
            else:
                silent_leaks += 1
        total = len(cases)
        results.append(
            {
                "scenario": name,
                "cases": total,
                "overlapping_mask_rate": round(auto_masked / total, 4),
                "overlapping_flag_rate": round(triage_captured / total, 4),
                "no_overlapping_flag_rate": round(silent_leaks / total, 4),
            }
        )
    return results


def compare_snap_to_silence(
    *,
    drift_ms: float = 100.0,
    compact_pad: float = 0.02,
    max_snap_ms: float = 120.0,
    rate: int = 8000,
) -> dict[str, Any]:
    """Compare peak-window acoustic leakage with vs without snap_to_silence under drift."""
    corpus = [c for c in build_synthetic_corpus(phone_only=True) if c.ground_truth][:10]
    cfg = RedactionConfig(entities=("phone",))
    rng = random.Random(2026)

    def _run(snap: bool) -> dict[str, Any]:
        leaked = 0
        total_spans = 0
        masked_sec_total = 0.0
        win_25ms = max(1, int(rate * 0.025))
        for case in corpus:
            # Synthesize TRUE audio from ground-truth word timings
            true_pcm = synthesize_case_pcm16(case, rate=rate)
            # Simulate inward ASR timestamp drift (clipping onset/offset of spoken digits)
            drift_s = drift_ms / 1000.0
            drifted_words = []
            for w in case.words:
                s = min(w.end - 0.02, w.start + rng.uniform(drift_s * 0.35, drift_s * 0.70))
                e = max(s + 0.02, w.end - rng.uniform(drift_s * 0.35, drift_s * 0.70))
                drifted_words.append(Word(w.text, round(s, 4), round(e, 4), w.confidence))
            findings = detect_findings(drifted_words, config=cfg)
            masked_pcm, ranges = mask_pcm16(
                true_pcm,
                rate,
                1,
                findings,
                pad=compact_pad,
                mode=MaskMode.SILENCE,
                snap_to_silence=snap,
                max_snap_ms=max_snap_ms,
            )
            masked_intervals = [(lo / rate, hi / rate) for lo, hi in ranges]
            masked_sec_total += sum(b - a for a, b in masked_intervals)
            arr = array("h")
            arr.frombytes(masked_pcm)
            for gt in case.ground_truth:
                total_spans += 1
                lo = max(0, int(math.floor(gt.start * rate)))
                hi = min(len(arr), int(math.ceil(gt.end * rate)))
                if _peak_window_rms(arr, lo, hi, win_25ms) > 500.0:
                    leaked += 1
        return {
            "snap_to_silence": snap,
            "gt_spans": total_spans,
            "acoustic_leaked_spans": leaked,
            "acoustic_leakage_rate": round(leaked / max(1, total_spans), 4),
            "total_masked_sec": round(masked_sec_total, 3),
        }

    off_res = _run(False)
    rng = random.Random(2026)  # identical drift sequence for fair A/B
    on_res = _run(True)
    return {
        "drift_ms": drift_ms,
        "compact_pad_sec": compact_pad,
        "max_snap_ms": max_snap_ms,
        "without_snap": off_res,
        "with_snap": on_res,
    }


def compute_blind_audit_metrics(
    listener_a: Sequence[dict[str, Any]],
    listener_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Score a two-listener blind audible-leakage QA audit with Cohen's kappa.

    Each entry must contain `span_id` (str) and `audible_leak` (bool), and may
    optionally include `boundary_warning_present` (bool).
    """
    def read_flags(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, bool], dict[str, bool]]:
        if not isinstance(rows, (list, tuple)):
            raise ValueError("Legacy flags must be a list of span rows.")
        flags: dict[str, bool] = {}
        warnings: dict[str, bool] = {}
        for row in rows:
            if (
                not isinstance(row, dict)
                or not {"span_id", "audible_leak"} <= row.keys()
                or row.keys() - {"span_id", "audible_leak", "boundary_warning_present"}
                or not isinstance(row["span_id"], str)
                or not row["span_id"].strip()
                or type(row["audible_leak"]) is not bool
            ):
                raise ValueError("Legacy flags require a span ID and strict JSON boolean decisions.")
            span_id = row["span_id"]
            if span_id in flags:
                raise ValueError("Legacy flags contain a duplicate span ID.")
            flags[span_id] = row["audible_leak"]
            if "boundary_warning_present" in row:
                if type(row["boundary_warning_present"]) is not bool:
                    raise ValueError("Legacy boundary warning must be a JSON boolean.")
                warnings[span_id] = row["boundary_warning_present"]
        return flags, warnings

    map_a, warn_map = read_flags(listener_a)
    map_b, _ = read_flags(listener_b)
    if set(map_a) != set(map_b):
        raise ValueError("Listener A and Listener B sheets must cover the exact same span IDs.")
    if not map_a:
        raise ValueError("Blind audit sheets must contain at least one span.")

    n = len(map_a)
    both_yes = 0
    both_no = 0
    a_yes_b_no = 0
    a_no_b_yes = 0
    union_leak_ids: list[str] = []

    for sid in sorted(map_a):
        a, b = map_a[sid], map_b[sid]
        if a and b:
            both_yes += 1
            union_leak_ids.append(sid)
        elif (not a) and (not b):
            both_no += 1
        elif a and (not b):
            a_yes_b_no += 1
            union_leak_ids.append(sid)
        else:
            a_no_b_yes += 1
            union_leak_ids.append(sid)

    po = (both_yes + both_no) / n
    p_a_yes = (both_yes + a_yes_b_no) / n
    p_b_yes = (both_yes + a_no_b_yes) / n
    pe = p_a_yes * p_b_yes + (1.0 - p_a_yes) * (1.0 - p_b_yes)
    kappa: float | None = None if (1.0 - pe) <= 1e-12 else (po - pe) / (1.0 - pe)

    bw_recall: float | None = None
    if warn_map and union_leak_ids:
        matched_warns = sum(1 for sid in union_leak_ids if warn_map.get(sid, False))
        bw_recall = round(matched_warns / len(union_leak_ids), 4)

    return {
        "span_count": n,
        "listener_a_leak_rate": round(p_a_yes, 4),
        "listener_b_leak_rate": round(p_b_yes, 4),
        "conservative_union_leak_rate": round(len(union_leak_ids) / n, 4),
        "unanimous_leak_rate": round(both_yes / n, 4),
        "exact_agreement_rate": round(po, 4),
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "confusion": {
            "both_leak": both_yes,
            "a_only_leak": a_yes_b_no,
            "b_only_leak": a_no_b_yes,
            "both_clean": both_no,
        },
        "boundary_warning_recall_on_leaks": bw_recall,
    }
