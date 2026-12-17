"""Per-detector audio-level evaluation (coverage, leakage, FP, over-redaction)."""

from __future__ import annotations

from array import array
import math
import time
from typing import Any, Callable, Sequence

from voice_privacy_qa.audio import mask_pcm16
from voice_privacy_qa.models import Finding, MaskMode, Word
from voice_privacy_qa.qa_eval.metrics import (
    _merge_intervals,
    _overlap_duration,
    _peak_window_rms,
    _total_overlap,
    synthesize_case_pcm16,
)
from voice_privacy_qa.qa_eval.models import EvalCase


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
