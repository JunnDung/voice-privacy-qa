"""Head-to-head comparisons, drift sweeps, WER stress and snap-to-silence A/B."""

from __future__ import annotations

from array import array
from dataclasses import replace
import math
import random
from typing import Any, Callable, Sequence

from voice_privacy_qa.audio import mask_pcm16
from voice_privacy_qa.detectors import detect_findings, detect_raw_digits_baseline
from voice_privacy_qa.models import MaskMode, RedactionConfig, Word
from voice_privacy_qa.qa_eval.corpus import _make_words, build_synthetic_corpus
from voice_privacy_qa.qa_eval.evaluator import evaluate_detector
from voice_privacy_qa.qa_eval.metrics import (
    _overlap_duration,
    _peak_window_rms,
    synthesize_case_pcm16,
)
from voice_privacy_qa.qa_eval.models import EvalCase, GroundTruthSpan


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
