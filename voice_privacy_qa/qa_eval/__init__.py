"""QA evaluation package facade (re-exports the original ``qa_eval`` API)."""

from __future__ import annotations

from voice_privacy_qa.qa_eval.benchmarks import (
    _phone_only as _phone_only,
    compare_baseline_vs_vietnamese,
    compare_snap_to_silence,
    perturb_asr_timestamps,
    run_asr_wer_stress_test,
    run_drift_padding_sweep,
)
from voice_privacy_qa.qa_eval.blind_audit_metrics import compute_blind_audit_metrics
from voice_privacy_qa.qa_eval.corpus import (
    build_synthetic_corpus,
    eval_cases_from_rows,
    load_eval_corpus,
    load_eval_input,
)
from voice_privacy_qa.qa_eval.evaluator import evaluate_detector
from voice_privacy_qa.qa_eval.metrics import (
    _merge_intervals as _merge_intervals,
    _overlap_duration as _overlap_duration,
    _peak_window_rms as _peak_window_rms,
    _total_overlap as _total_overlap,
    synthesize_case_pcm16,
)
from voice_privacy_qa.qa_eval.models import EvalCase, GroundTruthSpan
from voice_privacy_qa.qa_eval.reporting import (
    evaluate_regression_gate,
    format_benchmark_markdown,
    format_optional_rate,
)

__all__ = [
    "EvalCase",
    "GroundTruthSpan",
    "build_synthetic_corpus",
    "compare_baseline_vs_vietnamese",
    "compare_snap_to_silence",
    "compute_blind_audit_metrics",
    "eval_cases_from_rows",
    "evaluate_detector",
    "evaluate_regression_gate",
    "format_benchmark_markdown",
    "format_optional_rate",
    "load_eval_corpus",
    "load_eval_input",
    "perturb_asr_timestamps",
    "run_asr_wer_stress_test",
    "run_drift_padding_sweep",
    "synthesize_case_pcm16",
]
