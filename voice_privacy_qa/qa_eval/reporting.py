"""Regression gate rules and Markdown benchmark report formatting."""

from __future__ import annotations

from typing import Any, Mapping


def evaluate_regression_gate(report: Mapping[str, Any]) -> list[str]:
    """Return violated synthetic-benchmark gate rules (empty list means PASS).

    The gate protects the built-in synthetic fixtures only. It must never be
    read as a claim about real-speech performance, which this project does not
    measure (``real_speech_measured`` must stay ``False``).
    """
    violations: list[str] = []
    head_to_head = report.get("phone_head_to_head") or {}
    targets = (
        ("phone_head_to_head.vietnamese_detector", head_to_head.get("vietnamese_detector") or {}),
        ("multi_entity_vietnamese", report.get("multi_entity_vietnamese") or {}),
    )
    for label, metrics in targets:
        if not metrics:
            violations.append(f"{label}: missing metrics")
            continue
        recall = metrics.get("full_coverage_recall")
        if recall is None or recall < 1.0:
            violations.append(f"{label}: full_coverage_recall {recall!r} < 1.0")
        leaked_ms = metrics.get("total_leaked_ms")
        if leaked_ms is None or leaked_ms > 0:
            violations.append(f"{label}: total_leaked_ms {leaked_ms!r} > 0")
        fp_rate = metrics.get("negative_case_fp_rate")
        if fp_rate is None or fp_rate != 0.0:
            violations.append(f"{label}: negative_case_fp_rate {fp_rate!r} > 0")
        if metrics.get("real_speech_measured") is not False:
            violations.append(f"{label}: real_speech_measured must stay False for synthetic fixtures")

    baseline_recall = (head_to_head.get("raw_digits_baseline") or {}).get("full_coverage_recall")
    vi_recall = (head_to_head.get("vietnamese_detector") or {}).get("full_coverage_recall")
    if baseline_recall is not None and vi_recall is not None and vi_recall <= baseline_recall:
        violations.append("phone_head_to_head: vietnamese detector must beat the raw-digits baseline")
    return violations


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
