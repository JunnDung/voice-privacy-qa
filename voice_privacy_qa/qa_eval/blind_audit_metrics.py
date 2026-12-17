"""Two-listener blind audible-leakage audit scoring (Cohen's kappa)."""

from __future__ import annotations

from typing import Any, Sequence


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
