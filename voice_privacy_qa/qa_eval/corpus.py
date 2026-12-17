"""Built-in synthetic Vietnamese corpus and private replay-corpus loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from voice_privacy_qa.corpus_preflight import (
    CorpusInputError,
    SPLITS,
    load_local_json,
    validate_manifest,
)
from voice_privacy_qa.models import Word
from voice_privacy_qa.qa_eval.models import EvalCase, GroundTruthSpan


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
    add_case(
        "syn_bank_02", "bank_name_cue", "spk_test_01", "test",
        "chuyển tiền vào vietcombank số 0011001234567".split(),
        [(5, 5, "bank_account")],
    )
    add_case(
        "syn_otp_02", "otp_verify_cue", "spk_dev_02", "dev",
        "mã xác minh của anh là bốn tám hai chín một sáu".split(),
        [(6, 11, "otp")],
    )
    add_case(
        "syn_email_04", "spoken_email_new_tld", "spk_dev_03", "dev",
        "email của em là minh chấm tran a còng abc chấm online".split(),
        [(4, 11, "email")],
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
