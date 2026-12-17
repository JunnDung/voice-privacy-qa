"""Command-line interface facade (backwards-compatible public API).

The implementation is split across ``options``, ``stage1``, ``commands``,
``batch`` and ``parser``; this module re-exports every name that existed when
the CLI was a single file so downstream imports keep working.
"""
from voice_privacy_qa.cli.batch import _run_batch as _run_batch, _run_demo as _run_demo
from voice_privacy_qa.cli.commands import (
    _run_audit_form as _run_audit_form, _run_audit_score as _run_audit_score,
    _run_corpus_check as _run_corpus_check, _run_eval as _run_eval,
    _run_finalize as _run_finalize, _run_inspect as _run_inspect,
    _run_review_ui as _run_review_ui, _run_verify_final as _run_verify_final,
)
from voice_privacy_qa.cli.options import (
    _add_redact_args as _add_redact_args,
    _parse_entities as _parse_entities,
    _redact_namespace as _redact_namespace,
    _validate_render_numeric_options as _validate_render_numeric_options,
)
from voice_privacy_qa.cli.parser import (
    SUBCOMMANDS as SUBCOMMANDS, build_parser as build_parser, main as main,
)
from voice_privacy_qa.cli.stage1 import run_redact_stage as run_redact_stage

__all__ = [
    "SUBCOMMANDS", "build_parser", "main", "run_redact_stage",
    "_add_redact_args", "_parse_entities", "_redact_namespace",
    "_validate_render_numeric_options", "_run_audit_form", "_run_audit_score",
    "_run_corpus_check", "_run_eval", "_run_finalize", "_run_inspect",
    "_run_review_ui", "_run_verify_final", "_run_batch", "_run_demo",
]
