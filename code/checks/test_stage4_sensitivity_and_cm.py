"""Deterministic 0-compute unit tests for stage4_sensitivity_and_cm.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "code" / "reproduction" / "stage4_sensitivity_and_cm.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cm_mod = _load_module("stage4_sensitivity_and_cm_for_test", SCRIPT_PATH)


def test_valid_ast_vs_parsed_only_boundary() -> None:
    """valid_ast keeps non-empty nodes with FAIL-SCHEMA-AST (H136); parsed_only drops it."""
    rec_json_fail = {"parsed_answer": None, "verifier_v2": "FAIL-JSON-PARSE"}
    rec_empty_ast = {"parsed_answer": {"nodes": []}, "verifier_v2": "FAIL-SCHEMA-AST"}
    rec_h136_like = {"parsed_answer": {"nodes": [{"id": "n1"}] * 16}, "verifier_v2": "FAIL-SCHEMA-AST"}
    rec_ok = {"parsed_answer": {"nodes": [{"id": "n1"}]}, "verifier_v2": "ACCEPT"}

    assert not cm_mod.is_valid_ast_record(rec_json_fail)
    assert not cm_mod.is_parsed_only_record(rec_json_fail)

    assert not cm_mod.is_valid_ast_record(rec_empty_ast)
    assert not cm_mod.is_parsed_only_record(rec_empty_ast)

    assert cm_mod.is_valid_ast_record(rec_h136_like)
    assert not cm_mod.is_parsed_only_record(rec_h136_like)

    assert cm_mod.is_valid_ast_record(rec_ok)
    assert cm_mod.is_parsed_only_record(rec_ok)


def test_compute_confusion_metrics_and_always_reject() -> None:
    """Verify exact TP/FP/TN/FN, FPR, FNR, MCC, and always_reject behavior."""
    preds = [True, True, False, False, False]
    golds = [True, False, True, False, False]
    m = cm_mod.compute_confusion_metrics(preds, golds)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert m["fnr"] == pytest.approx(0.5)
    assert m["mcc"] == pytest.approx(1.0 / 6.0, abs=1e-6)

    assert cm_mod.arm_decision_binary_extended({"verifier_v2": "ACCEPT"}, "always_reject") == "REJECT"
    assert cm_mod.arm_decision_binary_extended({"verifier_v2_r17_legacy": "ACCEPT"}, "v2_r17_legacy") == "ACCEPT"


def test_is_frozen_path_protection(tmp_path: Path) -> None:
    """Ensure frozen output paths are blocked from overwriting."""
    frozen1 = REPO_ROOT / "outputs" / "stage4_human_100" / "eval_stats_results" / "metrics_locked.json"
    frozen2 = REPO_ROOT / "outputs" / "eval_250" / "custom.json"
    safe = tmp_path / "verify_out.json"
    assert cm_mod._is_frozen_path(frozen1, REPO_ROOT)
    assert cm_mod._is_frozen_path(frozen2, REPO_ROOT)
    assert not cm_mod._is_frozen_path(safe, REPO_ROOT)
