"""Executable check for C-ALGORITHM-1.

TARGET_CLAIM_IDS: C-ALGORITHM-1
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from implementation.r17_mapping_stop import Boundary, Node, decide_mapping


TARGET_CLAIM_IDS = ("C-ALGORITHM-1",)
RECORDED_COMMAND = "python3 -m checks.check_r17_mapping_stop"
IMPLEMENTATION_PATH = "implementation/r17_mapping_stop.py"
IMPLEMENTATION_SYMBOL = "decide_mapping"
TEST_PATH = "checks/check_r17_mapping_stop.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def example5_inventory() -> tuple[Boundary, ...]:
    return (
        Boundary("b_event", "TREATS", "event"),
        Boundary("b_fact", "PROBABLE", "factuality"),
    )


def test_example5_fact_overwrite_fails() -> None:
    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_fact", frozenset({"FACT"}), True),
    )
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "FAIL-OMISSION"


def test_faithful_unique_supports_accept() -> None:
    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_prob", frozenset({"PROBABLE"}), True),
    )
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "ACCEPT"


def test_ambiguous_supports_fail() -> None:
    nodes = (
        Node("n_a", frozenset({"TREATS"}), True),
        Node("n_b", frozenset({"TREATS"}), True),
        Node("n_prob", frozenset({"PROBABLE"}), True),
    )
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "FAIL-AMBIGUOUS"


def test_shared_support_collapses() -> None:
    nodes = (Node("n_both", frozenset({"TREATS", "PROBABLE"}), True),)
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "FAIL-COLLAPSE"


def test_extra_scientific_atom_fails() -> None:
    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_prob", frozenset({"PROBABLE"}), True),
        Node("n_extra", frozenset({"CONDITIONAL"}), True),
    )
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "FAIL-SPURIOUS-ATOM"


def test_non_scientific_extra_structure_ok() -> None:
    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_prob", frozenset({"PROBABLE"}), True),
        Node("n_align", frozenset({"TOKEN_SPAN"}), False),
    )
    token = decide_mapping(example5_inventory(), None, nodes)
    assert token == "ACCEPT"


def test_empty_identity_context_rejects_identity_boundary() -> None:
    inventory = (
        Boundary("b_event", "TREATS", "event"),
        Boundary("b_id", "SAME_PRED", "identity"),
    )
    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_id", frozenset({"SAME_PRED"}), True),
    )
    token = decide_mapping(inventory, None, nodes)
    assert token == "FAIL-OMISSION"


def test_field_present_wiring_is_not_this_stop() -> None:
    """Accept-if-field-present would ACCEPT Example (5); Algorithm 1 does not."""

    nodes = (
        Node("n_event", frozenset({"TREATS"}), True),
        Node("n_fact", frozenset({"FACT"}), True),
    )
    assert decide_mapping(example5_inventory(), None, nodes) != "ACCEPT"


def build_pass_manifest() -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    return {
        "schema_version": "2.0",
        "status": "PASS",
        "exit_code": 0,
        "command": RECORDED_COMMAND,
        "target_claim_ids": list(TARGET_CLAIM_IDS),
        "implementation_relative_path": IMPLEMENTATION_PATH,
        "implementation_symbol": IMPLEMENTATION_SYMBOL,
        "implementation_sha256": file_sha256(root / IMPLEMENTATION_PATH),
        "executable_test_relative_path": TEST_PATH,
        "executable_test_sha256": file_sha256(root / TEST_PATH),
    }


if __name__ == "__main__":
    test_example5_fact_overwrite_fails()
    test_faithful_unique_supports_accept()
    test_ambiguous_supports_fail()
    test_shared_support_collapses()
    test_extra_scientific_atom_fails()
    test_non_scientific_extra_structure_ok()
    test_empty_identity_context_rejects_identity_boundary()
    test_field_present_wiring_is_not_this_stop()
    print(json.dumps(build_pass_manifest(), ensure_ascii=False, indent=2))
