"""Executable check for C-ALGORITHM-1 epoch 2.

TARGET_CLAIM_IDS: C-ALGORITHM-1
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from implementation.r17_mapping_stop_e2 import (
    EXAMPLE5_SENTENCE,
    Boundary,
    HornRule,
    Node,
    accept_if_field_present,
    compile_inventory,
    decide_mapping,
    sat_xor,
)


TARGET_CLAIM_IDS = ("C-ALGORITHM-1",)
RECORDED_COMMAND = "python3 -m checks.check_r17_mapping_stop_e2"
IMPLEMENTATION_PATH = "implementation/r17_mapping_stop_e2.py"
IMPLEMENTATION_SYMBOL = "decide_mapping"
TEST_PATH = "checks/check_r17_mapping_stop_e2.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inventory_compiled_from_published_sentence() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    assert {item.atom for item in inventory} == {"TREATS", "PROBABLE"}


def test_example5_system_output_separates() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    system_p = (
        Node("n_event", frozenset({"TREATS"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"


def test_faithful_unique_supports_accept() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    nodes = (
        Node("n_event", frozenset({"TREATS"}), (), True),
        Node("n_prob", frozenset({"PROBABLE"}), (), True),
    )
    assert decide_mapping(inventory, None, nodes) == "ACCEPT"


def test_horn_rule_makes_two_node_support() -> None:
    inventory = (Boundary("b_fact", "PROBABLE", "factuality"),)
    nodes = (
        Node("n_cue", frozenset({"NEED_TO_CONSIDER"}), (), True),
        Node(
            "n_rule",
            frozenset(),
            (HornRule(frozenset({"NEED_TO_CONSIDER"}), "PROBABLE"),),
            True,
        ),
    )
    assert decide_mapping(inventory, None, nodes) == "ACCEPT"


def test_sat_xor_is_a_sat_query() -> None:
    assert sat_xor(frozenset({"A"}), frozenset({"B"})) is True
    assert sat_xor(frozenset({"A"}), frozenset({"A"})) is False


def test_shared_support_collapses() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    nodes = (Node("n_both", frozenset({"TREATS", "PROBABLE"}), (), True),)
    assert decide_mapping(inventory, None, nodes) == "FAIL-COLLAPSE"


def test_empty_identity_context_rejects_identity_boundary() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, "SemRep-TREATS")
    nodes = (
        Node("n_event", frozenset({"TREATS"}), (), True),
        Node("n_prob", frozenset({"PROBABLE"}), (), True),
        Node("n_id", frozenset({"SAME_PRED"}), (), True),
    )
    assert decide_mapping(inventory, None, nodes) == "FAIL-OMISSION"
    assert decide_mapping(inventory, "SemRep-TREATS", nodes) == "ACCEPT"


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
    test_inventory_compiled_from_published_sentence()
    test_example5_system_output_separates()
    test_faithful_unique_supports_accept()
    test_horn_rule_makes_two_node_support()
    test_sat_xor_is_a_sat_query()
    test_shared_support_collapses()
    test_empty_identity_context_rejects_identity_boundary()
    print(json.dumps(build_pass_manifest(), ensure_ascii=False, indent=2))
