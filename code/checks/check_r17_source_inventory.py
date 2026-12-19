"""Executable check for the r17 wide source-first inventory.

TARGET_CLAIM_IDS: C-COMPILER-1, C-ALGORITHM-1
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from implementation.r17_source_inventory import (
    EXAMPLE2_SENTENCE,
    EXAMPLE5_SENTENCE,
    EXAMPLE6_SENTENCE,
    Boundary,
    HornRule,
    Node,
    accept_if_field_present,
    compile_inventory,
    decide_mapping,
    sat_xor,
)


TARGET_CLAIM_IDS = ("C-COMPILER-1", "C-ALGORITHM-1")
RECORDED_COMMAND = "python3 -m checks.check_r17_source_inventory"
IMPLEMENTATION_PATH = "implementation/r17_source_inventory.py"
IMPLEMENTATION_SYMBOL = "decide_mapping"
TEST_PATH = "checks/check_r17_source_inventory.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atoms(inventory: tuple[Boundary, ...]) -> set[str]:
    return {item.atom for item in inventory}


def _spans_recover_source(source: str, inventory: tuple[Boundary, ...]) -> None:
    for item in inventory:
        start, end = item.span
        if item.cls == "identity":
            assert item.span == (0, 0)
            continue
        assert 0 <= start < end <= len(source)
        assert source[start:end] == item.text
        assert item.text.strip()


def test_compiler_does_not_read_p() -> None:
    signature = inspect.signature(compile_inventory)
    assert list(signature.parameters) == ["source", "identity_context"]


def test_example5_source_inventory() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "TREATS" in atoms
    assert "PROBABLE" in atoms
    assert "FACT" not in atoms
    assert "CAUSES" not in atoms
    assert "SAME_PRED" not in atoms
    _spans_recover_source(EXAMPLE5_SENTENCE, inventory)
    classes = {item.cls for item in inventory}
    assert "event" in classes
    assert "factuality" in classes


def test_example5_system_output_separates() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    system_p = (
        Node("n_event", frozenset({"TREATS"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"


def test_example5_faithful_accept() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    nodes = tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
    )
    assert decide_mapping(inventory, None, nodes) == "ACCEPT"


def test_example6_source_inventory() -> None:
    inventory = compile_inventory(EXAMPLE6_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "CAUSES" in atoms
    assert "COUNTERFACT" in atoms
    assert inventory != ()
    assert "TREATS" not in atoms
    _spans_recover_source(EXAMPLE6_SENTENCE, inventory)


def test_example6_system_fact_separates() -> None:
    inventory = compile_inventory(EXAMPLE6_SENTENCE, None)
    system_p = (
        Node("n_event", frozenset({"CAUSES"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"


def test_example2_inhibits() -> None:
    inventory = compile_inventory(EXAMPLE2_SENTENCE, None)
    assert "INHIBITS" in _atoms(inventory)
    _spans_recover_source(EXAMPLE2_SENTENCE, inventory)


def test_horn_rule_makes_two_node_support() -> None:
    inventory = (Boundary("b_fact", "PROBABLE", "factuality", (0, 1), "x"),)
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
    atoms = frozenset(_atoms(inventory))
    nodes = (Node("n_both", atoms, (), True),)
    assert decide_mapping(inventory, None, nodes) == "FAIL-COLLAPSE"


def test_empty_identity_context_rejects_identity_boundary() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, "SemRep-TREATS")
    assert "SAME_PRED" in _atoms(inventory)
    nodes = tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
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
    test_compiler_does_not_read_p()
    test_example5_source_inventory()
    test_example5_system_output_separates()
    test_example5_faithful_accept()
    test_example6_source_inventory()
    test_example6_system_fact_separates()
    test_example2_inhibits()
    test_horn_rule_makes_two_node_support()
    test_sat_xor_is_a_sat_query()
    test_shared_support_collapses()
    test_empty_identity_context_rejects_identity_boundary()
    print(json.dumps(build_pass_manifest(), ensure_ascii=False, indent=2))
