"""Executable check for clause-scoped r17 source analysis.

TARGET_CLAIM_IDS: C-COMPILER-1, C-ALGORITHM-1
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from implementation.r17_source_analyze import (
    CAMP_SENTENCE,
    EXAMPLE1_SENTENCE,
    EXAMPLE2_SENTENCE,
    EXAMPLE3_SENTENCE,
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
RECORDED_COMMAND = "python3 -m checks.check_r17_source_analyze"
IMPLEMENTATION_PATH = "implementation/r17_source_analyze.py"
IMPLEMENTATION_SYMBOL = "decide_mapping"
TEST_PATH = "checks/check_r17_source_analyze.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atoms(inventory: tuple[Boundary, ...]) -> set[str]:
    return {item.atom for item in inventory}


def _spans_recover_source(source: str, inventory: tuple[Boundary, ...]) -> None:
    for item in inventory:
        start, end = item.span
        if item.cls == "identity" and item.span == (0, 0):
            continue
        assert 0 <= start < end <= len(source)
        assert source[start:end] == item.text
        assert item.text.strip()


def _faithful(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    return tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
    )


def test_compiler_does_not_read_p() -> None:
    assert list(inspect.signature(compile_inventory).parameters) == [
        "source",
        "identity_context",
    ]


def test_example5() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "TREATS" in atoms
    assert "PROBABLE" in atoms
    assert "FACT" not in atoms
    _spans_recover_source(EXAMPLE5_SENTENCE, inventory)
    system_p = (
        Node("n_event", frozenset({"TREATS"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"
    assert decide_mapping(inventory, None, _faithful(inventory)) == "ACCEPT"


def test_example6() -> None:
    inventory = compile_inventory(EXAMPLE6_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "CAUSES" in atoms
    assert "COUNTERFACT" in atoms
    assert inventory != ()
    _spans_recover_source(EXAMPLE6_SENTENCE, inventory)
    system_p = (
        Node("n_event", frozenset({"CAUSES"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"


def test_example2_polarity() -> None:
    inventory = compile_inventory(EXAMPLE2_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "INHIBITS" in atoms
    assert "NEG" in atoms
    _spans_recover_source(EXAMPLE2_SENTENCE, inventory)


def test_example3_no_false_negation() -> None:
    inventory = compile_inventory(EXAMPLE3_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "AFFECTS" in atoms
    assert "NEG" not in atoms
    _spans_recover_source(EXAMPLE3_SENTENCE, inventory)


def test_example1_treatment_without_stroke() -> None:
    inventory = compile_inventory(EXAMPLE1_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "TREATS" in atoms
    assert "POSSIBLE" in atoms
    texts = {item.text.lower() for item in inventory}
    assert any("breast cancer" in text for text in texts)
    _spans_recover_source(EXAMPLE1_SENTENCE, inventory)


def test_camp_conditional() -> None:
    inventory = compile_inventory(CAMP_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "INHIBITS" in atoms
    assert "CONDITIONAL" in atoms
    _spans_recover_source(CAMP_SENTENCE, inventory)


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
    nodes = (Node("n_both", frozenset(_atoms(inventory)), (), True),)
    assert decide_mapping(inventory, None, nodes) == "FAIL-COLLAPSE"


def test_empty_identity_context_rejects_identity_boundary() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, "SemRep-TREATS")
    assert "SAME_PRED" in _atoms(inventory)
    nodes = _faithful(inventory)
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
    test_example5()
    test_example6()
    test_example2_polarity()
    test_example3_no_false_negation()
    test_example1_treatment_without_stroke()
    test_camp_conditional()
    test_horn_rule_makes_two_node_support()
    test_sat_xor_is_a_sat_query()
    test_shared_support_collapses()
    test_empty_identity_context_rejects_identity_boundary()
    print(json.dumps(build_pass_manifest(), ensure_ascii=False, indent=2))
