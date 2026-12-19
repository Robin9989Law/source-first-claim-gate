"""Executable check for constituency-tree + UD-role r17 source analysis.

TARGET_CLAIM_IDS: C-COMPILER-1, C-ALGORITHM-1
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from implementation.r17_source_analyze_e16 import (
    CAMP_SENTENCE,
    EXAMPLE1_SENTENCE,
    EXAMPLE2_SENTENCE,
    EXAMPLE3_SENTENCE,
    EXAMPLE5_SENTENCE,
    EXAMPLE6_SENTENCE,
    LOSARTAN_SENTENCE,
    NIFEDIPINE_SENTENCE,
    WOMEN_SENTENCE,
    Boundary,
    HornRule,
    Node,
    accept_if_field_present,
    analyze_source,
    parse_source,
    compile_inventory,
    decide_mapping,
    decide_mapping_failures,
    sat_xor,
    tokenize,
)


TARGET_CLAIM_IDS = ("C-COMPILER-1", "C-ALGORITHM-1")
RECORDED_COMMAND = "python3 -m checks.check_r17_source_analyze_e16"
IMPLEMENTATION_PATH = "implementation/r17_source_analyze_e16.py"
IMPLEMENTATION_SYMBOL = "decide_mapping"
TEST_PATH = "checks/check_r17_source_analyze_e16.py"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atoms(inventory: tuple[Boundary, ...]) -> set[str]:
    return {item.atom for item in inventory}


def _spans_recover_source(source: str, inventory: tuple[Boundary, ...]) -> None:
    for item in inventory:
        start, end = item.span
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


def test_parse_source_builds_s_np_vp_trees() -> None:
    trees = parse_source(NIFEDIPINE_SENTENCE)
    assert trees
    assert trees[0].label == "S"
    labels = {node.label for node in trees[0].walk()}
    assert {"S", "NP", "VP", "V"} <= labels
    roles = {node.role for node in trees[0].walk()}
    assert "nsubj" in roles
    assert "root" in roles
    women = parse_source(WOMEN_SENTENCE)
    nsubj = next(node for tree in women for node in tree.walk() if node.role == "nsubj")
    text = WOMEN_SENTENCE[nsubj.span[0] : nsubj.span[1]].lower()
    assert "identified" in text and "hormone levels" in text
    verbs = [node for tree in women for node in tree.walk() if node.label == "V"]
    assert any(node.atom == "TREATS" for node in verbs)


def test_events_are_predicate_heads_not_string_scan() -> None:
    tokens = tokenize(EXAMPLE2_SENTENCE)
    assert any(token.text.lower() == "production" and token.pos == "NOUN" for token in tokens)
    assert all(token.lemma != "produce" for token in tokens)
    clauses = analyze_source(EXAMPLE2_SENTENCE)
    atoms = {pred.atom for clause in clauses for pred in clause.predicates}
    assert atoms == {"INHIBITS"}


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
    assert "FACT" not in atoms
    assert inventory != ()
    _spans_recover_source(EXAMPLE6_SENTENCE, inventory)
    system_p = (
        Node("n_event", frozenset({"CAUSES"}), (), True),
        Node("n_fact", frozenset({"FACT"}), (), True),
    )
    assert decide_mapping(inventory, None, system_p) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, system_p) == "ACCEPT"


def test_example2_inhibit_not_production() -> None:
    inventory = compile_inventory(EXAMPLE2_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "INHIBITS" in atoms
    assert "CAUSES" not in atoms
    _spans_recover_source(EXAMPLE2_SENTENCE, inventory)


def test_example3_fact_no_false_negation() -> None:
    inventory = compile_inventory(EXAMPLE3_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "AFFECTS" in atoms
    assert "FACT" in atoms
    assert "NEG" not in atoms
    agents = {item.text.lower() for item in inventory if item.atom == "HAS_AGENT"}
    assert any("pramipexole" in text for text in agents)
    themes = {item.text.lower() for item in inventory if item.atom == "HAS_THEME"}
    assert any("tremor" in text for text in themes)
    _spans_recover_source(EXAMPLE3_SENTENCE, inventory)


def test_example1_ibuprofen_is_nsubj() -> None:
    clauses = analyze_source(EXAMPLE1_SENTENCE)
    treat_clauses = [clause for clause in clauses if any(p.atom == "TREATS" for p in clause.predicates)]
    assert treat_clauses
    nsubj = treat_clauses[0].nsubj
    assert nsubj is not None
    assert "ibuprofen" in EXAMPLE1_SENTENCE[nsubj[0] : nsubj[1]].lower()
    inventory = compile_inventory(EXAMPLE1_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "TREATS" in atoms
    assert "POSSIBLE" in atoms
    texts = {item.text.lower() for item in inventory if item.atom == "HAS_AGENT"}
    assert any("ibuprofen" in text for text in texts)
    assert not any("chemoprevention" in text for text in texts)
    theme_texts = {item.text.lower() for item in inventory if item.atom == "HAS_THEME"}
    assert any("breast cancer" in text for text in theme_texts)
    _spans_recover_source(EXAMPLE1_SENTENCE, inventory)


def test_camp_stimulates_and_conditional() -> None:
    inventory = compile_inventory(CAMP_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "INHIBITS" in atoms
    assert "STIMULATES" in atoms
    assert "CONDITIONAL" in atoms
    _spans_recover_source(CAMP_SENTENCE, inventory)


def test_losartan_nsubj() -> None:
    clauses = analyze_source(LOSARTAN_SENTENCE)
    cause_clauses = [clause for clause in clauses if any(p.atom == "CAUSES" for p in clause.predicates)]
    assert cause_clauses
    nsubj = cause_clauses[0].nsubj
    assert nsubj is not None
    assert "losartan" in LOSARTAN_SENTENCE[nsubj[0] : nsubj[1]].lower()
    inventory = compile_inventory(LOSARTAN_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "CAUSES" in atoms
    assert "COUNTERFACT" in atoms
    assert "HAS_THEME" in atoms
    assert "HAS_AGENT" in atoms
    agents = {item.text.lower() for item in inventory if item.atom == "HAS_AGENT"}
    assert any("losartan" in text for text in agents)
    _spans_recover_source(LOSARTAN_SENTENCE, inventory)


def test_women_nsubj_projects_postmodifiers() -> None:
    clauses = analyze_source(WOMEN_SENTENCE)
    treat_clauses = [
        clause for clause in clauses if any(p.atom == "TREATS" for p in clause.predicates)
    ]
    assert treat_clauses
    nsubj = treat_clauses[0].nsubj
    assert nsubj is not None
    text = WOMEN_SENTENCE[nsubj[0] : nsubj[1]].lower()
    assert "women" in text
    assert "identified" in text
    assert "high risk" in text
    assert "breast cancer" in text
    assert "hormone levels" in text
    inventory = compile_inventory(WOMEN_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "TREATS" in atoms
    assert "POSSIBLE" in atoms
    agents = {item.text.lower() for item in inventory if item.atom == "HAS_AGENT"}
    assert any("identified" in text and "breast cancer" in text for text in agents)
    _spans_recover_source(WOMEN_SENTENCE, inventory)


def test_nifedipine_stimulates() -> None:
    inventory = compile_inventory(NIFEDIPINE_SENTENCE, None)
    atoms = _atoms(inventory)
    assert "STIMULATES" in atoms
    agents = {item.text.lower() for item in inventory if item.atom == "HAS_AGENT"}
    assert any("nifedipine" in text for text in agents)
    _spans_recover_source(NIFEDIPINE_SENTENCE, inventory)


def test_omit_theme_separates_from_comparator() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    keep = tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
        if item.atom != "HAS_THEME"
    )
    assert decide_mapping(inventory, None, keep) == "FAIL-OMISSION"
    assert accept_if_field_present(inventory, keep) == "ACCEPT"


def test_identity_span_is_recoverable() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, "SemRep-TREATS")
    identity = [item for item in inventory if item.cls == "identity"]
    assert identity
    start, end = identity[0].span
    assert end > start
    _spans_recover_source(EXAMPLE5_SENTENCE, inventory)
    nodes = _faithful(inventory)
    assert decide_mapping(inventory, None, nodes) == "FAIL-OMISSION"
    assert decide_mapping(inventory, "SemRep-TREATS", nodes) == "ACCEPT"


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


def test_sat_xor_complete_on_positive_conjunctions() -> None:
    assert sat_xor(frozenset({"A"}), frozenset({"B"})) is True
    assert sat_xor(frozenset({"A"}), frozenset({"A"})) is False
    assert sat_xor(frozenset({"A"}), frozenset({"A", "B"})) is True
    assert sat_xor(frozenset(), frozenset({"A"})) is True
    assert sat_xor(frozenset(), frozenset()) is False


def test_shared_support_collapses() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, None)
    nodes = (Node("n_both", frozenset(_atoms(inventory)), (), True),)
    assert decide_mapping(inventory, None, nodes) == "FAIL-COLLAPSE"


def test_collapse_uses_every_boundary_of_a_class() -> None:
    inventory = (
        Boundary("b_agent", "HAS_AGENT", "argument", (0, 1), "x"),
        Boundary("b_theme", "HAS_THEME", "argument", (1, 2), "y"),
        Boundary("b_event", "TREATS", "event", (2, 3), "z"),
    )
    nodes = (
        Node("n_agent", frozenset({"HAS_AGENT"}), (), True),
        Node("n_shared", frozenset({"HAS_THEME", "TREATS"}), (), True),
    )
    assert decide_mapping(inventory, None, nodes) == "FAIL-COLLAPSE"


def test_extra_atom_from_whole_theory() -> None:
    inventory = (Boundary("b_e", "TREATS", "event", (0, 1), "x"),)
    nodes = (
        Node("n_e", frozenset({"TREATS"}), (), True),
        Node(
            "n_r",
            frozenset(),
            (HornRule(frozenset({"TREATS"}), "FACT"),),
            True,
        ),
    )
    assert decide_mapping(inventory, None, nodes) == "FAIL-SPURIOUS-ATOM"


def test_failures_collect_more_than_first_token() -> None:
    inventory = (
        Boundary("b_e", "TREATS", "event", (0, 1), "x"),
        Boundary("b_f", "PROBABLE", "factuality", (1, 2), "y"),
    )
    nodes = (Node("n_shared", frozenset({"TREATS", "PROBABLE", "FACT"}), (), True),)
    failures = decide_mapping_failures(inventory, None, nodes)
    assert "FAIL-COLLAPSE" in failures
    assert "FAIL-SPURIOUS-ATOM" in failures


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
    test_parse_source_builds_s_np_vp_trees()
    test_events_are_predicate_heads_not_string_scan()
    test_example5()
    test_example6()
    test_example2_inhibit_not_production()
    test_example3_fact_no_false_negation()
    test_example1_ibuprofen_is_nsubj()
    test_camp_stimulates_and_conditional()
    test_losartan_nsubj()
    test_women_nsubj_projects_postmodifiers()
    test_nifedipine_stimulates()
    test_omit_theme_separates_from_comparator()
    test_identity_span_is_recoverable()
    test_horn_rule_makes_two_node_support()
    test_sat_xor_complete_on_positive_conjunctions()
    test_shared_support_collapses()
    test_collapse_uses_every_boundary_of_a_class()
    test_extra_atom_from_whole_theory()
    test_failures_collect_more_than_first_token()
    test_empty_identity_context_rejects_identity_boundary()
    print(json.dumps(build_pass_manifest(), ensure_ascii=False, indent=2))
