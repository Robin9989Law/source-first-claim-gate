"""Deterministic RED->GREEN tests for Stage 1 Unit 2:
- PLOS ONE Route A v2 verifier (13 active atoms, N_sci filtering, pruning,
  unordered k_a-packing, early-stop ambiguity, complexity caps, all failure codes).
- Rewritten omission() and 3 mixed-fault constructors (omit_plus_extra,
  collapse_plus_extra, omit_plus_collapse) with strict invariants.
- v1 vs v2 side-by-side ablation contrasts.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time

import pytest

from implementation.plos_one_v2 import (
    ACCEPT,
    ACTIVE_EVENT_ATOMS,
    ACTIVE_SINGLE_SENTENCE_ATOMS,
    FAIL_AMBIGUOUS,
    FAIL_COLLAPSE,
    FAIL_COMPLEXITY_CAP,
    FAIL_EXTRA,
    FAIL_INACTIVE_ATOM,
    FAIL_INSUFFICIENT_MULTIPLICITY,
    FAIL_NO_SUPPORT,
    FAIL_OMISSION,
    FAIL_OVERLAP,
    FAIL_UNKNOWN_OOV,
    INACTIVE_SINGLE_SENTENCE_ATOMS,
    Boundary,
    HornRule,
    Node,
    compile_inventory,
    decide_mapping_v1,
    decide_mapping_v2,
    decide_mapping_v2_failures,
    inclusion_minimal_supports_v2,
    verify_mapping_v2,
)
from implementation.r17_source_analyze_e16 import (
    CAMP_SENTENCE,
    EXAMPLE1_SENTENCE,
    EXAMPLE5_SENTENCE,
    EXAMPLE6_SENTENCE,
)

# Load fault_constructors_v2 from code/reproduction/
_REPO_CALC_ROOT = Path(__file__).resolve().parents[1]
_FC_V2_PATH = _REPO_CALC_ROOT / "reproduction" / "fault_constructors_v2.py"
_fc_spec = importlib.util.spec_from_file_location("fault_constructors_v2", _FC_V2_PATH)
assert _fc_spec is not None and _fc_spec.loader is not None
fc_v2 = importlib.util.module_from_spec(_fc_spec)
sys.modules["fault_constructors_v2"] = fc_v2
_fc_spec.loader.exec_module(fc_v2)

# Load legacy run_cross_dataset only for RED-baseline regression comparison (read-only).
_LEGACY_RCD_PATH = _REPO_CALC_ROOT / "reproduction" / "run_cross_dataset.py"
_rcd_spec = importlib.util.spec_from_file_location("legacy_run_cross_dataset", _LEGACY_RCD_PATH)
assert _rcd_spec is not None and _rcd_spec.loader is not None
legacy_rcd = importlib.util.module_from_spec(_rcd_spec)
sys.modules["legacy_run_cross_dataset"] = legacy_rcd
_rcd_spec.loader.exec_module(legacy_rcd)


# ---------------------------------------------------------------------------
# 1. 13 Active Atoms & Inactive Atom Rejection
# ---------------------------------------------------------------------------


def test_active_single_sentence_atoms_locked_at_13() -> None:
    assert len(ACTIVE_SINGLE_SENTENCE_ATOMS) == 13
    assert len(ACTIVE_EVENT_ATOMS) == 5
    assert INACTIVE_SINGLE_SENTENCE_ATOMS == frozenset({"ASSOCIATED_WITH", "SAME_PRED"})
    assert "ASSOCIATED_WITH" not in ACTIVE_SINGLE_SENTENCE_ATOMS
    assert "SAME_PRED" not in ACTIVE_SINGLE_SENTENCE_ATOMS


@pytest.mark.parametrize("inactive_atom", ["ASSOCIATED_WITH", "SAME_PRED"])
def test_inactive_atoms_in_ast_rejected_with_fail_inactive_atom(inactive_atom: str) -> None:
    inventory = (Boundary("b1", "TREATS", "event", (0, 6), "treats"),)
    # Direct atom in node
    nodes_direct = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n_bad", frozenset({inactive_atom}), (), True),
    )
    res_direct = verify_mapping_v2(inventory, None, nodes_direct)
    assert res_direct.decision == FAIL_INACTIVE_ATOM
    assert FAIL_INACTIVE_ATOM in res_direct.detailed_codes

    # Inactive atom in HornRule head
    nodes_rule = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n_r", frozenset(), (HornRule(frozenset({"TREATS"}), inactive_atom),), True),
    )
    res_rule = verify_mapping_v2(inventory, None, nodes_rule)
    assert res_rule.decision == FAIL_INACTIVE_ATOM


def test_inactive_atom_in_inventory_rejected_with_fail_inactive_atom() -> None:
    inventory = compile_inventory(EXAMPLE5_SENTENCE, "SemRep-TREATS")
    assert any(item.atom == "SAME_PRED" for item in inventory)
    nodes = tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
    )
    assert decide_mapping_v2(inventory, "SemRep-TREATS", nodes) == FAIL_INACTIVE_ATOM


# ---------------------------------------------------------------------------
# 2. scientific=False Pre-Filtering (PLAN-B1 (c))
# ---------------------------------------------------------------------------


def test_scientific_false_filtered_before_support_enumeration_and_closure() -> None:
    inventory = (Boundary("b1", "TREATS", "event", (0, 6), "treats"),)
    nodes_with_meta = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n_meta_dup", frozenset({"TREATS"}), (), False),
        Node("n_meta_extra", frozenset({"FACT"}), (), False),
    )
    # v1 RED: enumerates non-scientific n_meta_dup -> false FAIL-AMBIGUOUS
    assert decide_mapping_v1(inventory, None, nodes_with_meta) == FAIL_AMBIGUOUS
    # v2 GREEN: filters scientific=False beforehand -> ACCEPT
    assert decide_mapping_v2(inventory, None, nodes_with_meta) == ACCEPT

    # If ONLY a scientific=False node carries TREATS, v2 rejects as FAIL-OMISSION
    nodes_only_meta = (Node("n_meta", frozenset({"TREATS"}), (), False),)
    res = verify_mapping_v2(inventory, None, nodes_only_meta)
    assert res.decision == FAIL_OMISSION
    assert FAIL_NO_SUPPORT in res.detailed_codes


# ---------------------------------------------------------------------------
# 3. Four Extreme Algebraic Counterexamples (PLAN-B1 & Round 2 Q4)
# ---------------------------------------------------------------------------


def test_counterexample_1_multi_instance_2x_treats_plus_fact_v1_red_v2_green() -> None:
    inventory = (
        Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_t2", "TREATS", "event", (10, 16), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    nodes = (
        Node("n_t1", frozenset({"TREATS"}), (), True),
        Node("n_t2", frozenset({"TREATS"}), (), True),
        Node("n_f", frozenset({"FACT"}), (), True),
    )
    # v1 RED: falsely rejects valid multi-instance AST as FAIL-AMBIGUOUS
    assert decide_mapping_v1(inventory, None, nodes) == FAIL_AMBIGUOUS
    # v2 GREEN: unique unordered 2-packing {{n_t1}, {n_t2}}, NO distinct-closure check between same-atom supports
    res = verify_mapping_v2(inventory, None, nodes)
    assert res.decision == ACCEPT
    assert res.failures == ()


def test_counterexample_2_same_category_collapse_must_fail() -> None:
    # Argument same-category: HAS_AGENT vs HAS_THEME
    inv_arg = (
        Boundary("b_a", "HAS_AGENT", "argument", (0, 4), "drug"),
        Boundary("b_t", "HAS_THEME", "argument", (10, 17), "disease"),
    )
    nodes_arg = (Node("n_shared", frozenset({"HAS_AGENT", "HAS_THEME"}), (), True),)
    assert decide_mapping_v2(inv_arg, None, nodes_arg) == FAIL_COLLAPSE

    # Event same-category: INHIBITS vs STIMULATES
    inv_ev = (
        Boundary("b_e1", "INHIBITS", "event", (0, 7), "inhibit"),
        Boundary("b_e2", "STIMULATES", "event", (11, 19), "increase"),
    )
    nodes_ev = (Node("n_shared", frozenset({"INHIBITS", "STIMULATES"}), (), True),)
    assert decide_mapping_v2(inv_ev, None, nodes_ev) == FAIL_COLLAPSE

    # Factuality same-category: FACT vs PROBABLE
    inv_fac = (
        Boundary("b_f1", "FACT", "factuality", (0, 5), "is"),
        Boundary("b_f2", "PROBABLE", "factuality", (10, 14), "need"),
    )
    nodes_fac = (Node("n_shared", frozenset({"FACT", "PROBABLE"}), (), True),)
    assert decide_mapping_v2(inv_fac, None, nodes_fac) == FAIL_COLLAPSE


def test_counterexample_3_2x_treats_with_extra_or_collapsed_fact_must_fail() -> None:
    # Variant A: 2x TREATS inventory, candidate leaks unrequested FACT
    inv_no_fact = (
        Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_t2", "TREATS", "event", (10, 16), "treats"),
    )
    nodes_extra_fact = (
        Node("n_t1", frozenset({"TREATS", "FACT"}), (), True),
        Node("n_t2", frozenset({"TREATS"}), (), True),
    )
    res_extra = verify_mapping_v2(inv_no_fact, None, nodes_extra_fact)
    assert res_extra.decision == FAIL_EXTRA

    # Variant B: 2x TREATS + FACT inventory, FACT collapsed onto one TREATS node
    inv_with_fact = (
        Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_t2", "TREATS", "event", (10, 16), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    res_collapse = verify_mapping_v2(inv_with_fact, None, nodes_extra_fact)
    assert res_collapse.decision == FAIL_COLLAPSE


def test_counterexample_4_horn_proper_subset_sharing_passes_only_with_distinct_closures() -> None:
    inventory = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    # S_TREATS = {n1} -> cl={TREATS}; S_FACT = {n1, n2} -> cl={TREATS, FACT}; S_1 ⊊ S_2 allowed!
    nodes_pass = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n2", frozenset(), (HornRule(frozenset({"TREATS"}), "FACT"),), True),
    )
    assert decide_mapping_v2(inventory, None, nodes_pass) == ACCEPT

    # If closures in Sigma_active coincide despite distinct node subsets -> FAIL-COLLAPSE
    # (e.g., n1={TREATS, FACT}, n2={HELPER} with no new Sigma_active atom distinguishing supports)
    inv_two_helpers = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    nodes_same_sigma_closure = (
        Node("n1", frozenset({"TREATS", "FACT"}), (), True),
    )
    assert decide_mapping_v2(inv_two_helpers, None, nodes_same_sigma_closure) == FAIL_COLLAPSE


# ---------------------------------------------------------------------------
# 4. All Deterministic Rejection Codes (incl. Multiplicity, Overlap, Ambiguous)
# ---------------------------------------------------------------------------


def test_all_deterministic_rejection_codes() -> None:
    inv_2t = (
        Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_t2", "TREATS", "event", (10, 16), "treats"),
    )

    # 1. FAIL-NO-SUPPORT (canonical FAIL-OMISSION)
    res_nosup = verify_mapping_v2(inv_2t, None, ())
    assert res_nosup.decision == FAIL_OMISSION
    assert FAIL_NO_SUPPORT in res_nosup.detailed_codes

    # 2. FAIL-INSUFFICIENT-MULTIPLICITY (canonical FAIL-COLLAPSE): 2x TREATS mapped to 1 node
    res_insuff = verify_mapping_v2(
        inv_2t, None, (Node("n1", frozenset({"TREATS"}), (), True),)
    )
    assert res_insuff.decision == FAIL_COLLAPSE
    assert FAIL_INSUFFICIENT_MULTIPLICITY in res_insuff.detailed_codes

    # 3. FAIL-OVERLAP (canonical FAIL-COLLAPSE): 2 minimal supports both share hub node n_hub
    nodes_overlap = (
        Node("n_hub", frozenset({"H_SHARED"}), (), True),
        Node("n_a", frozenset({"H_A"}), (HornRule(frozenset({"H_SHARED", "H_A"}), "TREATS"),), True),
        Node("n_b", frozenset({"H_B"}), (HornRule(frozenset({"H_SHARED", "H_B"}), "TREATS"),), True),
    )
    res_overlap = verify_mapping_v2(inv_2t, None, nodes_overlap)
    assert res_overlap.decision == FAIL_COLLAPSE
    assert FAIL_OVERLAP in res_overlap.detailed_codes

    # 4. FAIL-AMBIGUOUS: 3 disjoint supports for k_a=2 -> C(3,2)=3 packings -> early stop on 2nd
    nodes_ambig = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n2", frozenset({"TREATS"}), (), True),
        Node("n3", frozenset({"TREATS"}), (), True),
    )
    res_ambig = verify_mapping_v2(inv_2t, None, nodes_ambig)
    assert res_ambig.decision == FAIL_AMBIGUOUS
    assert FAIL_AMBIGUOUS in res_ambig.detailed_codes

    # 5. FAIL-EXTRA: derived via Horn rule
    inv_1t = (Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),)
    nodes_extra_horn = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n_r", frozenset(), (HornRule(frozenset({"TREATS"}), "FACT"),), True),
    )
    res_extra = verify_mapping_v2(inv_1t, None, nodes_extra_horn)
    assert res_extra.decision == FAIL_EXTRA
    assert FAIL_EXTRA in res_extra.detailed_codes

    # 6. Priority order: FAIL-OMISSION > FAIL-AMBIGUOUS > FAIL-COLLAPSE > FAIL-EXTRA
    inv_prio = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    nodes_multi_fail = (
        Node("n1", frozenset({"TREATS", "NEG"}), (), True),
        Node("n2", frozenset({"TREATS"}), (), True),
    )
    failures = decide_mapping_v2_failures(inv_prio, None, nodes_multi_fail)
    assert failures == (FAIL_OMISSION, FAIL_AMBIGUOUS, FAIL_EXTRA)
    assert decide_mapping_v2(inv_prio, None, nodes_multi_fail) == FAIL_OMISSION


# ---------------------------------------------------------------------------
# 5. Pruning & Complexity Stress Tests (< 0.5s, no hanging)
# ---------------------------------------------------------------------------


def test_28_node_linear_fast_path_passes_quickly() -> None:
    inventory = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    # 2 target nodes + 26 auxiliary helper nodes (with irrelevant Horn rule not deriving targets)
    nodes = [
        Node("n_t", frozenset({"TREATS"}), (), True),
        Node("n_f", frozenset({"FACT"}), (), True),
        Node("n_aux_0", frozenset({"H_0"}), (HornRule(frozenset({"H_0"}), "H_1"),), True),
    ] + [Node(f"n_aux_{i}", frozenset({f"H_{i}"}), (), True) for i in range(1, 26)]
    assert len(nodes) == 28

    t0 = time.perf_counter()
    res = verify_mapping_v2(inventory, None, tuple(nodes))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert res.decision == ACCEPT
    assert res.used_linear_fast_path == {"TREATS": True, "FACT": True}


def test_26_node_rule_enum_hits_fail_complexity_cap_quickly() -> None:
    inventory = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    nodes = [
        Node("n_t", frozenset({"TREATS"}), (), True),
        Node("n_r", frozenset(), (HornRule(frozenset({"TREATS"}), "FACT"),), True),
    ] + [Node(f"n_aux_{i}", frozenset({f"H_{i}"}), (), True) for i in range(24)]
    assert len(nodes) == 26

    t0 = time.perf_counter()
    res = verify_mapping_v2(inventory, None, tuple(nodes))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert res.decision == FAIL_COMPLEXITY_CAP
    assert FAIL_COMPLEXITY_CAP in res.detailed_codes


def test_step_budget_100k_cap_under_24_nodes_triggers_complexity_cap() -> None:
    # 24 relevant nodes requiring size-8 support for FACT -> C(24,1..7) > 100,000 steps
    inventory = (Boundary("b_f", "FACT", "factuality", (0, 4), "fact"),)
    premises = frozenset(f"P_{i}" for i in range(8))
    nodes = [
        Node(f"n_{i}", frozenset({f"P_{i % 8}"}), (), True) for i in range(23)
    ] + [Node("n_rule", frozenset(), (HornRule(premises, "FACT"),), True)]
    assert len(nodes) == 24

    t0 = time.perf_counter()
    res = verify_mapping_v2(inventory, None, tuple(nodes))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert res.decision == FAIL_COMPLEXITY_CAP
    assert res.steps_used > 100_000


# ---------------------------------------------------------------------------
# 6. v1 vs v2 Side-by-Side Contrast on Real Compiled Multi-Instance Sentence
# ---------------------------------------------------------------------------


def test_v1_vs_v2_contrast_on_multi_instance_sentence() -> None:
    # Sentence with two TREATS predicates (and repeated HAS_AGENT / HAS_THEME / FACT)
    sentence = "Aspirin treats headache; ibuprofen treats fever."
    inventory = compile_inventory(sentence, None)
    treats_count = sum(1 for b in inventory if b.atom == "TREATS")
    assert treats_count == 2

    faithful_nodes = fc_v2.faithful(inventory)
    # v1 fails on multi-instance faithful AST; v2 accepts it
    assert decide_mapping_v1(inventory, None, faithful_nodes) == FAIL_AMBIGUOUS
    assert decide_mapping_v2(inventory, None, faithful_nodes) == ACCEPT

    # Both v1 and v2 reject all single and mixed fault constructions
    for name in (
        "omission",
        "collapse",
        "extra_atom",
        "omit_plus_extra",
        "collapse_plus_extra",
        "omit_plus_collapse",
    ):
        nodes, truth = fc_v2.build_construction_v2(name, inventory)
        assert truth == "REJECT"
        assert nodes is not None
        assert decide_mapping_v1(inventory, None, nodes) != ACCEPT
        assert decide_mapping_v2(inventory, None, nodes) != ACCEPT


# ---------------------------------------------------------------------------
# 7. Rewritten omission() & 3 Mixed-Fault Invariants (RED -> GREEN)
# ---------------------------------------------------------------------------


def test_legacy_omission_bug_red_and_v2_omission_green() -> None:
    # RED: legacy omission() on EXAMPLE5_SENTENCE (PROBABLE, no FACT) falsely injects FACT
    inv5 = compile_inventory(EXAMPLE5_SENTENCE, None)
    assert "FACT" not in fc_v2.inv_atoms(inv5)
    legacy_nodes_5 = legacy_rcd.omission(inv5)
    assert any("FACT" in n.atoms for n in legacy_nodes_5)

    # RED: legacy omission() on a 2-boundary [TREATS, FACT] sentence emits {TREATS, FACT} -> ACCEPTED!
    inv_2 = (
        Boundary("b_e", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    legacy_nodes_2 = legacy_rcd.omission(inv_2)
    assert decide_mapping_v2(inv_2, None, legacy_nodes_2) == ACCEPT

    # GREEN: v2 omission() deletes >=1 real boundary, never injects fake FACT, always rejected by v2
    for sent in (EXAMPLE5_SENTENCE, EXAMPLE6_SENTENCE, EXAMPLE1_SENTENCE, CAMP_SENTENCE):
        inv = compile_inventory(sent, None)
        orig_atoms = fc_v2.inv_atoms(inv)
        omitted_nodes = fc_v2.omission(inv)
        kept_atoms = {a for n in omitted_nodes for a in n.atoms}
        assert 1 <= len(omitted_nodes) < len(inv)
        assert kept_atoms <= orig_atoms
        if "FACT" not in orig_atoms:
            assert "FACT" not in kept_atoms
        assert decide_mapping_v2(inv, None, omitted_nodes) != ACCEPT

    # GREEN on 2-boundary [TREATS, FACT]: deletes FACT, v2 returns FAIL-OMISSION
    v2_nodes_2 = fc_v2.omission(inv_2)
    assert len(v2_nodes_2) == 1
    assert decide_mapping_v2(inv_2, None, v2_nodes_2) == FAIL_OMISSION

    # GREEN on multi-instance [TREATS, TREATS, FACT]: prioritizes k_a==1 non-event FACT per [NB-4]
    inv_multi = (
        Boundary("b_t1", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_t2", "TREATS", "event", (10, 16), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    v2_nodes_multi = fc_v2.omission(inv_multi)
    assert len(v2_nodes_multi) == 2
    assert decide_mapping_v2(inv_multi, None, v2_nodes_multi) == FAIL_OMISSION


def test_extra_atom_and_three_mixed_fault_constructors_and_preconditions() -> None:
    inv5 = compile_inventory(EXAMPLE5_SENTENCE, None)
    assert len(inv5) >= 3

    # extra_atom never uses inactive atoms
    nodes_extra = fc_v2.extra_atom(inv5)
    extra_atoms = {a for n in nodes_extra for a in n.atoms} - fc_v2.inv_atoms(inv5)
    assert len(extra_atoms) == 1
    assert extra_atoms <= ACTIVE_SINGLE_SENTENCE_ATOMS
    assert not (extra_atoms & INACTIVE_SINGLE_SENTENCE_ATOMS)
    assert decide_mapping_v2(inv5, None, nodes_extra) == FAIL_EXTRA

    # Mixed 1: omit_plus_extra -> hits both FAIL-OMISSION and FAIL-EXTRA
    nodes_oe = fc_v2.omit_plus_extra(inv5)
    assert len(nodes_oe) == len(inv5)  # -1 omitted +1 extra
    f_oe = decide_mapping_v2_failures(inv5, None, nodes_oe)
    assert FAIL_OMISSION in f_oe
    assert FAIL_EXTRA in f_oe

    # Mixed 2: collapse_plus_extra -> hits both FAIL-COLLAPSE and FAIL-EXTRA
    nodes_ce = fc_v2.collapse_plus_extra(inv5)
    assert len(nodes_ce) == 2
    f_ce = decide_mapping_v2_failures(inv5, None, nodes_ce)
    assert FAIL_COLLAPSE in f_ce
    assert FAIL_EXTRA in f_ce

    # Mixed 3: omit_plus_collapse -> hits both FAIL-OMISSION and FAIL-COLLAPSE when len >= 3
    nodes_oc = fc_v2.omit_plus_collapse(inv5)
    assert len(nodes_oc) == 1
    f_oc = decide_mapping_v2_failures(inv5, None, nodes_oc)
    assert FAIL_OMISSION in f_oc
    assert FAIL_COLLAPSE in f_oc

    # Precondition len < 3 for omit_plus_collapse -> deterministic N/A_PRECONDITION_LEN_LT_3
    inv_2 = (
        Boundary("b_e", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    with pytest.raises(fc_v2.PreconditionNotMetError) as exc_info:
        fc_v2.omit_plus_collapse(inv_2)
    assert exc_info.value.code == "N/A_PRECONDITION_LEN_LT_3"
    built_nodes, built_status = fc_v2.build_construction_v2("omit_plus_collapse", inv_2)
    assert built_nodes is None
    assert built_status == "N/A_PRECONDITION_LEN_LT_3"


# ---------------------------------------------------------------------------
# 8. Stage 1 Review Regression Tests (S1-P0-1, S1-P0-2, NB-S1-2)
# ---------------------------------------------------------------------------


def test_s1_p0_1_single_node_horn_closure_and_strict_minimality() -> None:
    inventory = (Boundary("b_t", "TREATS", "event", (0, 6), "treats"),)

    # Case 1A: single node derives target atom via premise H1 -> TREATS
    nodes_1a = (
        Node("n1", frozenset({"H1"}), (HornRule(frozenset({"H1"}), "TREATS"),), True),
    )
    assert decide_mapping_v1(inventory, None, nodes_1a) == ACCEPT
    supports_1a, used_fast_1a = inclusion_minimal_supports_v2(nodes_1a, "TREATS")
    assert used_fast_1a is False
    assert supports_1a == (frozenset({"n1"}),)
    res_1a = verify_mapping_v2(inventory, None, nodes_1a)
    assert res_1a.decision == ACCEPT
    assert res_1a.assigned_supports["b_t"] == frozenset({"n1"})

    # Case 1B: single node derives target atom via empty-premise Horn rule () -> TREATS
    nodes_1b = (
        Node("n1", frozenset(), (HornRule(frozenset(), "TREATS"),), True),
    )
    assert decide_mapping_v1(inventory, None, nodes_1b) == ACCEPT
    supports_1b, _ = inclusion_minimal_supports_v2(nodes_1b, "TREATS")
    assert supports_1b == (frozenset({"n1"}),)
    assert decide_mapping_v2(inventory, None, nodes_1b) == ACCEPT

    # Case 1C: n1 alone entails TREATS, n2 has redundant H1 -> minimal support MUST be ONLY {'n1'}
    nodes_1c = (
        Node("n1", frozenset({"H1"}), (HornRule(frozenset({"H1"}), "TREATS"),), True),
        Node("n2", frozenset({"H1"}), (), True),
    )
    supports_1c, _ = inclusion_minimal_supports_v2(nodes_1c, "TREATS")
    assert supports_1c == (frozenset({"n1"}),)
    res_1c = verify_mapping_v2(inventory, None, nodes_1c)
    assert res_1c.decision == ACCEPT
    assert res_1c.assigned_supports["b_t"] == frozenset({"n1"})

    # Case 1D: single-node multi-step Horn chain H1 -> H2 -> TREATS
    nodes_chain = (
        Node(
            "n1",
            frozenset({"H1"}),
            (
                HornRule(frozenset({"H1"}), "H2"),
                HornRule(frozenset({"H2"}), "TREATS"),
            ),
            True,
        ),
    )
    supports_chain, _ = inclusion_minimal_supports_v2(nodes_chain, "TREATS")
    assert supports_chain == (frozenset({"n1"}),)
    assert decide_mapping_v2(inventory, None, nodes_chain) == ACCEPT


def test_s1_p0_2_strict_closed_vocab_rejects_unknown_oov_atoms() -> None:
    inventory = (
        Boundary("b_t", "TREATS", "event", (0, 6), "treats"),
        Boundary("b_f", "FACT", "factuality", (0, 6), "treats"),
    )
    nodes_oov = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n2", frozenset({"FACT"}), (), True),
        Node("n3", frozenset({"CORRELATES_WITH"}), (), True),
    )
    res = verify_mapping_v2(inventory, None, nodes_oov, strict_closed_vocab=True)
    assert res.decision == FAIL_EXTRA
    assert FAIL_EXTRA in res.failures
    assert FAIL_UNKNOWN_OOV in res.detailed_codes

    # OOV inside a HornRule or scientific=False node is also rejected under strict_closed_vocab
    nodes_oov_rule = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n2", frozenset({"FACT"}), (HornRule(frozenset({"CORRELATES_WITH"}), "TREATS"),), True),
    )
    assert decide_mapping_v2(inventory, None, nodes_oov_rule, strict_closed_vocab=True) == FAIL_EXTRA


@pytest.mark.parametrize("inactive_atom", ["ASSOCIATED_WITH", "SAME_PRED"])
def test_nb_s1_2_inactive_atom_in_scientific_false_node_also_rejected(inactive_atom: str) -> None:
    inventory = (Boundary("b1", "TREATS", "event", (0, 6), "treats"),)
    nodes = (
        Node("n1", frozenset({"TREATS"}), (), True),
        Node("n_meta", frozenset({inactive_atom}), (), False),
    )
    assert decide_mapping_v2(inventory, None, nodes) == FAIL_INACTIVE_ATOM
