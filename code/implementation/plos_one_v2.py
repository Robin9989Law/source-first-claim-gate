"""PLOS ONE Route A v2 verifier: 13-atom single-sentence scope, multiplicity-aware
disjoint minimal-support matching, pruning, early-stop ambiguity, and complexity cap.

Preserves r17_source_analyze_e16.py untouched as the v1 ablation control.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

try:
    from implementation.r17_source_analyze_e16 import (
        ARGUMENT_ATOMS,
        EVENT_ATOMS,
        FACTUALITY_ATOMS,
        SIGMA_ATOMS,
        Boundary,
        HornRule,
        Node,
        close_atoms,
        compile_inventory,
        decide_mapping as _decide_mapping_v1,
        decide_mapping_failures as _decide_mapping_failures_v1,
        inclusion_minimal_supports as inclusion_minimal_supports_v1,
        sat_xor,
    )
except ImportError:  # pragma: no cover - fallback for direct package/path loading
    from r17_source_analyze_e16 import (
        ARGUMENT_ATOMS,
        EVENT_ATOMS,
        FACTUALITY_ATOMS,
        SIGMA_ATOMS,
        Boundary,
        HornRule,
        Node,
        close_atoms,
        compile_inventory,
        decide_mapping as _decide_mapping_v1,
        decide_mapping_failures as _decide_mapping_failures_v1,
        inclusion_minimal_supports as inclusion_minimal_supports_v1,
        sat_xor,
    )

try:
    from implementation.plos_one_compiler_v2 import compile_inventory_v2
except ImportError:  # pragma: no cover - fallback for direct package/path loading
    from plos_one_compiler_v2 import compile_inventory_v2

INACTIVE_SINGLE_SENTENCE_ATOMS: frozenset[str] = frozenset(
    {"ASSOCIATED_WITH", "SAME_PRED"}
)
ACTIVE_SINGLE_SENTENCE_ATOMS: frozenset[str] = (
    SIGMA_ATOMS - INACTIVE_SINGLE_SENTENCE_ATOMS
)
ACTIVE_EVENT_ATOMS: frozenset[str] = EVENT_ATOMS - frozenset({"ASSOCIATED_WITH"})

assert len(ACTIVE_SINGLE_SENTENCE_ATOMS) == 13
assert len(ACTIVE_EVENT_ATOMS) == 5

MAX_BOUNDARIES: int = 8
MAX_RULE_ENUM_NODES: int = 24
MAX_SEARCH_STEPS: int = 100_000

ACCEPT = "ACCEPT"
FAIL_COMPLEXITY_CAP = "FAIL-COMPLEXITY-CAP"
FAIL_INACTIVE_ATOM = "FAIL-INACTIVE-ATOM"
FAIL_OMISSION = "FAIL-OMISSION"
FAIL_AMBIGUOUS = "FAIL-AMBIGUOUS"
FAIL_COLLAPSE = "FAIL-COLLAPSE"
FAIL_EXTRA = "FAIL-EXTRA"

# Detailed diagnostic sub-codes
FAIL_NO_SUPPORT = "FAIL-NO-SUPPORT"
FAIL_INSUFFICIENT_MULTIPLICITY = "FAIL-INSUFFICIENT-MULTIPLICITY"
FAIL_OVERLAP = "FAIL-OVERLAP"
FAIL_UNKNOWN_OOV = "FAIL-UNKNOWN-OOV"

PRIMARY_FAILURE_PRIORITY: tuple[str, ...] = (
    FAIL_COMPLEXITY_CAP,
    FAIL_INACTIVE_ATOM,
    FAIL_OMISSION,
    FAIL_AMBIGUOUS,
    FAIL_COLLAPSE,
    FAIL_EXTRA,
)


class _ComplexityCapExceeded(Exception):
    """Internal signal raised when node cap or shared step budget is exceeded."""


class _StepBudget:
    """Shared deterministic step counter across support enumeration and packing."""

    def __init__(self, limit: int = MAX_SEARCH_STEPS) -> None:
        self.limit = limit
        self.steps = 0

    def tick(self, count: int = 1) -> None:
        self.steps += count
        if self.steps > self.limit:
            raise _ComplexityCapExceeded(
                f"Search step budget exceeded: {self.steps} > {self.limit}"
            )


@dataclass(frozen=True)
class V2VerificationResult:
    decision: str
    failures: tuple[str, ...]
    detailed_codes: tuple[str, ...]
    steps_used: int
    used_linear_fast_path: dict[str, bool]
    assigned_supports: dict[str, frozenset[str]]


def decide_mapping_v1(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> str:
    """Control v1 verifier (exact delegation to r17_source_analyze_e16.decide_mapping)."""
    return _decide_mapping_v1(inventory, identity_context, nodes)


def decide_mapping_v1_failures(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> tuple[str, ...]:
    """Control v1 failure list (exact delegation to r17_source_analyze_e16)."""
    return _decide_mapping_failures_v1(inventory, identity_context, nodes)


def _find_inactive_atoms_in_ast(nodes: Iterable[Node]) -> set[str]:
    found: set[str] = set()
    for node in nodes:
        found.update(node.atoms & INACTIVE_SINGLE_SENTENCE_ATOMS)
        for rule in node.rules:
            if rule.head in INACTIVE_SINGLE_SENTENCE_ATOMS:
                found.add(rule.head)
            found.update(rule.premises & INACTIVE_SINGLE_SENTENCE_ATOMS)
    return found


def _find_unknown_oov_atoms_in_ast(nodes: Iterable[Node]) -> set[str]:
    found: set[str] = set()
    for node in nodes:
        for atom in node.atoms:
            if (
                atom not in ACTIVE_SINGLE_SENTENCE_ATOMS
                and atom not in INACTIVE_SINGLE_SENTENCE_ATOMS
            ):
                found.add(atom)
        for rule in node.rules:
            if (
                rule.head not in ACTIVE_SINGLE_SENTENCE_ATOMS
                and rule.head not in INACTIVE_SINGLE_SENTENCE_ATOMS
            ):
                found.add(rule.head)
            for prem in rule.premises:
                if (
                    prem not in ACTIVE_SINGLE_SENTENCE_ATOMS
                    and prem not in INACTIVE_SINGLE_SENTENCE_ATOMS
                ):
                    found.add(prem)
    return found


def _reverse_dependency_closure(
    sci_nodes: tuple[Node, ...],
    target_atom: str,
    reachable_atoms: frozenset[str],
) -> tuple[set[str], set[HornRule], list[int]]:
    """Compute backward-reachable atoms, fireable Horn rules, and relevant node indices."""
    fireable_rules: list[HornRule] = [
        rule
        for node in sci_nodes
        for rule in node.rules
        if rule.premises <= reachable_atoms
    ]
    needed_atoms: set[str] = {target_atom}
    rev_rules: set[HornRule] = set()
    changed = True
    while changed:
        changed = False
        for rule in fireable_rules:
            if rule.head in needed_atoms and rule not in rev_rules:
                rev_rules.add(rule)
                if not (rule.premises <= needed_atoms):
                    needed_atoms.update(rule.premises)
                    changed = True

    if not rev_rules:
        return needed_atoms, rev_rules, []

    rel_indices = [
        idx
        for idx, node in enumerate(sci_nodes)
        if (node.atoms & needed_atoms)
        or any(rule in rev_rules for rule in node.rules)
    ]
    return needed_atoms, rev_rules, rel_indices


def _subset_entails_with_rules(
    sci_nodes: tuple[Node, ...],
    indices: tuple[int, ...],
    target_atom: str,
    rev_rules: set[HornRule],
) -> bool:
    derived: set[str] = set()
    active_rules: list[HornRule] = []
    for idx in indices:
        node = sci_nodes[idx]
        derived.update(node.atoms)
        if target_atom in derived:
            return True
        for rule in node.rules:
            if rule in rev_rules:
                active_rules.append(rule)
    changed = True
    while changed:
        changed = False
        for rule in active_rules:
            if rule.premises <= derived and rule.head not in derived:
                derived.add(rule.head)
                if rule.head == target_atom:
                    return True
                changed = True
    return False


def _enumerate_minimal_supports_for_atom(
    sci_nodes: tuple[Node, ...],
    total_nodes_count: int,
    target_atom: str,
    reachable_atoms: frozenset[str],
    budget: _StepBudget,
    max_nodes: int = MAX_RULE_ENUM_NODES,
) -> tuple[tuple[frozenset[int], ...], bool]:
    """Return (minimal_supports_as_sci_index_frozensets, used_linear_fast_path)."""
    if target_atom not in reachable_atoms:
        return (), True

    _, rev_rules, rel_indices = _reverse_dependency_closure(
        sci_nodes, target_atom, reachable_atoms
    )

    if not rev_rules:
        # Linear O(|N_sci(p)|) fast path: no fireable Horn rule derives target_atom.
        supports: list[frozenset[int]] = []
        for idx, node in enumerate(sci_nodes):
            budget.tick()
            if target_atom in node.atoms:
                supports.append(frozenset({idx}))
        return tuple(supports), True

    # Rule-based enumeration required: enforce |N(p)|, |N_sci(p)|, |N_rel(a)| caps.
    if (
        total_nodes_count > max_nodes
        or len(sci_nodes) > max_nodes
        or len(rel_indices) > max_nodes
    ):
        raise _ComplexityCapExceeded(
            f"Rule enumeration node cap exceeded: total={total_nodes_count}, "
            f"sci={len(sci_nodes)}, rel={len(rel_indices)} > {max_nodes}"
        )

    found_masks: list[int] = []
    found_sets: list[frozenset[int]] = []

    # Bit position i in mask corresponds to rel_indices[i].
    n_rel = len(rel_indices)
    singleton_mask = 0
    for pos, sci_idx in enumerate(rel_indices):
        budget.tick()
        if target_atom in sci_nodes[sci_idx].atoms or _subset_entails_with_rules(
            sci_nodes, (sci_idx,), target_atom, rev_rules
        ):
            bit = 1 << pos
            singleton_mask |= bit
            found_masks.append(bit)
            found_sets.append(frozenset({sci_idx}))

    # Only non-singleton relevant nodes can participate in minimal supports of size >= 2.
    candidate_positions = [
        pos for pos in range(n_rel) if not (singleton_mask & (1 << pos))
    ]
    n_cand = len(candidate_positions)

    def _search_size(
        start_pos: int,
        remaining: int,
        current_mask: int,
        chosen_sci_indices: list[int],
    ) -> None:
        budget.tick()
        # Superset pruning: if any smaller minimal support is already contained, prune.
        for fm in found_masks:
            if (current_mask & fm) == fm:
                return
        if remaining == 0:
            if _subset_entails_with_rules(
                sci_nodes, tuple(chosen_sci_indices), target_atom, rev_rules
            ):
                found_masks.append(current_mask)
                found_sets.append(frozenset(chosen_sci_indices))
            return
        # Not enough remaining candidates to reach target size.
        if n_cand - start_pos < remaining:
            return
        for cand_idx in range(start_pos, n_cand - remaining + 1):
            pos = candidate_positions[cand_idx]
            next_mask = current_mask | (1 << pos)
            if any((next_mask & fm) == fm for fm in found_masks):
                continue
            chosen_sci_indices.append(rel_indices[pos])
            _search_size(cand_idx + 1, remaining - 1, next_mask, chosen_sci_indices)
            chosen_sci_indices.pop()

    for size in range(2, n_cand + 1):
        _search_size(0, size, 0, [])

    return tuple(found_sets), False


def inclusion_minimal_supports_v2(
    nodes: tuple[Node, ...],
    atom: str,
    *,
    max_nodes: int = MAX_RULE_ENUM_NODES,
    max_steps: int = MAX_SEARCH_STEPS,
) -> tuple[tuple[frozenset[str], ...], bool]:
    """Enumerate inclusion-minimal supports of `atom` over N_sci(p) with pruning & caps."""
    sci_nodes = tuple(node for node in nodes if node.scientific)
    reachable_atoms = close_atoms(sci_nodes)
    budget = _StepBudget(max_steps)
    idx_supports, used_fast = _enumerate_minimal_supports_for_atom(
        sci_nodes, len(nodes), atom, reachable_atoms, budget, max_nodes=max_nodes
    )
    id_supports = tuple(
        frozenset(sci_nodes[idx].node_id for idx in support)
        for support in idx_supports
    )
    return id_supports, used_fast


def _find_unordered_disjoint_packings(
    supports: tuple[frozenset[int], ...],
    k: int,
    budget: _StepBudget,
) -> list[tuple[frozenset[int], ...]]:
    """Find up to 2 distinct unordered pairwise-disjoint k-packings (early-stop on 2nd)."""
    ordered = sorted(supports, key=lambda s: (len(s), sorted(s)))
    m = len(ordered)
    if k <= 0 or m < k:
        return []
    if k == 1:
        return [(ordered[0],)] if m == 1 else [(ordered[0],), (ordered[1],)]

    packings: list[tuple[frozenset[int], ...]] = []
    chosen: list[frozenset[int]] = []
    used: set[int] = set()

    def _backtrack(start_idx: int) -> None:
        budget.tick()
        if len(packings) >= 2:
            return
        if len(chosen) == k:
            packings.append(tuple(chosen))
            return
        need = k - len(chosen)
        if m - start_idx < need:
            return
        for idx in range(start_idx, m - need + 1):
            sup = ordered[idx]
            if sup & used:
                continue
            used.update(sup)
            chosen.append(sup)
            _backtrack(idx + 1)
            chosen.pop()
            used.difference_update(sup)
            if len(packings) >= 2:
                return

    _backtrack(0)
    return packings


def _ordered_unique(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def verify_mapping_v2(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
    *,
    max_nodes: int = MAX_RULE_ENUM_NODES,
    max_steps: int = MAX_SEARCH_STEPS,
    strict_closed_vocab: bool = False,
) -> V2VerificationResult:
    """Verify candidate AST `nodes` against `inventory` under PLOS ONE Route A v2 spec."""
    canonical_failures: list[str] = []
    detailed_codes: list[str] = []
    used_fast_paths: dict[str, bool] = {}
    assigned_idx_supports: dict[str, frozenset[int]] = {}
    budget = _StepBudget(max_steps)

    # Check inactive atoms across inventory and ALL AST nodes (both scientific=True and
    # scientific=False nodes are forbidden from emitting inactive atoms, matching schema_only).
    inv_inactive = any(
        item.atom in INACTIVE_SINGLE_SENTENCE_ATOMS
        or item.atom not in ACTIVE_SINGLE_SENTENCE_ATOMS
        for item in inventory
    )
    if (identity_context and any(item.cls == "identity" for item in inventory)) or inv_inactive:
        canonical_failures.append(FAIL_INACTIVE_ATOM)
        detailed_codes.append(FAIL_INACTIVE_ATOM)

    ast_inactive = _find_inactive_atoms_in_ast(nodes)
    if ast_inactive:
        canonical_failures.append(FAIL_INACTIVE_ATOM)
        detailed_codes.append(FAIL_INACTIVE_ATOM)

    if strict_closed_vocab:
        unknown_oov = _find_unknown_oov_atoms_in_ast(nodes)
        if unknown_oov:
            canonical_failures.append(FAIL_EXTRA)
            detailed_codes.append(FAIL_UNKNOWN_OOV)

    # Rule 1: Filter scientific=False nodes prior to support enumeration and whole-graph closure.
    sci_nodes = tuple(node for node in nodes if node.scientific)
    reachable_atoms = close_atoms(sci_nodes)

    # Group inventory boundaries by atom (preserving inventory order).
    boundaries_by_atom: dict[str, list[Boundary]] = {}
    for item in inventory:
        boundaries_by_atom.setdefault(item.atom, []).append(item)

    complexity_hit = False
    try:
        for atom, atom_boundaries in boundaries_by_atom.items():
            if atom not in ACTIVE_SINGLE_SENTENCE_ATOMS:
                continue
            k_a = len(atom_boundaries)
            supports_a, used_fast = _enumerate_minimal_supports_for_atom(
                sci_nodes,
                len(nodes),
                atom,
                reachable_atoms,
                budget,
                max_nodes=max_nodes,
            )
            used_fast_paths[atom] = used_fast

            if len(supports_a) == 0:
                canonical_failures.append(FAIL_OMISSION)
                detailed_codes.append(FAIL_NO_SUPPORT)
                continue

            if len(supports_a) < k_a:
                canonical_failures.append(FAIL_COLLAPSE)
                detailed_codes.append(FAIL_INSUFFICIENT_MULTIPLICITY)
                continue

            packings = _find_unordered_disjoint_packings(supports_a, k_a, budget)
            if len(packings) == 0:
                canonical_failures.append(FAIL_COLLAPSE)
                detailed_codes.append(FAIL_OVERLAP)
                continue
            if len(packings) >= 2:
                canonical_failures.append(FAIL_AMBIGUOUS)
                detailed_codes.append(FAIL_AMBIGUOUS)
                continue

            chosen_packing = packings[0]
            for boundary, support_indices in zip(atom_boundaries, chosen_packing):
                assigned_idx_supports[boundary.boundary_id] = support_indices
    except _ComplexityCapExceeded:
        complexity_hit = True
        canonical_failures.append(FAIL_COMPLEXITY_CAP)
        detailed_codes.append(FAIL_COMPLEXITY_CAP)

    if not complexity_hit:
        # Rule 5: Check ALL distinct-atom boundary pairs (cross-category & same-category).
        assigned_items = [
            item for item in inventory if item.boundary_id in assigned_idx_supports
        ]
        closure_cache: dict[frozenset[int], frozenset[str]] = {}

        def _active_closure(idx_set: frozenset[int]) -> frozenset[str]:
            cached = closure_cache.get(idx_set)
            if cached is None:
                raw = close_atoms(sci_nodes[idx] for idx in idx_set)
                cached = raw & ACTIVE_SINGLE_SENTENCE_ATOMS
                closure_cache[idx_set] = cached
            return cached

        distinct_pair_collapsed = False
        for i in range(len(assigned_items)):
            left = assigned_items[i]
            left_sup = assigned_idx_supports[left.boundary_id]
            left_cl = _active_closure(left_sup)
            for j in range(i + 1, len(assigned_items)):
                right = assigned_items[j]
                if left.atom == right.atom:
                    # Rule 4: NO distinct-closure check between same-atom disjoint supports.
                    continue
                right_sup = assigned_idx_supports[right.boundary_id]
                if left_sup == right_sup:
                    distinct_pair_collapsed = True
                    break
                right_cl = _active_closure(right_sup)
                if not sat_xor(left_cl, right_cl):
                    distinct_pair_collapsed = True
                    break
            if distinct_pair_collapsed:
                break

        if distinct_pair_collapsed:
            canonical_failures.append(FAIL_COLLAPSE)
            detailed_codes.append(FAIL_COLLAPSE)

        # Rule 6: Extra active atoms in cl(N_sci(p)) \cap Sigma_active.
        inv_atom_set = {item.atom for item in inventory}
        extra_atoms = (reachable_atoms & ACTIVE_SINGLE_SENTENCE_ATOMS) - inv_atom_set
        if extra_atoms:
            canonical_failures.append(FAIL_EXTRA)
            detailed_codes.append(FAIL_EXTRA)

    unique_canonical = _ordered_unique(canonical_failures)
    unique_detailed = _ordered_unique(detailed_codes)

    decision = ACCEPT
    for code in PRIMARY_FAILURE_PRIORITY:
        if code in unique_canonical:
            decision = code
            break

    assigned_id_supports = {
        bid: frozenset(sci_nodes[idx].node_id for idx in idx_set)
        for bid, idx_set in assigned_idx_supports.items()
    }
    return V2VerificationResult(
        decision=decision,
        failures=unique_canonical,
        detailed_codes=unique_detailed,
        steps_used=budget.steps,
        used_linear_fast_path=used_fast_paths,
        assigned_supports=assigned_id_supports,
    )


def decide_mapping_v2_failures(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
    *,
    strict_closed_vocab: bool = False,
) -> tuple[str, ...]:
    """Return canonical v2 failure codes in priority order."""
    result = verify_mapping_v2(
        inventory,
        identity_context,
        nodes,
        strict_closed_vocab=strict_closed_vocab,
    )
    ordered = [code for code in PRIMARY_FAILURE_PRIORITY if code in result.failures]
    return tuple(ordered)


def decide_mapping_v2(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
    *,
    strict_closed_vocab: bool = False,
) -> str:
    """Return deterministic primary v2 decision (`ACCEPT` or single highest-priority code)."""
    return verify_mapping_v2(
        inventory,
        identity_context,
        nodes,
        strict_closed_vocab=strict_closed_vocab,
    ).decision
