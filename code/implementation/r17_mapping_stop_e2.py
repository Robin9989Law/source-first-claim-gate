"""Algorithm 1 epoch 2: compile_inventory(s, I) plus SAT-checked unique support."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable


EXAMPLE5_SENTENCE = (
    "Healthcare professionals need to consider antithrombotic and "
    "antihypertensive therapies for all stroke patients."
)
SIGMA_ATOMS = frozenset(
    {"TREATS", "PROBABLE", "FACT", "POSSIBLE", "CONDITIONAL", "SAME_PRED"}
)


@dataclass(frozen=True)
class Boundary:
    boundary_id: str
    atom: str
    cls: str


@dataclass(frozen=True)
class HornRule:
    premises: frozenset[str]
    head: str


@dataclass(frozen=True)
class Node:
    node_id: str
    atoms: frozenset[str] = field(default_factory=frozenset)
    rules: tuple[HornRule, ...] = ()
    scientific: bool = True


def compile_inventory(source: str, identity_context: str | None) -> tuple[Boundary, ...]:
    text = " ".join(source.lower().split())
    bounds: list[Boundary] = []
    if "therap" in text and ("stroke" in text or "cerebrovascular" in text):
        bounds.append(Boundary("b_event", "TREATS", "event"))
    if "need to consider" in text:
        bounds.append(Boundary("b_fact", "PROBABLE", "factuality"))
    if identity_context:
        bounds.append(Boundary("b_id", "SAME_PRED", "identity"))
    return tuple(bounds)


def close_atoms(nodes: Iterable[Node]) -> frozenset[str]:
    derived: set[str] = set()
    rules: list[HornRule] = []
    for node in nodes:
        derived.update(node.atoms)
        rules.extend(node.rules)
    changed = True
    while changed:
        changed = False
        for rule in rules:
            if rule.premises <= derived and rule.head not in derived:
                derived.add(rule.head)
                changed = True
    return frozenset(derived)


def entails(nodes: Iterable[Node], atom: str) -> bool:
    return atom in close_atoms(nodes)


def inclusion_minimal_supports(
    nodes: tuple[Node, ...], atom: str
) -> tuple[frozenset[str], ...]:
    indexed = list(nodes)
    found: list[frozenset[str]] = []
    for size in range(1, len(indexed) + 1):
        for combo in combinations(indexed, size):
            if not entails(combo, atom):
                continue
            ids = frozenset(node.node_id for node in combo)
            if any(existing <= ids for existing in found):
                continue
            found = [existing for existing in found if not ids <= existing]
            found.append(ids)
    return tuple(found)


def dpll(clauses: list[frozenset[tuple[str, bool]]]) -> bool:
    if not clauses:
        return True
    if any(len(clause) == 0 for clause in clauses):
        return False
    unit = next((next(iter(clause)) for clause in clauses if len(clause) == 1), None)
    if unit is not None:
        return dpll(_assign(clauses, unit[0], unit[1]))
    atom = next(iter(next(iter(clauses))))[0]
    return dpll(_assign(clauses, atom, True)) or dpll(_assign(clauses, atom, False))


def _assign(
    clauses: list[frozenset[tuple[str, bool]]], atom: str, value: bool
) -> list[frozenset[tuple[str, bool]]]:
    simplified: list[frozenset[tuple[str, bool]]] = []
    for clause in clauses:
        if (atom, value) in clause:
            continue
        simplified.append(
            frozenset(literal for literal in clause if literal != (atom, not value))
        )
    return simplified


def sat_xor(left_atoms: frozenset[str], right_atoms: frozenset[str]) -> bool:
    if left_atoms == right_atoms:
        return False
    if not (left_atoms or right_atoms):
        return False

    def conjunction_true(atoms: frozenset[str]) -> list[frozenset[tuple[str, bool]]]:
        return [frozenset({(atom, True)}) for atom in atoms]

    def miss_one(atoms: frozenset[str]) -> list[frozenset[tuple[str, bool]]]:
        if not atoms:
            return [frozenset()]
        return [frozenset((atom, False) for atom in atoms)]

    return dpll(conjunction_true(left_atoms) + miss_one(right_atoms)) or dpll(
        conjunction_true(right_atoms) + miss_one(left_atoms)
    )


def accept_if_field_present(
    inventory: tuple[Boundary, ...], nodes: tuple[Node, ...]
) -> str:
    needed = {item.cls for item in inventory}
    filled: set[str] = set()
    for node in nodes:
        if not node.scientific:
            continue
        if "TREATS" in node.atoms:
            filled.add("event")
        if node.atoms & {"FACT", "PROBABLE", "POSSIBLE"}:
            filled.add("factuality")
        if "SAME_PRED" in node.atoms:
            filled.add("identity")
    return "ACCEPT" if needed <= filled else "FAIL-OMISSION"


def decide_mapping(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> str:
    if not identity_context and any(item.cls == "identity" for item in inventory):
        return "FAIL-OMISSION"
    node_by_id = {node.node_id: node for node in nodes}
    supports: dict[str, frozenset[str]] = {}
    for item in inventory:
        candidates = inclusion_minimal_supports(nodes, item.atom)
        if not candidates:
            return "FAIL-OMISSION"
        if len(candidates) != 1:
            return "FAIL-AMBIGUOUS"
        supports[item.boundary_id] = candidates[0]
    by_class: dict[str, list[str]] = {}
    for item in inventory:
        by_class.setdefault(item.cls, []).append(item.boundary_id)
    classes = [cls for cls, ids in by_class.items() if ids]
    for index, left_cls in enumerate(classes):
        for right_cls in classes[index + 1 :]:
            left_support = supports[by_class[left_cls][0]]
            right_support = supports[by_class[right_cls][0]]
            if left_support == right_support:
                return "FAIL-COLLAPSE"
            left_atoms = close_atoms(node_by_id[nid] for nid in left_support)
            right_atoms = close_atoms(node_by_id[nid] for nid in right_support)
            if not sat_xor(left_atoms, right_atoms):
                return "FAIL-COLLAPSE"
    inventory_atoms = {item.atom for item in inventory}
    extra = {
        atom
        for node in nodes
        if node.scientific
        for atom in close_atoms((node,))
        if atom in SIGMA_ATOMS and atom not in inventory_atoms
    }
    if extra:
        return "FAIL-SPURIOUS-ATOM"
    return "ACCEPT"
