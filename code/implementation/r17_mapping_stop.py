"""Algorithm 1: source-inventory unique-support mapping stop.

The inventory is supplied by an independent compiler that does not read p.
This module only searches supports in p and emits a terminal token.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable


@dataclass(frozen=True)
class Boundary:
    boundary_id: str
    atom: str
    cls: str


@dataclass(frozen=True)
class Node:
    node_id: str
    atoms: frozenset[str]
    scientific: bool = True


def compile_atoms(nodes: Iterable[Node]) -> frozenset[str]:
    atoms: set[str] = set()
    for node in nodes:
        atoms.update(node.atoms)
    return frozenset(atoms)


def entails(nodes: Iterable[Node], atom: str) -> bool:
    return atom in compile_atoms(nodes)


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


def images_separable(left: frozenset[str], right: frozenset[str]) -> bool:
    return left != right


def decide_mapping(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> str:
    """Return one terminal token. Earlier failures win.

    Order: identity-NA, omission, ambiguous, collapse, extra atom, accept.
    """

    if not identity_context:
        if any(item.cls == "identity" for item in inventory):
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
            left_id = by_class[left_cls][0]
            right_id = by_class[right_cls][0]
            left_support = supports[left_id]
            right_support = supports[right_id]
            if left_support == right_support:
                return "FAIL-COLLAPSE"
            left_atoms = compile_atoms(node_by_id[nid] for nid in left_support)
            right_atoms = compile_atoms(node_by_id[nid] for nid in right_support)
            if not images_separable(left_atoms, right_atoms):
                return "FAIL-COLLAPSE"

    inventory_atoms = {item.atom for item in inventory}
    extra = {
        atom
        for node in nodes
        if node.scientific
        for atom in node.atoms
        if atom not in inventory_atoms
    }
    if extra:
        return "FAIL-SPURIOUS-ATOM"
    return "ACCEPT"
