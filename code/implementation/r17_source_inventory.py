"""Source-first inventory compiler for the r17 wide L3 sentence.

compile_inventory(s, I) does not take p. Every boundary carries a source span.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import re
from typing import Iterable


EXAMPLE5_SENTENCE = (
    "Healthcare professionals need to consider antithrombotic and "
    "antihypertensive therapies for all stroke patients."
)
EXAMPLE6_SENTENCE = (
    "we could not rule out oral antidiabetic agents as a cause of liver disease"
)
EXAMPLE2_SENTENCE = (
    "CC1069, but not the parent drug thalidomide, inhibited in vitro "
    "production of TNF-alpha."
)

SIGMA_ATOMS = frozenset(
    {
        "TREATS",
        "CAUSES",
        "INHIBITS",
        "AFFECTS",
        "ASSOCIATED_WITH",
        "PROBABLE",
        "FACT",
        "POSSIBLE",
        "COUNTERFACT",
        "CONDITIONAL",
        "NEG",
        "HAS_AGENT",
        "HAS_THEME",
        "SAME_PRED",
    }
)
EVENT_ATOMS = frozenset(
    {"TREATS", "CAUSES", "INHIBITS", "AFFECTS", "ASSOCIATED_WITH"}
)
FACTUALITY_ATOMS = frozenset({"FACT", "PROBABLE", "POSSIBLE", "COUNTERFACT"})
ARGUMENT_ATOMS = frozenset({"HAS_AGENT", "HAS_THEME"})


@dataclass(frozen=True)
class Boundary:
    boundary_id: str
    atom: str
    cls: str
    span: tuple[int, int] = (0, 0)
    text: str = ""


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


def _add(
    bounds: list[Boundary],
    boundary_id: str,
    atom: str,
    cls: str,
    start: int,
    end: int,
    source: str,
) -> None:
    if start < 0 or end <= start or end > len(source):
        raise ValueError(f"span out of source: {(start, end)}")
    bounds.append(
        Boundary(boundary_id, atom, cls, (start, end), source[start:end])
    )


def _search(pattern: str, source: str) -> re.Match[str] | None:
    return re.search(pattern, source, flags=re.IGNORECASE)


def compile_inventory(
    source: str, identity_context: str | None
) -> tuple[Boundary, ...]:
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    bounds: list[Boundary] = []

    treats = _search(r"therap(?:y|ies|eutic)", source)
    disease = _search(r"stroke|cerebrovascular", source)
    if treats is not None and disease is not None:
        _add(bounds, "b_event", "TREATS", "event", treats.start(), treats.end(), source)
        theme = _search(r"stroke(?: patients)?|cerebrovascular accident", source)
        if theme is not None:
            _add(
                bounds,
                "b_theme",
                "HAS_THEME",
                "argument",
                theme.start(),
                theme.end(),
                source,
            )
        agent = _search(
            r"antithrombotic and antihypertensive|antihypertensive", source
        )
        if agent is not None:
            _add(
                bounds,
                "b_agent",
                "HAS_AGENT",
                "argument",
                agent.start(),
                agent.end(),
                source,
            )

    causes = _search(r"as a cause of|causes\b", source)
    if causes is not None:
        _add(bounds, "b_event", "CAUSES", "event", causes.start(), causes.end(), source)
        theme = _search(r"liver disease|liver diseases", source)
        if theme is not None:
            _add(
                bounds,
                "b_theme",
                "HAS_THEME",
                "argument",
                theme.start(),
                theme.end(),
                source,
            )
        agent = _search(r"antidiabetic agents|antidiabetics", source)
        if agent is not None:
            _add(
                bounds,
                "b_agent",
                "HAS_AGENT",
                "argument",
                agent.start(),
                agent.end(),
                source,
            )

    inhibits = _search(r"inhibit(?:s|ed|ing)?", source)
    if inhibits is not None and treats is None and causes is None:
        _add(
            bounds,
            "b_event",
            "INHIBITS",
            "event",
            inhibits.start(),
            inhibits.end(),
            source,
        )

    affects = _search(r"\beffect of\b|\baffects\b", source)
    if affects is not None and treats is None and causes is None and inhibits is None:
        _add(
            bounds,
            "b_event",
            "AFFECTS",
            "event",
            affects.start(),
            affects.end(),
            source,
        )

    associated = _search(r"associated with", source)
    if associated is not None and not any(item.cls == "event" for item in bounds):
        _add(
            bounds,
            "b_event",
            "ASSOCIATED_WITH",
            "event",
            associated.start(),
            associated.end(),
            source,
        )

    probable = _search(r"need to consider", source)
    if probable is not None:
        _add(
            bounds,
            "b_fact",
            "PROBABLE",
            "factuality",
            probable.start(),
            probable.end(),
            source,
        )

    counter = _search(
        r"could not rule out|cannot rule out|could not be ruled out", source
    )
    if counter is not None:
        _add(
            bounds,
            "b_fact",
            "COUNTERFACT",
            "factuality",
            counter.start(),
            counter.end(),
            source,
        )

    possible = _search(r"\bmay\b|\bmight\b|\bpossible\b", source)
    if possible is not None and probable is None and counter is None:
        _add(
            bounds,
            "b_fact",
            "POSSIBLE",
            "factuality",
            possible.start(),
            possible.end(),
            source,
        )

    condition = _search(r"\bunless\b|\bif and only if\b", source)
    if condition is not None:
        _add(
            bounds,
            "b_cond",
            "CONDITIONAL",
            "condition",
            condition.start(),
            condition.end(),
            source,
        )

    if identity_context:
        # Identity is a function of I, not of a source cue. Span (0, 0) marks
        # that the boundary is not a substring of s.
        bounds.append(Boundary("b_id", "SAME_PRED", "identity", (0, 0), ""))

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
        if node.atoms & EVENT_ATOMS:
            filled.add("event")
            # An extracted predication is treated as having argument slots.
            filled.add("argument")
        if node.atoms & FACTUALITY_ATOMS:
            filled.add("factuality")
        if node.atoms & ARGUMENT_ATOMS:
            filled.add("argument")
        if "NEG" in node.atoms:
            filled.add("polarity")
        if "CONDITIONAL" in node.atoms:
            filled.add("condition")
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
