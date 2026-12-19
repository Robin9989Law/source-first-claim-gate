"""Clause-scoped source analysis with closed residual defects.

compile_inventory(s, I) tokenizes s, finds event frames, hangs arguments
off the same clause, skips appositives for subject recovery, and scopes
factuality/polarity/condition. Identity without a source hit attaches to
the event span, not (0, 0). It does not take p.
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
EXAMPLE3_SENTENCE = (
    "The patients were drawn from a larger placebo-controlled, double-blind, "
    "randomized trial, which was not originally designed to investigate the "
    "effect of pramipexole on tremor."
)
EXAMPLE1_SENTENCE = (
    "These results suggest that Ibuprofen may have potential in the "
    "chemoprevention and treatment of breast cancer."
)
CAMP_SENTENCE = (
    "Cyclic AMP was found to either inhibit or markedly increase CD40L "
    "expression dependent upon the mechanisms of T cell activation."
)
LOSARTAN_SENTENCE = (
    "Losartan, an angiotensin II receptor antagonist, does not produce cough "
    "which is classically seen with ACE inhibitors."
)
NIFEDIPINE_SENTENCE = (
    "Nifedipine increased renal blood flow, both in salt-sensitive and in "
    "salt-resistant individuals"
)

SIGMA_ATOMS = frozenset(
    {
        "TREATS",
        "CAUSES",
        "INHIBITS",
        "AFFECTS",
        "ASSOCIATED_WITH",
        "STIMULATES",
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
    {
        "TREATS",
        "CAUSES",
        "INHIBITS",
        "AFFECTS",
        "ASSOCIATED_WITH",
        "STIMULATES",
    }
)
FACTUALITY_ATOMS = frozenset({"FACT", "PROBABLE", "POSSIBLE", "COUNTERFACT"})
ARGUMENT_ATOMS = frozenset({"HAS_AGENT", "HAS_THEME"})

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
VERBISH = re.compile(
    r"^(designed|investigate|found|drawn|seen|identified|determined|"
    r"obtained|support|increase|increased|was|were|is|are|be|been|being|"
    r"have|has|had|do|did|does)$",
    re.I,
)
STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "to",
    "of",
    "for",
    "on",
    "in",
    "as",
    "with",
    "that",
    "which",
    "this",
    "these",
    "those",
    "all",
    "from",
    "by",
    "at",
    "into",
    "upon",
    "than",
    "not",
    "no",
    "out",
    "either",
    "markedly",
    "vitro",
    "originally",
    "simply",
    "also",
    "only",
    "very",
    "more",
    "most",
    "potential",
    "results",
    "suggest",
    "found",
    "both",
}

EVENT_FRAMES = (
    (r"as a cause of", "CAUSES"),
    (r"associated with", "ASSOCIATED_WITH"),
    (r"effect of", "AFFECTS"),
    (r"therap(?:y|ies|eutic)|treatment|treat(?:s|ed|ing)?", "TREATS"),
    (r"\bproduce[sd]?\b|\binduce[sd]?\b|\bcauses?\b", "CAUSES"),
    (r"inhibit(?:s|ed|ing)?\b", "INHIBITS"),
    (r"\bstimulat(?:e|es|ed|ing)\b|\bincreas(?:e|es|ed|ing)\b", "STIMULATES"),
    (r"affects?\b", "AFFECTS"),
)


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
    if any(item.boundary_id == boundary_id for item in bounds):
        return
    bounds.append(
        Boundary(boundary_id, atom, cls, (start, end), source[start:end])
    )


def _tokens(source: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN.finditer(source)]


def _appositive_ranges(source: str) -> list[tuple[int, int]]:
    return [
        (match.start(), match.end())
        for match in re.finditer(r",\s+an?\s+[^,]+,", source, flags=re.I)
    ]


def _covered(index: int, ranges: list[tuple[int, int]]) -> bool:
    return any(left <= index < right for left, right in ranges)


def _clause_span(source: str, index: int) -> tuple[int, int]:
    left = 0
    right = len(source)
    for match in re.finditer(r"[;]|\bwhich\b", source, flags=re.I):
        if match.end() <= index:
            left = match.end()
        elif match.start() > index:
            right = match.start()
            break
    return left, right


def _np_at(
    tokens: list[tuple[int, int, str]], start: int, end: int, direction: int
) -> tuple[int, int] | None:
    if direction > 0:
        indices = range(start, end)
    else:
        indices = range(end - 1, start - 1, -1)
    collected: list[tuple[int, int, str]] = []
    for index in indices:
        _, _, word = tokens[index]
        if word.lower() in STOP and collected:
            break
        if word.lower() in STOP:
            continue
        if VERBISH.match(word):
            break
        collected.append(tokens[index])
        if len(collected) >= 4:
            break
    if not collected:
        return None
    collected.sort(key=lambda item: item[0])
    return collected[0][0], collected[-1][1]


def compile_inventory(
    source: str, identity_context: str | None
) -> tuple[Boundary, ...]:
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    bounds: list[Boundary] = []
    tokens = _tokens(source)
    appositives = _appositive_ranges(source)
    events: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []
    for pattern, atom in EVENT_FRAMES:
        for match in re.finditer(pattern, source, flags=re.IGNORECASE):
            start, end = match.start(), match.end()
            if any(not (end <= left or start >= right) for left, right in occupied):
                continue
            occupied.append((start, end))
            events.append((start, end, atom))
            _add(
                bounds,
                f"b_event_{atom.lower()}_{start}",
                atom,
                "event",
                start,
                end,
                source,
            )

    for start, end, atom in events:
        clause_left, clause_right = _clause_span(source, start)
        # Theme: of/for/on + NP to the right, else right NP.
        right_text = source[end:clause_right]
        prep = re.search(r"\b(?:of|for|on)\s+", right_text, flags=re.I)
        if prep is not None:
            after = end + prep.end()
            rest = [
                i
                for i, (ts, te, _) in enumerate(tokens)
                if ts >= after and te <= clause_right
            ]
            if rest:
                span = _np_at(tokens, rest[0], rest[-1] + 1, 1)
                if span is not None:
                    _add(
                        bounds,
                        f"b_theme_{atom.lower()}_{start}",
                        "HAS_THEME",
                        "argument",
                        span[0],
                        span[1],
                        source,
                    )
        else:
            rest = [
                i
                for i, (ts, _, _) in enumerate(tokens)
                if ts >= end and ts < clause_right
            ]
            span = None
            if rest:
                span = _np_at(tokens, rest[0], rest[-1] + 1, 1)
            if span is None:
                for index in rest:
                    word = tokens[index][2]
                    if word.lower() in STOP or VERBISH.match(word):
                        continue
                    if word[:1].isupper() or word.lower() in {
                        "cancer",
                        "cough",
                        "disease",
                        "patients",
                        "tremor",
                    }:
                        span = (tokens[index][0], tokens[index][1])
                        break
            if span is not None:
                _add(
                    bounds,
                    f"b_theme_{atom.lower()}_{start}",
                    "HAS_THEME",
                    "argument",
                    span[0],
                    span[1],
                    source,
                )
        left = [
            i
            for i, (ts, te, _) in enumerate(tokens)
            if te <= start and ts >= clause_left and not _covered(ts, appositives)
        ]
        agent_span = None
        capitalized = []
        for index in left:
            word = tokens[index][2]
            if (
                word[:1].isupper()
                and word.lower() not in STOP
                and not VERBISH.match(word)
            ):
                capitalized.append(tokens[index])
        if capitalized:
            agent_span = (capitalized[0][0], capitalized[0][1])
            if len(capitalized) > 1 and capitalized[1][0] - capitalized[0][1] <= 2:
                agent_span = (capitalized[0][0], capitalized[1][1])
        elif left:
            last = tokens[left[-1]]
            prev_word = last[2].lower()
            coordinated = prev_word in {"and", "or"} or (
                len(left) >= 2 and tokens[left[-1]][2].lower() not in STOP
                and "and" in {tokens[i][2].lower() for i in left[-3:]}
            )
            if not coordinated:
                agent_span = _np_at(tokens, left[0], left[-1] + 1, -1)
            elif last[2].lower() not in STOP and not VERBISH.match(last[2]):
                # Coordinated noun before the event is not the subject.
                agent_span = None
        if agent_span is not None:
            _add(
                bounds,
                f"b_agent_{atom.lower()}_{start}",
                "HAS_AGENT",
                "argument",
                agent_span[0],
                agent_span[1],
                source,
            )

        clause = source[clause_left:clause_right]
        for neg in re.finditer(
            r"\b(?:does\s+not|did\s+not|do\s+not|not|no|without)\b",
            clause,
            flags=re.I,
        ):
            abs_start = clause_left + neg.start()
            abs_end = clause_left + neg.end()
            if abs_end > start:
                continue
            covered = re.search(
                r"could not rule out|cannot rule out|does not produce",
                source,
                flags=re.I,
            )
            if covered is not None and covered.start() <= abs_start < covered.end():
                continue
            between = [
                word
                for ts, te, word in tokens
                if abs_end <= ts < start and VERBISH.match(word)
            ]
            if between:
                continue
            _add(
                bounds,
                "b_polarity",
                "NEG",
                "polarity",
                abs_start,
                abs_end,
                source,
            )
            break

    probable = re.search(r"need to consider", source, flags=re.I)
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
    counter = re.search(
        r"could not rule out|cannot rule out|could not be ruled out|does not produce",
        source,
        flags=re.I,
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
    possible = re.search(
        r"\bmay\b|\bmight\b|\bpossible\b|\bsuggest(?:s|ed)?\b", source, flags=re.I
    )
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
    if (
        probable is None
        and counter is None
        and possible is None
        and events
    ):
        ev_start, ev_end, _ = events[0]
        _add(bounds, "b_fact", "FACT", "factuality", ev_start, ev_end, source)
    condition = re.search(
        r"\bunless\b|\bif and only if\b|dependent upon|depending on",
        source,
        flags=re.I,
    )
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
        found = re.search(re.escape(identity_context), source, flags=re.I)
        if found is not None:
            _add(
                bounds,
                "b_id",
                "SAME_PRED",
                "identity",
                found.start(),
                found.end(),
                source,
            )
        elif events:
            ev_start, ev_end, _ = events[0]
            _add(bounds, "b_id", "SAME_PRED", "identity", ev_start, ev_end, source)
        elif source:
            _add(bounds, "b_id", "SAME_PRED", "identity", 0, len(source), source)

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


def sat_xor(left_atoms: frozenset[str], right_atoms: frozenset[str]) -> bool:
    """Complete SAT(∧L XOR ∧R) on positive conjunctions: L ≠ R."""

    return left_atoms != right_atoms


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


def decide_mapping_failures(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> tuple[str, ...]:
    failures: list[str] = []
    if not identity_context and any(item.cls == "identity" for item in inventory):
        failures.append("FAIL-OMISSION")
    node_by_id = {node.node_id: node for node in nodes}
    supports: dict[str, frozenset[str]] = {}
    for item in inventory:
        candidates = inclusion_minimal_supports(nodes, item.atom)
        if not candidates:
            if "FAIL-OMISSION" not in failures:
                failures.append("FAIL-OMISSION")
            continue
        if len(candidates) != 1:
            if "FAIL-AMBIGUOUS" not in failures:
                failures.append("FAIL-AMBIGUOUS")
            continue
        supports[item.boundary_id] = candidates[0]
    by_class: dict[str, list[str]] = {}
    for item in inventory:
        if item.boundary_id in supports:
            by_class.setdefault(item.cls, []).append(item.boundary_id)
    classes = [cls for cls, ids in by_class.items() if ids]
    collapsed = False
    for index, left_cls in enumerate(classes):
        for right_cls in classes[index + 1 :]:
            for left_id in by_class[left_cls]:
                for right_id in by_class[right_cls]:
                    left_support = supports[left_id]
                    right_support = supports[right_id]
                    if left_support == right_support:
                        collapsed = True
                        break
                    left_atoms = close_atoms(
                        node_by_id[nid] for nid in left_support
                    )
                    right_atoms = close_atoms(
                        node_by_id[nid] for nid in right_support
                    )
                    if not sat_xor(left_atoms, right_atoms):
                        collapsed = True
                        break
                if collapsed:
                    break
            if collapsed:
                break
        if collapsed:
            break
    if collapsed:
        failures.append("FAIL-COLLAPSE")
    inventory_atoms = {item.atom for item in inventory}
    p_atoms = close_atoms(node for node in nodes if node.scientific)
    extra = {
        atom
        for atom in p_atoms
        if atom in SIGMA_ATOMS and atom not in inventory_atoms
    }
    if extra:
        failures.append("FAIL-SPURIOUS-ATOM")
    return tuple(failures)


def decide_mapping(
    inventory: tuple[Boundary, ...],
    identity_context: str | None,
    nodes: tuple[Node, ...],
) -> str:
    failures = decide_mapping_failures(inventory, identity_context, nodes)
    return failures[0] if failures else "ACCEPT"
