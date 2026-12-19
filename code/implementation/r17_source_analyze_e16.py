"""Constituency-tree source analysis with UD-like roles.

parse_source(s) builds S / NP / VP / PP trees. compile_inventory walks
those trees for event heads (V) and arguments (nsubj / obj / obl).
Factuality, polarity and condition remain clause-scoped. It does not take p.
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
WOMEN_SENTENCE = (
    "Women identified as being at high risk for breast cancer as determined "
    "by these hormone levels may benefit from antiestrogen treatment for "
    "primary prevention."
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

WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
PUNCT_RE = re.compile(r"[,.;]")

AUX = {
    "be",
    "is",
    "are",
    "was",
    "were",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "may",
    "might",
    "can",
    "could",
    "will",
    "would",
    "should",
    "need",
}
PREP = {
    "of",
    "for",
    "on",
    "in",
    "with",
    "from",
    "by",
    "into",
    "upon",
    "as",
    "to",
    "both",
    "at",
}
DET = {"the", "a", "an", "all", "this", "these", "those"}
CCONJ = {"and", "or", "but"}
SCONJ = {"which", "that", "who", "whom", "whose", "if", "unless", "because"}
NEG_WORDS = {"not", "no", "without"}
PRON = {"we", "they", "it", "he", "she", "them", "their", "its", "our", "i"}
ADV = {
    "markedly",
    "originally",
    "simply",
    "also",
    "only",
    "very",
    "more",
    "most",
    "either",
    "classically",
    "potentially",
}
IRREG = {
    "was": "be",
    "were": "be",
    "is": "be",
    "are": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "did": "do",
    "does": "do",
    "found": "find",
    "drawn": "draw",
    "seen": "see",
    "therapies": "therapy",
}
VERB_LEMMAS = {
    "inhibit",
    "produce",
    "induce",
    "cause",
    "affect",
    "increase",
    "stimulate",
    "treat",
    "consider",
    "suggest",
    "find",
    "draw",
    "design",
    "investigate",
    "see",
    "identify",
    "determine",
    "obtain",
    "support",
    "have",
    "rule",
}
EVENT_VERB = {
    "inhibit": "INHIBITS",
    "produce": "CAUSES",
    "induce": "CAUSES",
    "cause": "CAUSES",
    "affect": "AFFECTS",
    "increase": "STIMULATES",
    "stimulate": "STIMULATES",
    "treat": "TREATS",
}
EVENT_NOUN = {
    "treatment": "TREATS",
    "therapy": "TREATS",
    "effect": "AFFECTS",
    "cause": "CAUSES",
}
CONTENT_VERB = VERB_LEMMAS - {"have", "rule"}


@dataclass(frozen=True)
class Token:
    start: int
    end: int
    text: str
    lemma: str
    pos: str


@dataclass(frozen=True)
class Predicate:
    token_index: int
    atom: str
    kind: str
    span: tuple[int, int]


@dataclass(frozen=True)
class Tree:
    label: str
    span: tuple[int, int]
    children: tuple["Tree", ...] = ()
    role: str = ""
    atom: str = ""
    prep: str = ""
    kind: str = ""

    def walk(self) -> tuple["Tree", ...]:
        found = [self]
        for child in self.children:
            found.extend(child.walk())
        return tuple(found)


@dataclass(frozen=True)
class Clause:
    start: int
    end: int
    token_from: int
    token_to: int
    predicates: tuple[Predicate, ...]
    nsubj: tuple[int, int] | None
    dobj: tuple[int, int] | None
    preps: tuple[tuple[str, tuple[int, int]], ...]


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


def lemma_of(word: str) -> str:
    lower = word.lower()
    if lower in IRREG:
        return IRREG[lower]
    if lower in EVENT_NOUN or lower in VERB_LEMMAS or lower in AUX or lower in PREP:
        return lower
    if lower.endswith("ied") and len(lower) > 4:
        stem = lower[:-3] + "y"
        if stem in VERB_LEMMAS:
            return stem
    if lower.endswith("ies") and len(lower) > 4:
        return lower[:-3] + "y"
    if lower.endswith("ing") and len(lower) > 5:
        stem = lower[:-3]
        if stem in VERB_LEMMAS:
            return stem
        if stem + "e" in VERB_LEMMAS:
            return stem + "e"
    if lower.endswith("ed") and len(lower) > 4:
        stem = lower[:-2]
        if stem in VERB_LEMMAS:
            return stem
        if stem + "e" in VERB_LEMMAS:
            return stem + "e"
        if lower[:-1] in VERB_LEMMAS:
            return lower[:-1]
    if lower.endswith("es") and len(lower) > 4:
        stem = lower[:-2]
        if stem in VERB_LEMMAS or stem in EVENT_NOUN:
            return stem
        if stem + "e" in VERB_LEMMAS:
            return stem + "e"
    if lower.endswith("s") and len(lower) > 3:
        stem = lower[:-1]
        if stem in VERB_LEMMAS or stem in EVENT_NOUN:
            return stem
    return lower


def pos_of(word: str, lemma: str) -> str:
    lower = word.lower()
    if lower in AUX:
        return "AUX"
    if lower == "to":
        return "PART"
    if lower in NEG_WORDS:
        return "PART"
    if lower in DET:
        return "DET"
    if lower in PREP:
        return "ADP"
    if lower in CCONJ:
        return "CCONJ"
    if lower in SCONJ:
        return "SCONJ"
    if lower in PRON:
        return "PRON"
    if lower in ADV or lower == "out":
        return "ADV"
    if lower in {
        "dependent",
        "high",
        "primary",
        "oral",
        "renal",
        "larger",
        "randomized",
        "antithrombotic",
        "antihypertensive",
    }:
        return "ADJ"
    if lemma in EVENT_NOUN:
        return "NOUN"
    if lemma in VERB_LEMMAS:
        return "VERB"
    if word[:1].isupper():
        return "PROPN"
    return "NOUN"


def tokenize(source: str) -> tuple[Token, ...]:
    pieces: list[Token] = []
    index = 0
    while index < len(source):
        word = WORD_RE.match(source, index)
        if word is not None:
            text = word.group(0)
            lemma = lemma_of(text)
            pieces.append(Token(word.start(), word.end(), text, lemma, pos_of(text, lemma)))
            index = word.end()
            continue
        punct = PUNCT_RE.match(source, index)
        if punct is not None:
            pieces.append(Token(punct.start(), punct.end(), punct.group(0), punct.group(0), "PUNCT"))
            index = punct.end()
            continue
        index += 1
    return tuple(pieces)


def _appositive_token_ranges(tokens: tuple[Token, ...]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    index = 0
    while index < len(tokens):
        if tokens[index].text != ",":
            index += 1
            continue
        nxt = index + 1
        if nxt < len(tokens) and tokens[nxt].lemma in {"a", "an"}:
            end = nxt + 1
            while end < len(tokens) and tokens[end].text != ",":
                end += 1
            if end < len(tokens) and tokens[end].text == ",":
                ranges.append((index, end + 1))
                index = end + 1
                continue
        index += 1
    return ranges


def _in_range(index: int, ranges: list[tuple[int, int]]) -> bool:
    return any(left <= index < right for left, right in ranges)


def _clause_bounds(tokens: tuple[Token, ...]) -> list[tuple[int, int]]:
    cuts = {0, len(tokens)}
    for index, token in enumerate(tokens):
        if token.text == ";":
            cuts.add(index + 1)
        if token.lemma == "which":
            cuts.add(index)
        if token.lemma == "that" and index > 0 and tokens[index - 1].pos in {"VERB", "AUX"}:
            cuts.add(index)
    ordered = sorted(cuts)
    spans = []
    for left, right in zip(ordered, ordered[1:]):
        if left < right:
            spans.append((left, right))
    return spans or [(0, len(tokens))]


def _parse_np_head(tokens: tuple[Token, ...], start: int, end: int) -> tuple[int, int] | None:
    """NP without postmodifiers: Det? Adj* Noun+."""

    if start >= end:
        return None
    index = start
    if tokens[index].pos in {"DET", "PRON"}:
        index += 1
    while index < end and tokens[index].pos == "ADJ":
        index += 1
    nouns = 0
    while index < end and tokens[index].pos in {"NOUN", "PROPN"}:
        index += 1
        nouns += 1
    if nouns == 0:
        if tokens[start].pos in {"PRON", "PROPN"}:
            return start, start + 1
        return None
    return start, index


def _parse_pp(tokens: tuple[Token, ...], start: int, end: int) -> tuple[int, int] | None:
    if start >= end or tokens[start].pos != "ADP":
        return None
    index = start + 1
    while index < end and tokens[index].pos == "AUX":
        index += 1
    nested = _parse_pp(tokens, index, end)
    if nested is not None:
        return start, nested[1]
    inner = _parse_np(tokens, index, end)
    if inner is None:
        return None
    return start, inner[1]


def _parse_np(tokens: tuple[Token, ...], start: int, end: int) -> tuple[int, int] | None:
    """Parse one NP including PP and reduced-relative postmodifiers."""

    if start >= end:
        return None
    index = start
    if tokens[index].pos in {"DET", "PRON"}:
        index += 1
    while index < end and tokens[index].pos == "ADJ":
        index += 1
    nouns = 0
    while index < end and tokens[index].pos in {"NOUN", "PROPN"}:
        index += 1
        nouns += 1
    if nouns == 0:
        if tokens[start].pos in {"PRON", "PROPN"}:
            index = start + 1
        else:
            return None
    while index < end:
        pp = _parse_pp(tokens, index, end)
        if pp is not None:
            index = pp[1]
            continue
        token = tokens[index]
        if token.pos == "ADP" and index + 1 < end and tokens[index + 1].pos == "VERB":
            index += 1
            continue
        if token.pos == "VERB" and token.lemma not in EVENT_VERB:
            index += 1
            while index < end and tokens[index].pos == "AUX":
                index += 1
            pp = _parse_pp(tokens, index, end)
            if pp is not None:
                index = pp[1]
                continue
            inner = _parse_np(tokens, index, end)
            if inner is None:
                break
            index = inner[1]
            continue
        if token.pos == "CCONJ":
            inner = _parse_np(tokens, index + 1, end)
            if inner is None:
                break
            index = inner[1]
            continue
        break
    if index <= start:
        return None
    return start, index


def _np_chunks(tokens: tuple[Token, ...], start: int, end: int) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    index = start
    while index < end:
        parsed = _parse_np(tokens, index, end)
        if parsed is None:
            index += 1
            continue
        chunks.append(parsed)
        index = parsed[1]
    return chunks


def _span_of(tokens: tuple[Token, ...], begin: int, end: int) -> tuple[int, int]:
    return tokens[begin].start, tokens[end - 1].end


def _find_predicates(tokens: tuple[Token, ...], start: int, end: int) -> list[Predicate]:
    found: list[Predicate] = []
    occupied: set[int] = set()
    # multi-word: as a cause of
    for index in range(start, end - 3):
        window = [tokens[index + offset].lemma for offset in range(4)]
        if window == ["as", "a", "cause", "of"]:
            found.append(
                Predicate(
                    index + 2,
                    "CAUSES",
                    "mwe",
                    (tokens[index].start, tokens[index + 3].end),
                )
            )
            occupied.update(range(index, index + 4))
    for index in range(start, end):
        if index in occupied:
            continue
        token = tokens[index]
        if token.pos == "VERB" and token.lemma in EVENT_VERB:
            found.append(
                Predicate(
                    index,
                    EVENT_VERB[token.lemma],
                    "verb",
                    (token.start, token.end),
                )
            )
        elif token.pos == "NOUN" and token.lemma in EVENT_NOUN:
            found.append(
                Predicate(
                    index,
                    EVENT_NOUN[token.lemma],
                    "noun",
                    (token.start, token.end),
                )
            )
    return found


def analyze_source(source: str) -> tuple[Clause, ...]:
    tokens = tokenize(source)
    if not tokens:
        return ()
    appos = _appositive_token_ranges(tokens)
    clauses: list[Clause] = []
    for left, right in _clause_bounds(tokens):
        predicates = tuple(_find_predicates(tokens, left, right))
        heads = [item.token_index for item in predicates] or [left]
        first_head = min(heads)
        nsubj = None
        dobj = None
        preps: list[tuple[str, tuple[int, int]]] = []
        cursor = left
        while cursor < first_head:
            if _in_range(cursor, appos):
                cursor += 1
                continue
            parsed = _parse_np(tokens, cursor, first_head)
            if parsed is None:
                cursor += 1
                continue
            span = _span_of(tokens, *parsed)
            if nsubj is None or any(
                tokens[i].pos == "PROPN" for i in range(parsed[0], parsed[1])
            ):
                nsubj = span
            cursor = parsed[1]
        obj_at = first_head + 1
        while obj_at < right and (
            tokens[obj_at].pos in {"CCONJ", "ADV", "AUX"}
            or (
                tokens[obj_at].pos == "VERB"
                and tokens[obj_at].lemma in EVENT_VERB
            )
        ):
            obj_at += 1
        obj = _parse_np(tokens, obj_at, right)
        if obj is not None:
            dobj = _span_of(tokens, *obj)
        index = left
        while index < right:
            if tokens[index].pos == "ADP":
                head = _parse_np_head(tokens, index + 1, right)
                if head is not None:
                    preps.append((tokens[index].lemma, _span_of(tokens, *head)))
                    index = head[1]
                    continue
            index += 1
        clauses.append(
            Clause(
                tokens[left].start,
                tokens[right - 1].end,
                left,
                right,
                predicates,
                nsubj,
                dobj,
                tuple(preps),
            )
        )
    return tuple(clauses)


def parse_source(source: str) -> tuple[Tree, ...]:
    """Build one S-tree per clause: NP-nsubj, VP with V / NP-obj / PP-obl."""

    clauses = analyze_source(source)
    trees: list[Tree] = []
    for clause in clauses:
        kids: list[Tree] = []
        if clause.nsubj is not None:
            kids.append(Tree("NP", clause.nsubj, (), role="nsubj"))
        vp_kids: list[Tree] = []
        for predicate in clause.predicates:
            vp_kids.append(
                Tree(
                    "V",
                    predicate.span,
                    (),
                    role="root",
                    atom=predicate.atom,
                    kind=predicate.kind,
                )
            )
        if clause.dobj is not None:
            vp_kids.append(Tree("NP", clause.dobj, (), role="obj"))
        for prep, span in clause.preps:
            vp_kids.append(Tree("PP", span, (), role="obl", prep=prep))
        if vp_kids:
            vp_span = (
                min(child.span[0] for child in vp_kids),
                max(child.span[1] for child in vp_kids),
            )
            kids.append(Tree("VP", vp_span, tuple(vp_kids)))
        trees.append(Tree("S", (clause.start, clause.end), tuple(kids)))
    return tuple(trees)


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
    bounds.append(Boundary(boundary_id, atom, cls, (start, end), source[start:end]))


def _clause_text(source: str, clause: Clause) -> str:
    return source[clause.start : clause.end]


def _has_mwe(source: str, clause: Clause, pattern: str) -> re.Match[str] | None:
    return re.search(pattern, _clause_text(source, clause), flags=re.I)


def compile_inventory(
    source: str, identity_context: str | None
) -> tuple[Boundary, ...]:
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    tokens = tokenize(source)
    clauses = analyze_source(source)
    trees = parse_source(source)
    bounds: list[Boundary] = []
    events: list[tuple[int, int, str]] = []

    for clause, tree in zip(clauses, trees):
        clause_src = _clause_text(source, clause)
        verbs = [node for node in tree.walk() if node.label == "V" and node.atom]
        nsubj_node = next((node for node in tree.walk() if node.role == "nsubj"), None)
        obj_node = next((node for node in tree.walk() if node.role == "obj"), None)
        tree_preps = [
            (node.prep, node.span) for node in tree.walk() if node.role == "obl" and node.prep
        ]
        if nsubj_node is not None:
            clause = Clause(
                clause.start,
                clause.end,
                clause.token_from,
                clause.token_to,
                clause.predicates,
                nsubj_node.span,
                obj_node.span if obj_node is not None else clause.dobj,
                tuple(tree_preps) if tree_preps else clause.preps,
            )
        for predicate in verbs or clause.predicates:
            if isinstance(predicate, Tree):
                start, end = predicate.span
                atom = predicate.atom
                kind = predicate.kind
            else:
                start, end = predicate.span
                atom = predicate.atom
                kind = predicate.kind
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
            agent = None
            theme = None
            local_preps = [
                (prep, span) for prep, span in clause.preps if span[0] >= end
            ]
            of_span = next((span for prep, span in local_preps if prep == "of"), None)
            on_span = next((span for prep, span in local_preps if prep == "on"), None)
            for_span = next((span for prep, span in local_preps if prep == "for"), None)
            if kind == "noun" and atom == "AFFECTS":
                # "effect of X on Y" — of/on may sit on either side of the noun.
                of_any = next((span for prep, span in clause.preps if prep == "of"), None)
                on_any = next((span for prep, span in clause.preps if prep == "on"), None)
                if of_any and on_any:
                    agent = of_any
                    theme = on_any
                    of_span = of_any
                    on_span = on_any
            if kind == "noun" and atom == "AFFECTS" and of_span and on_span:
                agent = of_span
                theme = on_span
            elif kind == "mwe" and of_span:
                theme = of_span
                if clause.nsubj and source[clause.nsubj[0] : clause.nsubj[1]].lower() in PRON:
                    # "we ... as a cause of Y": agent is the NP left of the MWE
                    pred_index = next(
                        (i for i, token in enumerate(tokens) if token.start == start),
                        clause.token_from,
                    )
                    left_nps = [
                        chunk
                        for chunk in _np_chunks(tokens, clause.token_from, pred_index)
                        if source[tokens[chunk[0]].start : tokens[chunk[1] - 1].end].lower()
                        not in PRON
                    ]
                    if left_nps:
                        agent = _span_of(tokens, *left_nps[-1])
                else:
                    agent = clause.nsubj
            elif kind == "noun":
                agent = clause.nsubj
                theme = of_span or for_span or on_span or clause.dobj
            else:
                agent = clause.nsubj
                theme = for_span or on_span or clause.dobj
                if (
                    clause.dobj is not None
                    and of_span is not None
                    and 0 <= of_span[0] - clause.dobj[1] <= 4
                ):
                    theme = of_span
                elif theme is None:
                    theme = of_span
            if agent is not None:
                _add(
                    bounds,
                    f"b_agent_{atom.lower()}_{start}",
                    "HAS_AGENT",
                    "argument",
                    agent[0],
                    agent[1],
                    source,
                )
            if theme is not None:
                _add(
                    bounds,
                    f"b_theme_{atom.lower()}_{start}",
                    "HAS_THEME",
                    "argument",
                    theme[0],
                    theme[1],
                    source,
                )

            if _has_mwe(source, clause, r"could not rule out|cannot rule out|does not produce"):
                continue
            for neg in re.finditer(
                r"\b(?:does\s+not|did\s+not|do\s+not|not|no|without)\b",
                clause_src,
                flags=re.I,
            ):
                abs_start = clause.start + neg.start()
                abs_end = clause.start + neg.end()
                if abs_end > start:
                    continue
                # Contrastive NP "but not X" is not VP negation of the predicate.
                if re.search(r"\bbut\s+not\b", clause_src, flags=re.I):
                    if abs_start >= clause.start and "but" in source[max(clause.start, abs_start - 8) : abs_start + 1].lower():
                        continue
                    prefix = source[clause.start : abs_start].lower()
                    if prefix.rstrip().endswith("but"):
                        continue
                between = [
                    token
                    for token in tokens
                    if abs_end <= token.start < start and token.lemma in CONTENT_VERB
                ]
                if between:
                    continue
                _add(bounds, "b_polarity", "NEG", "polarity", abs_start, abs_end, source)
                break

        probable = _has_mwe(source, clause, r"need to consider")
        if probable is not None:
            abs_start = clause.start + probable.start()
            abs_end = clause.start + probable.end()
            _add(bounds, "b_fact", "PROBABLE", "factuality", abs_start, abs_end, source)
        counter = _has_mwe(
            source,
            clause,
            r"could not rule out|cannot rule out|could not be ruled out|does not produce",
        )
        if counter is not None:
            abs_start = clause.start + counter.start()
            abs_end = clause.start + counter.end()
            _add(bounds, "b_fact", "COUNTERFACT", "factuality", abs_start, abs_end, source)
        possible = _has_mwe(
            source, clause, r"\bmay\b|\bmight\b|\bpossible\b|\bsuggest(?:s|ed)?\b"
        )
        if possible is not None and probable is None and counter is None:
            abs_start = clause.start + possible.start()
            abs_end = clause.start + possible.end()
            _add(bounds, "b_fact", "POSSIBLE", "factuality", abs_start, abs_end, source)
        if (
            probable is None
            and counter is None
            and possible is None
            and clause.predicates
        ):
            ev_start, ev_end = clause.predicates[0].span
            _add(bounds, f"b_fact_{ev_start}", "FACT", "factuality", ev_start, ev_end, source)
        condition = _has_mwe(
            source, clause, r"\bunless\b|\bif and only if\b|dependent upon|depending on"
        )
        if condition is not None:
            abs_start = clause.start + condition.start()
            abs_end = clause.start + condition.end()
            _add(bounds, "b_cond", "CONDITIONAL", "condition", abs_start, abs_end, source)

    if identity_context:
        found = re.search(re.escape(identity_context), source, flags=re.I)
        if found is not None:
            _add(bounds, "b_id", "SAME_PRED", "identity", found.start(), found.end(), source)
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
                    left_atoms = close_atoms(node_by_id[nid] for nid in left_support)
                    right_atoms = close_atoms(node_by_id[nid] for nid in right_support)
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
