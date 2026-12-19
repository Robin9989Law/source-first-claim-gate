"""General English dependency-based v2 source inventory compiler for PLOS ONE Route A.

Uses pinned spaCy (`en_core_web_sm`) dependency parsing and POS/morphology rules
(pure CPU) to map single scientific/biomedical sentences strictly onto the locked
13 active single-sentence atoms (`ACTIVE_SINGLE_SENTENCE_ATOMS`).

Preserves `r17_source_analyze_e16.compile_inventory` untouched for legacy ablation.
Zero-leakage invariant: optional `ast` argument is never read.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

try:
    from implementation.r17_source_analyze_e16 import (
        SIGMA_ATOMS,
        Boundary,
    )
except ImportError:  # pragma: no cover
    from r17_source_analyze_e16 import (
        SIGMA_ATOMS,
        Boundary,
    )

INACTIVE_SINGLE_SENTENCE_ATOMS: frozenset[str] = frozenset(
    {"ASSOCIATED_WITH", "SAME_PRED"}
)
ACTIVE_SINGLE_SENTENCE_ATOMS: frozenset[str] = (
    SIGMA_ATOMS - INACTIVE_SINGLE_SENTENCE_ATOMS
)
MAX_BOUNDARIES: int = 8

# ---------------------------------------------------------------------------
# Clean General English Event & Modality Mappings (strictly 13 active atoms)
# ---------------------------------------------------------------------------

EVENT_VERB_LEMMAS: dict[str, str] = {
    # TREATS
    "treat": "TREATS",
    "cure": "TREATS",
    "heal": "TREATS",
    "alleviate": "TREATS",
    "ameliorate": "TREATS",
    "relieve": "TREATS",
    "mitigate": "TREATS",
    "manage": "TREATS",
    "pretreat": "TREATS",
    "rehabilitate": "TREATS",
    "medicate": "TREATS",
    "immunize": "TREATS",
    "vaccinate": "TREATS",
    "palliate": "TREATS",
    "help": "TREATS",
    "remedy": "TREATS",
    # CAUSES
    "cause": "CAUSES",
    "induce": "CAUSES",
    "produce": "CAUSES",
    "trigger": "CAUSES",
    "generate": "CAUSES",
    "elicit": "CAUSES",
    "provoke": "CAUSES",
    "yield": "CAUSES",
    "drive": "CAUSES",
    "evoke": "CAUSES",
    "precipitate": "CAUSES",
    "engender": "CAUSES",
    # INHIBITS
    "inhibit": "INHIBITS",
    "suppress": "INHIBITS",
    "block": "INHIBITS",
    "reduce": "INHIBITS",
    "decrease": "INHIBITS",
    "diminish": "INHIBITS",
    "attenuate": "INHIBITS",
    "lower": "INHIBITS",
    "lessen": "INHIBITS",
    "repress": "INHIBITS",
    "downregulate": "INHIBITS",
    "abolish": "INHIBITS",
    "eliminate": "INHIBITS",
    "prevent": "INHIBITS",
    "restrict": "INHIBITS",
    "limit": "INHIBITS",
    "impair": "INHIBITS",
    "halt": "INHIBITS",
    "arrest": "INHIBITS",
    "antagonize": "INHIBITS",
    "counteract": "INHIBITS",
    "weaken": "INHIBITS",
    "abrogate": "INHIBITS",
    "dampen": "INHIBITS",
    "curb": "INHIBITS",
    "slow": "INHIBITS",
    # STIMULATES
    "stimulate": "STIMULATES",
    "increase": "STIMULATES",
    "enhance": "STIMULATES",
    "promote": "STIMULATES",
    "activate": "STIMULATES",
    "elevate": "STIMULATES",
    "upregulate": "STIMULATES",
    "boost": "STIMULATES",
    "strengthen": "STIMULATES",
    "augment": "STIMULATES",
    "amplify": "STIMULATES",
    "potentiate": "STIMULATES",
    "facilitate": "STIMULATES",
    "accelerate": "STIMULATES",
    "improve": "STIMULATES",
    "raise": "STIMULATES",
    "exacerbate": "STIMULATES",
    "aggravate": "STIMULATES",
    "worsen": "STIMULATES",
    "heighten": "STIMULATES",
    "prolong": "STIMULATES",
    # AFFECTS
    "affect": "AFFECTS",
    "influence": "AFFECTS",
    "modulate": "AFFECTS",
    "alter": "AFFECTS",
    "modify": "AFFECTS",
    "regulate": "AFFECTS",
    "impact": "AFFECTS",
    "mediate": "AFFECTS",
    "govern": "AFFECTS",
    "control": "AFFECTS",
    "shape": "AFFECTS",
}

EVENT_NOUN_LEMMAS: dict[str, str] = {
    # TREATS
    "treatment": "TREATS",
    "therapy": "TREATS",
    "chemoprevention": "TREATS",
    "prophylaxis": "TREATS",
    "remedy": "TREATS",
    "cure": "TREATS",
    "medication": "TREATS",
    "immunotherapy": "TREATS",
    "chemotherapy": "TREATS",
    "radiotherapy": "TREATS",
    "pharmacotherapy": "TREATS",
    # CAUSES
    "cause": "CAUSES",
    "induction": "CAUSES",
    "production": "CAUSES",
    "generation": "CAUSES",
    "trigger": "CAUSES",
    "etiology": "CAUSES",
    "pathogenesis": "CAUSES",
    # INHIBITS
    "inhibition": "INHIBITS",
    "inhibitor": "INHIBITS",
    "suppression": "INHIBITS",
    "reduction": "INHIBITS",
    "decrease": "INHIBITS",
    "diminution": "INHIBITS",
    "blockade": "INHIBITS",
    "antagonist": "INHIBITS",
    "prevention": "INHIBITS",
    "attenuation": "INHIBITS",
    "downregulation": "INHIBITS",
    "impairment": "INHIBITS",
    # STIMULATES
    "stimulation": "STIMULATES",
    "increase": "STIMULATES",
    "elevation": "STIMULATES",
    "enhancement": "STIMULATES",
    "activation": "STIMULATES",
    "upregulation": "STIMULATES",
    "improvement": "STIMULATES",
    "promotion": "STIMULATES",
    "exacerbation": "STIMULATES",
    "amplification": "STIMULATES",
    "potentiation": "STIMULATES",
    # AFFECTS
    "effect": "AFFECTS",
    "influence": "AFFECTS",
    "impact": "AFFECTS",
    "modulation": "AFFECTS",
    "regulation": "AFFECTS",
    "alteration": "AFFECTS",
}

PHRASAL_EVENT_VERBS: dict[tuple[str, str], str] = {
    ("lead", "to"): "CAUSES",
    ("result", "in"): "CAUSES",
    ("contribute", "to"): "CAUSES",
    ("protect", "against"): "INHIBITS",
    ("protect", "from"): "INHIBITS",
    ("benefit", "from"): "TREATS",
}

REPORTING_VERBS: frozenset[str] = frozenset(
    {
        "show",
        "demonstrate",
        "indicate",
        "suggest",
        "find",
        "report",
        "describe",
        "assess",
        "evaluate",
        "investigate",
        "explore",
        "examine",
        "study",
        "analyze",
        "analyse",
        "test",
        "measure",
        "observe",
        "note",
        "propose",
        "present",
        "conclude",
        "reveal",
        "confirm",
        "state",
        "claim",
        "argue",
        "believe",
        "think",
        "know",
        "aim",
        "focus",
        "determine",
        "identify",
        "see",
        "check",
        "verify",
    }
)

LIGHT_SUPPORT_VERBS: frozenset[str] = frozenset(
    {"have", "exert", "provide", "produce", "induce", "cause", "show", "demonstrate"}
)

NEG_IMPLICATIVE_LEMMAS: frozenset[str] = frozenset(
    {"fail", "lack", "unable", "refuse", "neglect", "omit"}
)

PROBABLE_AUX_OR_ADV: frozenset[str] = frozenset(
    {"must", "should", "ought", "probably", "probable", "probability", "likely", "likelihood"}
)

POSSIBLE_WORDS: frozenset[str] = frozenset(
    {
        "may",
        "might",
        "can",
        "could",
        "would",
        "possible",
        "possibly",
        "possibility",
        "potential",
        "potentially",
        "plausible",
        "plausibly",
        "plausibility",
        "seem",
        "appear",
        "alleged",
        "allege",
        "unclear",
        "uncertain",
        "uncertainty",
        "hypothesize",
        "hypothesis",
        "speculate",
        "speculation",
    }
)

CONDITIONAL_MARKS: frozenset[str] = frozenset({"if", "unless", "provided", "assuming"})

FIRST_PERSON_META_PRONS: frozenset[str] = frozenset({"we", "i", "us", "our", "ours"})
REF_THIRD_PRONS: frozenset[str] = frozenset({"it", "its", "they", "their", "them"})
QUANTIFIER_TRIM_WORDS: frozenset[str] = frozenset({"no", "neither", "nor", "most"})

SECTION_PREFIX_RE = re.compile(
    r"^(?:CONCLUSIONS|OBJECTIVE|OBJECTIVES|RESULTS|METHODS|BACKGROUND|"
    r"INTRODUCTION|PURPOSE|FINDINGS|DESIGN|SETTING|PARTICIPANTS)\s*:\s+"
)

MULTI_CONDITIONAL_RE = re.compile(
    r"\b(?:if\s+and\s+only\s+if|dependent\s+upon|depending\s+on|"
    r"as\s+long\s+as|on\s+condition\s+that|provided\s+that)\b",
    re.IGNORECASE,
)

COUNTERFACT_PHRASE_RE = re.compile(
    r"\b(?:could\s+not\s+rule\s+out|cannot\s+rule\s+out|could\s+not\s+be\s+ruled\s+out)\b",
    re.IGNORECASE,
)

_NLP_SINGLETON: Any = None


def _get_nlp() -> Any:
    """Lazy-load and cache pinned spaCy `en_core_web_sm` pipeline; never degrade silently."""
    global _NLP_SINGLETON
    if _NLP_SINGLETON is not None:
        return _NLP_SINGLETON
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "HOLD: spaCy (spacy==3.8.21) is required for compile_inventory_v2. "
            "Install dependencies from requirements-local.txt or requirements-colab.txt."
        ) from exc
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
    except Exception as exc:
        raise RuntimeError(
            "HOLD: Failed to load spaCy model 'en_core_web_sm'. "
            "Install the pinned en_core_web_sm==3.8.0 wheel from requirements."
        ) from exc
    _NLP_SINGLETON = nlp
    return _NLP_SINGLETON


@dataclass
class _ClauseMods:
    neg: tuple[int, int] | None = None
    conditional: tuple[int, int] | None = None
    counterfact: tuple[int, int] | None = None
    probable: tuple[int, int] | None = None
    possible: tuple[int, int] | None = None

    def has_non_fact(self) -> bool:
        return any(
            x is not None
            for x in (self.neg, self.conditional, self.counterfact, self.probable, self.possible)
        )


@dataclass
class _EventCandidate:
    atom: str
    kind: str  # "verb" | "noun"
    span: tuple[int, int]
    tok_idx: int
    root_clause_idx: int
    agent: tuple[int, int] | None
    theme: tuple[int, int] | None
    mods: _ClauseMods


def _tok_span(tok: Any, offset: int) -> tuple[int, int]:
    return (tok.idx + offset, tok.idx + len(tok.text) + offset)


def _normalize_verb_lemma(tok: Any) -> str:
    lem = tok.lemma_.lower()
    if lem in EVENT_VERB_LEMMAS or lem in REPORTING_VERBS or lem in NEG_IMPLICATIVE_LEMMAS:
        return lem
    # Handle occasional English stemmer trailing-'e' artifact (e.g. "pretreate" -> "pretreat", "suppresse" -> "suppress").
    if lem.endswith("e") and len(lem) > 3 and lem[:-1] in EVENT_VERB_LEMMAS:
        return lem[:-1]
    low = tok.text.lower()
    if low in EVENT_VERB_LEMMAS:
        return low
    if low.endswith("es") and len(low) > 4 and low[:-2] in EVENT_VERB_LEMMAS:
        return low[:-2]
    if low.endswith("s") and len(low) > 3 and low[:-1] in EVENT_VERB_LEMMAS:
        return low[:-1]
    return lem


def _normalize_noun_lemma(tok: Any) -> str:
    lem = tok.lemma_.lower()
    if lem in EVENT_NOUN_LEMMAS:
        return lem
    low = tok.text.lower()
    if low in EVENT_NOUN_LEMMAS:
        return low
    return lem


def _is_misparsed_finite_event_verb(tok: Any, doc: Any) -> bool:
    """Rescue finite 3sg event verbs (e.g. 'lowers', 'protects', 'suppresses') mis-tagged as NNS."""
    if tok.tag_ != "NNS" or tok.pos_ != "NOUN":
        return False
    lem = _normalize_verb_lemma(tok)
    is_event_or_phrasal = (lem in EVENT_VERB_LEMMAS and lem not in EVENT_NOUN_LEMMAS) or any(
        k[0] == lem for k in PHRASAL_EVENT_VERBS
    )
    if not is_event_or_phrasal:
        return False
    # Case A: tagged ROOT with nsubj ("Vitamin D protects against...")
    if tok.dep_ == "ROOT" and any(c.dep_ == "nsubj" and c.i < tok.i for c in tok.children):
        return True
    # Case B: before VBG+NOUN ("Metformin lowers fasting glucose")
    has_left_subj = any(c.dep_ in {"compound", "nsubj"} and c.i < tok.i for c in tok.children)
    if tok.dep_ in {"nsubj", "ROOT"} and (has_left_subj or tok.i > 0):
        next_tok = doc[tok.i + 1] if tok.i + 1 < len(doc) else None
        if next_tok is not None and next_tok.tag_ == "VBG":
            return True
    # Case C: sentence-initial gerund subject garden-path ("Blocking VEGF signaling suppresses...")
    if tok.i >= 2 and doc[0].tag_ == "VBG" and doc[0].dep_ == "ROOT":
        return True
    return False


def _bracket_pairs(source: str) -> tuple[dict[int, int], dict[int, int]]:
    """Compute matched () and [] character index maps across `source`."""
    open_to_close: dict[int, int] = {}
    close_to_open: dict[int, int] = {}
    stacks: dict[str, list[int]] = {"(": [], "[": []}
    match_open = {")": "(", "]": "["}
    for i, ch in enumerate(source):
        if ch in stacks:
            stacks[ch].append(i)
        elif ch in match_open:
            st = stacks[match_open[ch]]
            if st:
                op = st.pop()
                open_to_close[op] = i
                close_to_open[i] = op
    return open_to_close, close_to_open


def _has_balanced_brackets(text: str) -> bool:
    stacks: list[str] = []
    pair = {")": "(", "]": "["}
    for ch in text:
        if ch in ("(", "["):
            stacks.append(ch)
        elif ch in pair:
            if not stacks or stacks[-1] != pair[ch]:
                return False
            stacks.pop()
    return not stacks


def _sanitize_span(
    source: str,
    start: int,
    end: int,
    open_to_close: dict[int, int],
    close_to_open: dict[int, int],
) -> tuple[int, int] | None:
    s = max(0, start)
    e = min(len(source), end)
    while s < e and (source[s].isspace() or source[s] in ",.;:?!"):
        s += 1
    while e > s and (source[e - 1].isspace() or source[e - 1] in ",.;:?!"):
        e -= 1
    if s >= e:
        return None

    # Expand across matched closing/opening brackets if an internal opener/closer is cut.
    changed = True
    while changed:
        changed = False
        sub = source[s:e]
        if _has_balanced_brackets(sub):
            break
        # Check unmatched openers inside [s, e)
        stack: list[tuple[str, int]] = []
        unmatched_close: int | None = None
        for idx in range(s, e):
            ch = source[idx]
            if ch in ("(", "["):
                stack.append((ch, idx))
            elif ch in (")", "]"):
                want = "(" if ch == ")" else "["
                if stack and stack[-1][0] == want:
                    stack.pop()
                else:
                    unmatched_close = idx
                    break
        if stack:
            _, op_idx = stack[0]
            if op_idx in open_to_close and open_to_close[op_idx] + 1 > e:
                e = open_to_close[op_idx] + 1
                changed = True
        elif unmatched_close is not None and unmatched_close in close_to_open:
            op_idx = close_to_open[unmatched_close]
            if op_idx < s:
                s = op_idx
                changed = True

    while s < e and source[s].isspace():
        s += 1
    while e > s and source[e - 1].isspace():
        e -= 1
    if s >= e or not _has_balanced_brackets(source[s:e]):
        return None
    return (s, e)


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _is_dummy_expletive_it(tok: Any) -> bool:
    if tok.lemma_.lower() != "it":
        return False
    head = tok.head
    if head.lemma_.lower() in {"be", "seem", "appear"}:
        return any(c.dep_ in {"ccomp", "xcomp"} for c in head.children)
    return False


def _is_valid_arg_tokens(tokens: list[Any], *, is_csubj: bool = False) -> bool:
    if not tokens:
        return False
    if is_csubj:
        return any(t.pos_ in {"NOUN", "PROPN", "VERB"} for t in tokens)
    if len(tokens) == 1:
        t = tokens[0]
        if t.dep_ == "expl":
            return False
        if t.pos_ == "PRON":
            low = t.lemma_.lower()
            if low in FIRST_PERSON_META_PRONS or _is_dummy_expletive_it(t):
                return False
            return low in REF_THIRD_PRONS
        return t.pos_ in {"NOUN", "PROPN", "NUM"}

    # Multi-token span: must contain at least one nominal/numeral head, not just function words.
    has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM"} for t in tokens)
    if not has_nominal:
        return False
    # Reject bare reporting frames like "This report" / "The present study" only when caller flagged,
    # and reject spans that are purely expletive clauses.
    if tokens[0].dep_ == "expl":
        return False
    return True


def _collect_np_tokens(
    head: Any,
    doc: Any,
    *,
    forbidden_idx: int | None = None,
    allow_prep: bool = True,
) -> list[Any]:
    """Collect NP constituent tokens from dependency subtree without crossing clause boundaries."""
    if head.pos_ == "PRON":
        return [head]

    if head.pos_ == "VERB" and head.dep_ in {"csubj", "csubjpass"}:
        out = [
            t
            for t in head.subtree
            if t.i < head.head.i and t.pos_ != "PUNCT" and t.i != forbidden_idx
        ]
        return sorted(out, key=lambda t: t.i)

    included: set[int] = {head.i}
    stack: list[Any] = [head]
    while stack:
        cur = stack.pop()
        for child in cur.children:
            if child.i == forbidden_idx:
                continue
            dep = child.dep_
            if dep in {"relcl", "acl", "advcl", "ccomp", "xcomp", "parataxis"}:
                continue
            if dep == "prep":
                if not allow_prep:
                    continue
                # Stop at external temporal/instrumental/clause-level prepositions attached to verbs.
                if child.lemma_.lower() in {"before", "after", "since", "until", "without", "via"}:
                    continue
                if cur == head and child.lemma_.lower() in {"by", "for"} and head.head.pos_ == "VERB":
                    # Avoid absorbing verb-level "by 36%" / "for 30 min" misattached to dobj.
                    pobj = next((gc for gc in child.children if gc.dep_ == "pobj"), None)
                    if pobj is not None and any(t.pos_ == "NUM" or t.like_num for t in pobj.subtree):
                        continue
            if dep == "cc":
                # Keep coordinator only if its sibling conjunct will also be kept.
                if child.lemma_.lower() == "but":
                    continue
                if not any(
                    sib.dep_ == "conj" and sib.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"}
                    for sib in cur.children
                ):
                    continue
                if child.text.lower() == "as":
                    continue
            if dep == "conj":
                # Exclude negated contrastive conjuncts (", but not ibuprofen") and verb conjuncts.
                if child.pos_ == "VERB":
                    continue
                if any(gc.dep_ == "neg" or gc.lemma_.lower() == "not" for gc in child.children):
                    continue
                if any(
                    sib.dep_ == "cc" and sib.lemma_.lower() == "but" and sib.i < child.i
                    for sib in cur.children
                ):
                    continue
                if any(
                    sib.dep_ == "cc" and sib.text.lower() == "as" and sib.i < child.i
                    for sib in cur.children
                ):
                    continue
            if dep == "appos":
                # Include parenthetical appositives like "(SSIs)" or "(BTX-A)" or "(GABA)",
                # but exclude trailing comma appositives like ", PASCAL VOC".
                left_tok = doc[child.i - 1] if child.i > 0 else None
                if left_tok is not None and left_tok.text == ",":
                    continue
                has_paren = any(t.text in {"(", "["} for t in cur.children) or (
                    left_tok is not None and left_tok.text in {"(", "["}
                )
                if not has_paren and child.pos_ not in {"PROPN", "NOUN", "NUM"}:
                    continue
            if dep == "punct" and child.text in {",", ";", ".", ":"}:
                # Keep internal comma/punct only inside parentheticals or noun lists.
                if cur == head and child.i > head.i and not any(
                    gc.dep_ == "conj" and gc.i > child.i for gc in cur.children
                ):
                    continue
            included.add(child.i)
            stack.append(child)

    # Ensure contiguous span doesn't leave holes or cross into forbidden_idx.
    toks = [doc[i] for i in sorted(included)]
    while toks and (
        toks[0].lemma_.lower() in QUANTIFIER_TRIM_WORDS
        or toks[0].pos_ in {"PUNCT", "CCONJ", "SCONJ", "ADV"}
    ):
        if toks[0].text in {"(", "["}:
            break
        toks.pop(0)
    while toks and toks[-1].pos_ in {"PUNCT", "CCONJ"} and toks[-1].text not in {")", "]"}:
        toks.pop()
    return toks


def _extract_np_span(
    head: Any,
    doc: Any,
    source: str,
    offset: int,
    open_to_close: dict[int, int],
    close_to_open: dict[int, int],
    *,
    forbidden_span: tuple[int, int] | None = None,
    forbidden_idx: int | None = None,
    allow_prep: bool = True,
) -> tuple[int, int] | None:
    is_csubj = head.pos_ == "VERB" and head.dep_ in {"csubj", "csubjpass"}
    toks = _collect_np_tokens(head, doc, forbidden_idx=forbidden_idx, allow_prep=allow_prep)
    if not _is_valid_arg_tokens(toks, is_csubj=is_csubj):
        return None
    raw_s = toks[0].idx + offset
    raw_e = toks[-1].idx + len(toks[-1].text) + offset
    span = _sanitize_span(source, raw_s, raw_e, open_to_close, close_to_open)
    if span is None:
        return None
    if forbidden_span is not None and _spans_overlap(span, forbidden_span):
        return None
    return span


def _resolve_antecedent_np(rel_tok: Any) -> Any | None:
    """Resolve relative pronoun (`who`/`which`/`that`) to its nominal head."""
    if rel_tok.tag_ in {"WP", "WDT"} or rel_tok.lemma_.lower() in {"who", "which", "that"}:
        verb = rel_tok.head
        if verb.dep_ in {"relcl", "acl"} and verb.head.pos_ in {"NOUN", "PROPN"}:
            return verb.head
    return None


def _find_subject_token(verb: Any, *, visited: set[int] | None = None) -> Any | None:
    """Find syntactic subject/agent token for `verb`, following control/coord links."""
    if visited is None:
        visited = set()
    if verb.i in visited:
        return None
    visited.add(verb.i)

    # Check direct active subjects.
    for dep_name in ("nsubj", "csubj"):
        subj = next((c for c in verb.children if c.dep_ == dep_name), None)
        if subj is not None:
            ant = _resolve_antecedent_np(subj)
            return ant if ant is not None else subj

    # Rescue pre-verbal nominal subject mis-tagged as compound/npadvmod on the verb.
    if verb.pos_ == "VERB" or _is_misparsed_finite_event_verb(verb, verb.doc):
        comp = next(
            (
                c
                for c in verb.children
                if c.dep_ in {"compound", "npadvmod"} and c.pos_ in {"NOUN", "PROPN"} and c.i < verb.i
            ),
            None,
        )
        if comp is not None:
            return comp

    # Follow control/raising/coordination upward cleanly.
    head = verb.head
    if head.i == verb.i:
        return None

    if verb.dep_ == "xcomp":
        # Object control ("help people to walk") vs subject control ("used to treat", "failed to attenuate").
        if head.lemma_.lower() in EVENT_VERB_LEMMAS or head.pos_ == "VERB":
            dobj = next((c for c in head.children if c.dep_ in {"dobj", "obj"}), None)
            if dobj is not None and head.lemma_.lower() in {"help", "enable", "cause", "allow", "induce"}:
                return dobj
        return _find_subject_token(head, visited=visited)

    if verb.dep_ == "conj":
        return _find_subject_token(head, visited=visited)

    if verb.dep_ == "acl":
        if head.pos_ in {"NOUN", "PROPN"}:
            # If modifying predicate attr ("Apomorphine was the first drug ... used to treat")
            # or modal/capability noun ("has the potential to cause"), walk up governing verb.
            if (
                head.dep_ == "attr"
                or (
                    head.dep_ in {"dobj", "obj"}
                    and head.lemma_.lower() in {"potential", "ability", "capacity", "tendency", "possibility"}
                )
            ) and head.head.pos_ in {"AUX", "VERB"}:
                up = _find_subject_token(head.head, visited=visited)
                if up is not None:
                    return up
            return head
        return _find_subject_token(head, visited=visited)

    if verb.dep_ == "advcl":
        # Instrumental/purpose infinitives ("prescribed with bisoprolol to treat CHF")
        if head.pos_ == "VERB":
            with_pp = next(
                (c for c in head.children if c.dep_ == "prep" and c.lemma_.lower() in {"with", "by"}),
                None,
            )
            if with_pp is not None and any(c.dep_ in {"auxpass", "nsubjpass"} or head.dep_ == "acl" for c in [head]):
                pobj = next((gc for gc in with_pp.children if gc.dep_ == "pobj"), None)
                if pobj is not None:
                    return pobj
            return _find_subject_token(head, visited=visited)

    if verb.dep_ == "pcomp" and verb.head.lemma_.lower() in {"by", "without"}:
        # Instrumental gerund ("suppressed X by diminishing Y"): inherit active agent from matrix verb.
        matrix_v = verb.head.head
        if any(c.dep_ in {"auxpass", "nsubjpass"} for c in matrix_v.children):
            agent_pp = next((c for c in matrix_v.children if c.dep_ == "agent"), None)
            if agent_pp is not None:
                return next((gc for gc in agent_pp.children if gc.dep_ == "pobj"), None)
            return None
        return _find_subject_token(matrix_v, visited=visited)

    if verb.dep_ == "ccomp":
        # Reporting verbs ("We show that [our method is able to produce...]") have own nsubj;
        # only inherit if embedded without nsubj.
        if head.lemma_.lower() not in REPORTING_VERBS:
            return _find_subject_token(head, visited=visited)

    if verb.pos_ == "ADJ" and verb.dep_ == "acomp":
        return _find_subject_token(head, visited=visited)

    return None


def _is_passive_verb(verb: Any) -> bool:
    if any(c.dep_ in {"auxpass", "nsubjpass"} for c in verb.children):
        return True
    if verb.tag_ == "VBN" and verb.dep_ in {"acl", "advcl"}:
        # Reduced passive participle ("enhanced by...", "unless treated promptly") unless it has a direct object.
        if not any(c.dep_ in {"dobj", "obj"} for c in verb.children):
            return True
    return False


def _clause_mods_for_token(pred_tok: Any, source: str, offset: int) -> _ClauseMods:
    """Compute strictly clause-scoped polarity/condition/factuality modifiers for `pred_tok`."""
    mods = _ClauseMods()

    def _scan_node(node: Any, *, allow_cond_children: bool) -> None:
        # Check for contiguous "cannot"
        aux_can = next(
            (c for c in node.children if c.dep_ == "aux" and c.lemma_.lower() == "can"),
            None,
        )
        neg_tok = next((c for c in node.children if c.dep_ == "neg"), None)

        if neg_tok is not None and mods.neg is None:
            if (
                aux_can is not None
                and aux_can.idx + len(aux_can.text) == neg_tok.idx
                and (aux_can.text + neg_tok.text).lower() == "cannot"
            ):
                mods.neg = (aux_can.idx + offset, neg_tok.idx + len(neg_tok.text) + offset)
            else:
                mods.neg = _tok_span(neg_tok, offset)

        # Negative determiner on subject/object/head ("no evidence", "neither drug")
        if mods.neg is None:
            if node.pos_ in {"NOUN", "PROPN"}:
                neg_det = next(
                    (c for c in node.children if c.dep_ == "det" and c.lemma_.lower() in {"no", "neither"}),
                    None,
                )
                if neg_det is not None:
                    mods.neg = _tok_span(neg_det, offset)
            for child in node.children:
                if child.dep_ in {"nsubj", "nsubjpass", "dobj", "attr"}:
                    neg_det = next(
                        (
                            gc
                            for gc in child.children
                            if gc.dep_ == "det" and gc.lemma_.lower() in {"no", "neither"}
                        ),
                        None,
                    )
                    if neg_det is not None and mods.neg is None:
                        mods.neg = _tok_span(neg_det, offset)

        # "without V-ing"
        if node.dep_ == "pcomp" and node.head.lemma_.lower() == "without" and mods.neg is None:
            mods.neg = _tok_span(node.head, offset)

        # Negative-implicative / privative head ("failed to attenuate", "unable to prevent")
        if _normalize_verb_lemma(node) in NEG_IMPLICATIVE_LEMMAS and mods.neg is None:
            mods.neg = _tok_span(node, offset)

        # "unlikely" predicate/modifier -> NEG (suppresses FACT without duplicating POSSIBLE on same token)
        if any(
            c.lemma_.lower() == "unlikely" for c in node.children if c.dep_ in {"acomp", "amod", "advmod", "oprd"}
        ) or node.lemma_.lower() == "unlikely":
            if mods.neg is None:
                utok = next(
                    (c for c in node.children if c.lemma_.lower() == "unlikely"),
                    node,
                )
                mods.neg = _tok_span(utok, offset)

        # Conditional markers on this clause or conditional advcl attached to this clause
        for c in node.children:
            if c.dep_ == "mark" and c.lemma_.lower() in CONDITIONAL_MARKS:
                # Exclude concessive "even if"
                is_even_if = c.lemma_.lower() == "if" and any(
                    sib.lemma_.lower() == "even" and sib.i < c.i for sib in node.children
                )
                if not is_even_if and mods.conditional is None:
                    mods.conditional = _tok_span(c, offset)
            if allow_cond_children and c.dep_ == "advcl":
                mark = next(
                    (gc for gc in c.children if gc.dep_ == "mark" and gc.lemma_.lower() in CONDITIONAL_MARKS),
                    None,
                )
                if mark is not None and mods.conditional is None:
                    mods.conditional = _tok_span(mark, offset)

        # Counterfactual ("would have VBN")
        aux_lems = [c.lemma_.lower() for c in node.children if c.dep_ == "aux"]
        if (
            node.tag_ == "VBN"
            and "would" in aux_lems
            and "have" in aux_lems
            and mods.counterfact is None
        ):
            w_tok = next(c for c in node.children if c.dep_ == "aux" and c.lemma_.lower() == "would")
            mods.counterfact = _tok_span(w_tok, offset)

        # Modality (PROBABLE / POSSIBLE) on node itself (e.g. nominal modality "possibility", "probability")
        node_lem_raw = node.lemma_.lower()
        if node_lem_raw in PROBABLE_AUX_OR_ADV and mods.probable is None:
            mods.probable = _tok_span(node, offset)
        elif node_lem_raw in POSSIBLE_WORDS:
            if not (node_lem_raw in {"can", "could"} and neg_tok is not None) and not (
                node_lem_raw == "would" and mods.counterfact is not None
            ):
                if mods.possible is None:
                    mods.possible = _tok_span(node, offset)

        # Modality (PROBABLE / POSSIBLE) on dependents
        for c in node.children:
            lem = c.lemma_.lower()
            if c.dep_ in {"aux", "advmod", "amod", "acomp", "oprd", "attr"}:
                if lem in PROBABLE_AUX_OR_ADV and mods.probable is None:
                    mods.probable = _tok_span(c, offset)
                elif lem in POSSIBLE_WORDS:
                    # "cannot" / "can not" -> negated ability (NEG only, not POSSIBLE)
                    if lem in {"can", "could"} and neg_tok is not None:
                        continue
                    # "would have VBN" is COUNTERFACT, not POSSIBLE
                    if lem == "would" and mods.counterfact is not None:
                        continue
                    if mods.possible is None:
                        mods.possible = _tok_span(c, offset)

        # Control verb "need to ..." -> PROBABLE; reporting "suggest/indicate" -> POSSIBLE
        n_lem = _normalize_verb_lemma(node)
        if n_lem == "need" and mods.probable is None:
            mods.probable = _tok_span(node, offset)
        elif n_lem in {"suggest", "indicate", "seem", "appear", "hypothesize", "speculate"} and mods.possible is None:
            mods.possible = _tok_span(node, offset)

    # Scan local node and walk ONLY upward along embedding/control/light-verb links
    # (NEVER sideways across advcl/conj, so subordinate clause polarity never pollutes ROOT).
    cur = pred_tok
    visited: set[int] = set()
    first = True
    while cur is not None and cur.i not in visited:
        visited.add(cur.i)
        _scan_node(cur, allow_cond_children=first)
        first = False
        if cur.dep_ in {"xcomp", "ccomp", "acl", "pcomp", "pobj", "dobj", "obj", "nsubj", "nsubjpass", "attr"} or (
            cur.dep_ == "relcl" and cur.head.lemma_.lower() in (PROBABLE_AUX_OR_ADV | POSSIBLE_WORDS)
        ):
            # Propagate downward from governing copula/light-verb/embedding predicate or negated noun.
            if cur.dep_ == "pobj" and cur.head.dep_ == "prep":
                _scan_node(cur.head, allow_cond_children=False)
                cur = cur.head.head if cur.head.head.i != cur.head.i else None
            elif cur.dep_ in {"dobj", "obj", "nsubj", "nsubjpass", "attr"}:
                cur = cur.head if cur.head.i != cur.i else None
            elif cur.dep_ == "pcomp" and cur.head.dep_ == "prep":
                # Walk past preposition ("evidence of an increase", "without increasing")
                _scan_node(cur.head, allow_cond_children=False)
                cur = cur.head.head if cur.head.head.i != cur.head.i else None
            else:
                cur = cur.head if cur.head.i != cur.i else None
        else:
            break

    # Multi-word counterfactual/conditional patterns inside local clause span
    sub_toks = list(pred_tok.subtree)
    if sub_toks:
        cs = min(t.idx for t in sub_toks) + offset
        ce = max(t.idx + len(t.text) for t in sub_toks) + offset
        clause_slice = source[cs:ce]
        if mods.counterfact is None:
            m_cf = COUNTERFACT_PHRASE_RE.search(clause_slice)
            if m_cf is not None:
                mods.counterfact = (cs + m_cf.start(), cs + m_cf.end())
        if mods.conditional is None:
            m_cond = MULTI_CONDITIONAL_RE.search(clause_slice)
            if m_cond is not None:
                mods.conditional = (cs + m_cond.start(), cs + m_cond.end())

    return mods


def _extract_verb_event(
    tok: Any,
    doc: Any,
    source: str,
    offset: int,
    open_to_close: dict[int, int],
    close_to_open: dict[int, int],
) -> _EventCandidate | None:
    lem = _normalize_verb_lemma(tok)
    if lem in REPORTING_VERBS:
        return None

    atom: str | None = EVENT_VERB_LEMMAS.get(lem)
    phrasal_prep: Any | None = None
    if atom is None:
        for child in tok.children:
            if child.dep_ == "prep":
                key = (lem, child.lemma_.lower())
                if key in PHRASAL_EVENT_VERBS:
                    atom = PHRASAL_EVENT_VERBS[key]
                    phrasal_prep = child
                    break
    if atom is None:
        return None

    # Exclude prenominal/compound modifiers ("Elevated blood pressure", "Increasing consumption", "reduced drift").
    if tok.dep_ in {"amod", "compound", "nmod", "npadvmod"}:
        return None
    # Exclude gerund subject acting as NP argument of a matrix verb ("Increasing the dose reduces toxicity").
    if tok.dep_ in {"csubj", "csubjpass"} and tok.tag_ == "VBG":
        return None
    if tok.i == 0 and tok.tag_ == "VBG" and any(
        _is_misparsed_finite_event_verb(t, doc) and doc[0].dep_ == "ROOT"
        for t in doc[1:]
    ):
        return None

    ev_span = _tok_span(tok, offset)
    mods = _clause_mods_for_token(tok, source, offset)
    passive = _is_passive_verb(tok)

    agent: tuple[int, int] | None = None
    theme: tuple[int, int] | None = None

    if phrasal_prep is not None and lem == "benefit":
        # "X benefits from Y" -> AGENT=Y, THEME=X
        pobj = next((c for c in phrasal_prep.children if c.dep_ == "pobj"), None)
        if pobj is not None:
            agent = _extract_np_span(
                pobj, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
        subj = _find_subject_token(tok)
        if subj is not None:
            theme = _extract_np_span(
                subj, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
    elif phrasal_prep is not None:
        # "X leads to Y" / "X protects against Y" -> AGENT=X, THEME=Y
        subj = _find_subject_token(tok)
        if subj is not None:
            agent = _extract_np_span(
                subj, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
        pobj = next((c for c in phrasal_prep.children if c.dep_ == "pobj"), None)
        if pobj is not None:
            theme = _extract_np_span(
                pobj, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
    elif passive:
        subjpass = next((c for c in tok.children if c.dep_ == "nsubjpass"), None)
        if subjpass is not None:
            ant = _resolve_antecedent_np(subjpass)
            t_head = ant if ant is not None else subjpass
            theme = _extract_np_span(
                t_head, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
        elif tok.dep_ in {"acl", "relcl"} and tok.head.pos_ in {"NOUN", "PROPN"}:
            theme = _extract_np_span(
                tok.head, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i, allow_prep=False,
            )
        elif tok.dep_ == "advcl":
            # "Unless treated promptly, sepsis causes..." -> theme is matrix subject
            mat_subj = _find_subject_token(tok.head)
            if mat_subj is not None:
                theme = _extract_np_span(
                    mat_subj, doc, source, offset, open_to_close, close_to_open,
                    forbidden_span=ev_span, forbidden_idx=tok.i,
                )

        agent_prep = next(
            (c for c in tok.children if c.dep_ in {"agent", "prep"} and c.lemma_.lower() in {"by", "with"}),
            None,
        )
        if agent_prep is not None:
            pobj = next((gc for gc in agent_prep.children if gc.dep_ == "pobj"), None)
            if pobj is not None:
                agent = _extract_np_span(
                    pobj, doc, source, offset, open_to_close, close_to_open,
                    forbidden_span=ev_span, forbidden_idx=tok.i,
                )
    else:
        if _is_misparsed_finite_event_verb(tok, doc) and tok.i >= 2 and doc[0].tag_ == "VBG" and doc[0].dep_ == "ROOT":
            # Gerund subject garden-path: doc[0:tok.i] is subject, right-side dobj/prep is theme
            agent = _sanitize_span(
                source,
                doc[0].idx + offset,
                doc[tok.i - 1].idx + len(doc[tok.i - 1].text) + offset,
                open_to_close,
                close_to_open,
            )
            right_dobj = next(
                (c for c in doc[tok.i + 1 :] if c.dep_ in {"dobj", "obj", "nsubj", "attr"}),
                None,
            )
            if right_dobj is not None:
                theme = _extract_np_span(
                    right_dobj, doc, source, offset, open_to_close, close_to_open,
                    forbidden_span=ev_span, forbidden_idx=tok.i,
                )
        else:
            subj = _find_subject_token(tok)
            if subj is not None and subj.lemma_.lower() not in FIRST_PERSON_META_PRONS:
                # Include pre-verbal amod/det siblings if `subj` was mis-attached as `compound` of `tok`
                if subj.head == tok and subj.dep_ in {"compound", "npadvmod"}:
                    left_mods = [
                        c
                        for c in tok.children
                        if c.i < subj.i and c.dep_ in {"amod", "det", "compound"}
                    ]
                    if left_mods:
                        s0 = min(t.idx for t in left_mods + [subj]) + offset
                        e0 = subj.idx + len(subj.text) + offset
                        agent = _sanitize_span(source, s0, e0, open_to_close, close_to_open)
                    else:
                        agent = _extract_np_span(
                            subj, doc, source, offset, open_to_close, close_to_open,
                            forbidden_span=ev_span, forbidden_idx=tok.i,
                        )
                else:
                    agent = _extract_np_span(
                        subj, doc, source, offset, open_to_close, close_to_open,
                        forbidden_span=ev_span, forbidden_idx=tok.i,
                    )
        dobj = next((c for c in tok.children if c.dep_ in {"dobj", "obj"}), None)
        if dobj is None and theme is None and _is_misparsed_finite_event_verb(tok, doc):
            # Rescue dobj attached to trailing VBG modifier (e.g. "Metformin lowers fasting glucose").
            vbg_head = doc[tok.i + 1] if tok.i + 1 < len(doc) else None
            if vbg_head is not None and vbg_head.tag_ == "VBG":
                vbg_dobj = next((c for c in vbg_head.children if c.dep_ in {"dobj", "obj"}), None)
                if vbg_dobj is not None:
                    s0 = vbg_head.idx + offset
                    e0 = vbg_dobj.idx + len(vbg_dobj.text) + offset
                    theme = _sanitize_span(source, s0, e0, open_to_close, close_to_open)
        if dobj is not None:
            theme = _extract_np_span(
                dobj, doc, source, offset, open_to_close, close_to_open,
                forbidden_span=ev_span, forbidden_idx=tok.i,
            )
            # Merge adjacent pre-dobj `dative` nominal modifiers (e.g. "TGF-b1(+) F4/80(+) cells accumulation")
            dative = next((c for c in tok.children if c.dep_ == "dative" and tok.i < c.i < dobj.i), None)
            if dative is not None and theme is not None:
                dat_span = _extract_np_span(
                    dative, doc, source, offset, open_to_close, close_to_open,
                    forbidden_span=ev_span, forbidden_idx=tok.i,
                )
                if dat_span is not None and dat_span[0] < theme[0]:
                    theme = _sanitize_span(source, dat_span[0], theme[1], open_to_close, close_to_open)
        elif theme is None:
            prep_obj = next(
                (
                    c
                    for c in tok.children
                    if c.dep_ == "prep" and c.lemma_.lower() in {"on", "for", "against", "to", "into", "over", "in"}
                ),
                None,
            )
            if prep_obj is not None:
                pobj = next((gc for gc in prep_obj.children if gc.dep_ == "pobj"), None)
                if pobj is not None:
                    theme = _extract_np_span(
                        pobj, doc, source, offset, open_to_close, close_to_open,
                        forbidden_span=ev_span, forbidden_idx=tok.i,
                    )

    return _EventCandidate(
        atom=atom,
        kind="verb",
        span=ev_span,
        tok_idx=tok.i,
        root_clause_idx=tok.i,
        agent=agent,
        theme=theme,
        mods=mods,
    )


def _extract_noun_event(
    tok: Any,
    doc: Any,
    source: str,
    offset: int,
    open_to_close: dict[int, int],
    close_to_open: dict[int, int],
    verb_events: list[_EventCandidate],
) -> _EventCandidate | None:
    if tok.pos_ not in {"NOUN", "PROPN"}:
        return None
    lem = _normalize_noun_lemma(tok)
    atom = EVENT_NOUN_LEMMAS.get(lem)
    if atom is None and lem.endswith("therapy") and len(lem) > 7 and lem.isalpha():
        atom = "TREATS"
    if atom is None:
        return None

    ev_span = _tok_span(tok, offset)

    # Skip appositive molecule/class titles ("the p38 MAPK inhibitor SB 202190") unless predicative or of-PP.
    if lem in {"inhibitor", "antagonist"}:
        has_of = any(c.dep_ == "prep" and c.lemma_.lower() == "of" for c in tok.children)
        if not has_of and tok.dep_ not in {"attr", "ROOT"}:
            return None

    # Skip event nouns already subsumed inside an extracted verb's argument, unless light-verb support.
    in_verb_arg = any(
        (ve.agent is not None and ve.agent[0] <= ev_span[0] and ev_span[1] <= ve.agent[1])
        or (ve.theme is not None and ve.theme[0] <= ev_span[0] and ev_span[1] <= ve.theme[1])
        for ve in verb_events
    )
    is_light_obj = (
        tok.dep_ in {"dobj", "obj"}
        and tok.head.lemma_.lower() in LIGHT_SUPPORT_VERBS
    )
    if in_verb_arg and not is_light_obj:
        return None

    # Collect PP dependents on the event noun (and sibling PPs if light-verb/reporting head absorbed them).
    pp_map: dict[str, Any] = {}
    for c in tok.children:
        if c.dep_ == "prep":
            if c.lemma_.lower() == "due":
                pobj = next((gc for gc in c.children if gc.dep_ == "pobj"), None)
                if pobj is not None and "due_to" not in pp_map:
                    pp_map["due_to"] = pobj
            else:
                pobj = next((gc for gc in c.children if gc.dep_ == "pobj"), None)
                if pobj is not None and c.lemma_.lower() not in pp_map:
                    pp_map[c.lemma_.lower()] = pobj
        elif c.dep_ == "acl" and c.lemma_.lower() == "due":
            to_pp = next((gc for gc in c.children if gc.dep_ == "prep" and gc.lemma_.lower() == "to"), None)
            if to_pp is not None:
                pobj = next((ggc for ggc in to_pp.children if ggc.dep_ == "pobj"), None)
                if pobj is not None:
                    pp_map["due_to"] = pobj

    # Resolve PP-attachment ambiguity in "effect of X on Y" when "on Y" attached under X.
    if atom == "AFFECTS" and "of" in pp_map and "on" not in pp_map:
        of_pobj = pp_map["of"]
        nested_on = next((gc for gc in of_pobj.children if gc.dep_ == "prep" and gc.lemma_.lower() == "on"), None)
        if nested_on is not None:
            on_pobj = next((ggc for ggc in nested_on.children if ggc.dep_ == "pobj"), None)
            if on_pobj is not None:
                pp_map["on"] = on_pobj

    # Check "due to" attached as advmod/prep on parent clause if not directly on noun.
    if "due_to" not in pp_map and tok.head.i != tok.i:
        for sib in tok.head.children:
            if sib.i > tok.i and sib.dep_ in {"prep", "amod"} and sib.lemma_.lower() == "due":
                to_pp = next((gc for gc in sib.children if gc.dep_ == "prep" and gc.lemma_.lower() == "to"), None)
                if to_pp is not None:
                    pobj = next((ggc for ggc in to_pp.children if ggc.dep_ == "pobj"), None)
                    if pobj is not None:
                        pp_map["due_to"] = pobj

    # Check sibling "on" PP attached to governing verb/noun when noun is "effects" ("evaluate the GFC effects ... on seizure parameters").
    if atom == "AFFECTS" and "on" not in pp_map and tok.head.i != tok.i:
        cur_p = tok.head
        for _ in range(3):
            for sib in cur_p.children:
                if sib.i > tok.i and sib.dep_ == "prep" and sib.lemma_.lower() == "on":
                    pobj = next((gc for gc in sib.children if gc.dep_ == "pobj"), None)
                    if pobj is not None:
                        pp_map["on"] = pobj
                        break
            if "on" in pp_map or cur_p.head.i == cur_p.i:
                break
            cur_p = cur_p.head

    def _np(pobj: Any | None, *, skip_on_prep: bool = False) -> tuple[int, int] | None:
        if pobj is None:
            return None
        if skip_on_prep:
            # Exclude nested "on Y" PP when split out as theme in "effect of X on Y"
            on_pp = next((c for c in pobj.children if c.dep_ == "prep" and c.lemma_.lower() == "on"), None)
            if on_pp is not None:
                toks = [
                    t for t in _collect_np_tokens(pobj, doc, forbidden_idx=tok.i)
                    if t.i < on_pp.i
                ]
                if _is_valid_arg_tokens(toks):
                    return _sanitize_span(
                        source, toks[0].idx + offset, toks[-1].idx + len(toks[-1].text) + offset,
                        open_to_close, close_to_open,
                    )
        return _extract_np_span(
            pobj, doc, source, offset, open_to_close, close_to_open,
            forbidden_span=ev_span, forbidden_idx=tok.i,
        )

    agent: tuple[int, int] | None = None
    theme: tuple[int, int] | None = None

    if atom == "AFFECTS":
        if "of" in pp_map and "on" in pp_map:
            agent = _np(pp_map["of"], skip_on_prep=True)
            theme = _np(pp_map["on"])
        elif "on" in pp_map:
            theme = _np(pp_map["on"])
            # Possessive or left compound ("its effects on...", "the GFC effects on...")
            poss = next((c for c in tok.children if c.dep_ == "poss"), None)
            if poss is not None:
                agent = _np(poss)
            else:
                comp = next(
                    (c for c in tok.children if c.dep_ in {"compound", "nmod"} and c.pos_ in {"PROPN", "NOUN"} and c.i < tok.i),
                    None,
                )
                if comp is not None:
                    det = next((c for c in tok.children if c.dep_ == "det" and c.i < comp.i), None)
                    s_tok = det if det is not None else comp
                    agent = _sanitize_span(
                        source,
                        s_tok.idx + offset,
                        comp.idx + len(comp.text) + offset,
                        open_to_close,
                        close_to_open,
                    )
                elif tok.dep_ in {"dobj", "obj"} and tok.head.lemma_.lower() in LIGHT_SUPPORT_VERBS:
                    subj = _find_subject_token(tok.head)
                    if subj is not None:
                        agent = _np(subj)
        elif "of" in pp_map:
            agent = _np(pp_map["of"])
    elif atom == "TREATS":
        if "with" in pp_map:
            agent = _np(pp_map["with"])
        elif "via" in pp_map:
            agent = _np(pp_map["via"])
        else:
            comp = next(
                (c for c in tok.children if c.dep_ == "compound" and c.pos_ in {"NOUN", "PROPN"} and c.i < tok.i),
                None,
            )
            if comp is not None:
                agent = _np(comp)
        theme = _np(pp_map.get("of") or pp_map.get("for") or pp_map.get("on"))
        if theme is None:
            gov_verb = None
            if tok.dep_ in {"dobj", "obj"} and tok.head.lemma_.lower() in {"receive", "undergo", "have", "need", "require"}:
                gov_verb = tok.head
            elif (
                tok.dep_ == "pobj"
                and tok.head.dep_ == "prep"
                and tok.head.lemma_.lower() == "of"
                and tok.head.head.dep_ in {"dobj", "obj"}
                and tok.head.head.head.lemma_.lower() in {"receive", "undergo", "have", "need", "require"}
            ):
                gov_verb = tok.head.head.head
            if gov_verb is not None:
                subj = _find_subject_token(gov_verb)
                if subj is not None:
                    cand_t = _np(subj)
                    if cand_t != agent:
                        theme = cand_t
    else:
        theme = _np(pp_map.get("in") or pp_map.get("of") or pp_map.get("on") or pp_map.get("for"))
        if "due_to" in pp_map:
            agent = _np(pp_map["due_to"])
        elif "by" in pp_map:
            agent = _np(pp_map["by"])
        elif tok.dep_ in {"dobj", "obj"} and tok.head.lemma_.lower() in LIGHT_SUPPORT_VERBS:
            subj = _find_subject_token(tok.head)
            if subj is not None:
                # Skip meta-subjects of "provide evidence" ("No single scientific study provides evidence of an increase")
                if not any(c.dep_ == "det" and c.lemma_.lower() == "no" for c in subj.children):
                    agent = _np(subj)

    # Adjectival / copular-predicate prepositional theme attachment
    # e.g. "therapies can be supportive for some mental illnesses", "a therapy supportive for pain",
    # "treatment is indicative of clinical improvement"
    if theme is None:
        theme_preps = {"for", "against", "in", "on", "of", "to", "toward", "towards"}
        for mod_c in tok.children:
            if mod_c.dep_ in {"amod", "acl"}:
                for prep_c in mod_c.children:
                    if prep_c.dep_ == "prep" and prep_c.lemma_.lower() in theme_preps:
                        pobj = next((gc for gc in prep_c.children if gc.dep_ == "pobj"), None)
                        if pobj is not None:
                            cand_t = _np(pobj)
                            if cand_t is not None and cand_t != agent:
                                theme = cand_t
                                break
                if theme is not None:
                    break
        if (
            theme is None
            and tok.dep_ in {"nsubj", "nsubjpass"}
            and tok.head.lemma_.lower() in {"be", "seem", "appear", "become", "remain", "prove"}
        ):
            for pred_c in tok.head.children:
                if pred_c.dep_ in {"acomp", "attr", "oprd"}:
                    for prep_c in pred_c.children:
                        if prep_c.dep_ == "prep" and prep_c.lemma_.lower() in theme_preps:
                            pobj = next((gc for gc in prep_c.children if gc.dep_ == "pobj"), None)
                            if pobj is not None:
                                cand_t = _np(pobj)
                                if cand_t is not None and cand_t != agent:
                                    theme = cand_t
                                    break
                    if theme is not None:
                        break

    # Light verb + increase/reduction: update parent CAUSES verb's theme if inside same clause
    if is_light_obj and theme is not None:
        for ve in verb_events:
            if ve.tok_idx == tok.head.i and ve.atom == "CAUSES" and ve.theme == ev_span:
                ve.theme = theme

    mods = _clause_mods_for_token(tok, source, offset)
    return _EventCandidate(
        atom=atom,
        kind="noun",
        span=ev_span,
        tok_idx=tok.i,
        root_clause_idx=tok.i,
        agent=agent,
        theme=theme,
        mods=mods,
    )


def _sentence_level_fallback_mods(doc: Any, source: str, offset: int) -> list[tuple[str, str, tuple[int, int]]]:
    """Collect explicit condition/polarity/factuality boundaries when no 5-atom event exists."""
    found: list[tuple[str, str, tuple[int, int]]] = []
    for tok in doc:
        lem = tok.lemma_.lower()
        if tok.dep_ == "mark" and lem in CONDITIONAL_MARKS:
            is_even_if = lem == "if" and any(
                sib.lemma_.lower() == "even" and sib.i < tok.i for sib in tok.head.children
            )
            if not is_even_if:
                found.append(("CONDITIONAL", "condition", _tok_span(tok, offset)))
        elif tok.dep_ == "neg" or (tok.dep_ == "det" and lem in {"no", "neither"}) or lem == "unlikely":
            found.append(("NEG", "polarity", _tok_span(tok, offset)))
        elif tok.pos_ in {"AUX", "ADV", "ADJ", "NOUN", "VERB"} and lem in PROBABLE_AUX_OR_ADV:
            found.append(("PROBABLE", "factuality", _tok_span(tok, offset)))
        elif tok.pos_ in {"AUX", "ADV", "ADJ", "NOUN", "VERB"} and lem in POSSIBLE_WORDS:
            has_neg = any(c.dep_ == "neg" for c in tok.head.children) or any(
                c.dep_ == "neg" for c in tok.children
            )
            if not (lem in {"can", "could"} and has_neg):
                found.append(("POSSIBLE", "factuality", _tok_span(tok, offset)))
    for m_cond in MULTI_CONDITIONAL_RE.finditer(source[offset:]):
        found.append(("CONDITIONAL", "condition", (offset + m_cond.start(), offset + m_cond.end())))
    return found


def compile_inventory_v2(
    source: str,
    identity_context: str | None = None,
    *,
    ast: Any = None,
) -> tuple[Boundary, ...]:
    """Compile a single English scientific sentence into a v2 Boundary inventory.

    Zero-leakage invariant: `ast` is accepted only for signature parity and never read.
    """
    del ast  # Explicit zero-leakage guard: candidate AST is never inspected.
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not source.strip():
        return ()

    sec_m = SECTION_PREFIX_RE.match(source)
    offset = sec_m.end() if sec_m is not None else 0
    clean_src = source[offset:]
    if not clean_src.strip():
        return ()

    nlp = _get_nlp()
    doc = nlp(clean_src)
    open_to_close, close_to_open = _bracket_pairs(source)

    verb_events: list[_EventCandidate] = []
    for tok in doc:
        if tok.pos_ == "VERB" or _is_misparsed_finite_event_verb(tok, doc):
            cand = _extract_verb_event(tok, doc, source, offset, open_to_close, close_to_open)
            if cand is not None:
                verb_events.append(cand)

    noun_events: list[_EventCandidate] = []
    for tok in doc:
        if tok.pos_ in {"NOUN", "PROPN"}:
            cand = _extract_noun_event(
                tok, doc, source, offset, open_to_close, close_to_open, verb_events
            )
            if cand is not None:
                noun_events.append(cand)

    all_events = sorted(verb_events + noun_events, key=lambda ev: ev.span[0])

    # Deduplicate near-identical overlapping/same-atom events within short window.
    deduped: list[_EventCandidate] = []
    for ev in all_events:
        if any(
            prev.atom == ev.atom and abs(prev.span[0] - ev.span[0]) <= 20
            for prev in deduped
        ):
            continue
        deduped.append(ev)

    # Prioritize up to 2 most informative events (preferring verb events and argument-bearing events).
    if len(deduped) > 2:
        ranked = sorted(
            deduped,
            key=lambda ev: (
                0 if ev.kind == "verb" else 1,
                -(int(ev.agent is not None) + int(ev.theme is not None)),
                ev.span[0],
            ),
        )
        kept_events = sorted(ranked[:2], key=lambda ev: ev.span[0])
    else:
        kept_events = deduped

    bounds: list[Boundary] = []
    used_ids: set[str] = set()

    def _add_bound(bid: str, atom: str, cls: str, span: tuple[int, int]) -> None:
        if atom not in ACTIVE_SINGLE_SENTENCE_ATOMS and atom != "SAME_PRED":
            return
        san = _sanitize_span(source, span[0], span[1], open_to_close, close_to_open)
        if san is None:
            return
        s, e = san
        txt = source[s:e]
        if any(b.atom == atom and b.span == (s, e) for b in bounds):
            return
        unique_id = bid
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{bid}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)
        bounds.append(Boundary(unique_id, atom, cls, (s, e), txt))

    for ev in kept_events:
        ev_s, ev_e = ev.span
        _add_bound(f"b_event_{ev.atom.lower()}_{ev_s}", ev.atom, "event", (ev_s, ev_e))
        if ev.agent is not None:
            _add_bound(f"b_agent_{ev.atom.lower()}_{ev_s}", "HAS_AGENT", "argument", ev.agent)
        if ev.theme is not None:
            _add_bound(f"b_theme_{ev.atom.lower()}_{ev_s}", "HAS_THEME", "argument", ev.theme)

    # Strictly per-event/per-clause polarity, condition, and factuality emission:
    # NEVER let a hedged/negated subordinate clause wipe out FACT on an independent asserted clause.
    fact_emitted = False
    for ev in kept_events:
        m = ev.mods
        if m.neg is not None:
            _add_bound(f"b_polarity_{m.neg[0]}", "NEG", "polarity", m.neg)
        if m.conditional is not None:
            _add_bound(f"b_cond_{m.conditional[0]}", "CONDITIONAL", "condition", m.conditional)
        if m.counterfact is not None:
            _add_bound(f"b_fact_{m.counterfact[0]}", "COUNTERFACT", "factuality", m.counterfact)
        elif m.probable is not None:
            _add_bound(f"b_fact_{m.probable[0]}", "PROBABLE", "factuality", m.probable)
        elif m.possible is not None:
            _add_bound(f"b_fact_{m.possible[0]}", "POSSIBLE", "factuality", m.possible)
        elif not m.has_non_fact() and not fact_emitted:
            _add_bound(f"b_fact_{ev.span[0]}", "FACT", "factuality", ev.span)
            fact_emitted = True

    if not kept_events:
        for atom, cls, sp in _sentence_level_fallback_mods(doc, source, offset):
            prefix = {"polarity": "b_polarity", "condition": "b_cond", "factuality": "b_fact"}[cls]
            _add_bound(f"{prefix}_{sp[0]}", atom, cls, sp)

    if identity_context:
        found = re.search(re.escape(identity_context), source, flags=re.I)
        if found is not None:
            _add_bound("b_id", "SAME_PRED", "identity", (found.start(), found.end()))
        elif kept_events:
            _add_bound("b_id", "SAME_PRED", "identity", kept_events[0].span)
        else:
            _add_bound("b_id", "SAME_PRED", "identity", (0, len(source)))

    if len(bounds) > MAX_BOUNDARIES:
        non_arg_or_ev = [
            b for b in bounds if b.cls in {"factuality", "polarity", "condition", "identity"}
        ]
        ev_arg = [b for b in bounds if b.cls in {"event", "argument"}]
        keep_n = max(0, MAX_BOUNDARIES - len(non_arg_or_ev))
        bounds = ev_arg[:keep_n] + non_arg_or_ev

    return tuple(bounds)
