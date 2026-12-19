"""Rewritten single-fault and 3 mixed-fault AST constructors for PLOS ONE Route A v2.

Matches docs/plos_one_route_a_plan.md §4.2 and Blind Reviewer [NB-4]:
- Locks 13 ACTIVE_SINGLE_SENTENCE_ATOMS (never injects ASSOCIATED_WITH or fake FACT).
- Rewrites omission() to delete >=1 actual boundary from inventory (prioritizing k_a==1
  non-event boundaries) with invariant 1 <= len(kept) < len(inventory).
- Implements 3 controlled mixed-fault stress constructors:
  omit_plus_extra, collapse_plus_extra, omit_plus_collapse.
"""

from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import sys
from typing import Callable

try:
    from implementation.plos_one_v2 import (
        ACTIVE_SINGLE_SENTENCE_ATOMS,
        Boundary,
        Node,
    )
except ImportError:  # pragma: no cover - fallback when run outside code/
    _V2_PATH = Path(__file__).resolve().parents[1] / "implementation" / "plos_one_v2.py"
    _IMPL_DIR = str(_V2_PATH.parent.parent)
    if _IMPL_DIR not in sys.path:
        sys.path.insert(0, _IMPL_DIR)
    _spec = importlib.util.spec_from_file_location("implementation.plos_one_v2", _V2_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["implementation.plos_one_v2"] = _mod
    _spec.loader.exec_module(_mod)
    ACTIVE_SINGLE_SENTENCE_ATOMS = _mod.ACTIVE_SINGLE_SENTENCE_ATOMS
    Boundary = _mod.Boundary
    Node = _mod.Node


PRECONDITION_NA_LEN_LT_3 = "N/A_PRECONDITION_LEN_LT_3"


class PreconditionNotMetError(ValueError):
    """Raised deterministically when a fault constructor's inventory precondition fails."""

    def __init__(self, message: str, *, code: str = PRECONDITION_NA_LEN_LT_3) -> None:
        super().__init__(message)
        self.code = code


def inv_atoms(inventory: tuple[Boundary, ...]) -> set[str]:
    return {item.atom for item in inventory}


def _select_omission_index(
    inventory: tuple[Boundary, ...],
    *,
    require_min_distinct_after: int = 1,
) -> int:
    """Deterministically select index of >=1 actual boundary to delete.

    Priority per docs/plos_one_route_a_plan.md §4.2 & [NB-4]:
    1. k_a == 1 non-event boundary (keeps pure omission hitting FAIL-OMISSION).
    2. k_a == 1 any boundary.
    3. Any non-event boundary.
    4. Last boundary.
    """
    counts = Counter(item.atom for item in inventory)
    n = len(inventory)

    def _distinct_after(idx: int) -> int:
        return len({inventory[i].atom for i in range(n) if i != idx})

    tiers = (
        lambda i, it: it.cls != "event" and counts[it.atom] == 1,
        lambda i, it: counts[it.atom] == 1,
        lambda i, it: it.cls != "event",
        lambda i, it: True,
    )
    for pred in tiers:
        for idx, item in enumerate(inventory):
            if pred(idx, item) and _distinct_after(idx) >= require_min_distinct_after:
                return idx
    for pred in tiers:
        for idx, item in enumerate(inventory):
            if pred(idx, item):
                return idx
    return n - 1


def _pick_extra_active_atom(inventory: tuple[Boundary, ...]) -> str:
    present = inv_atoms(inventory)
    candidates = sorted(ACTIVE_SINGLE_SENTENCE_ATOMS - present)
    if not candidates:
        raise PreconditionNotMetError(
            "No unused active single-sentence atom available for extra_atom",
            code="N/A_NO_UNUSED_ACTIVE_ATOM",
        )
    extra = candidates[0]
    assert extra in ACTIVE_SINGLE_SENTENCE_ATOMS
    assert extra not in present
    return extra


def faithful(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    if not inventory:
        raise PreconditionNotMetError("inventory must be non-empty", code="N/A_EMPTY_INVENTORY")
    return tuple(
        Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True)
        for item in inventory
    )


def omission(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Delete >=1 actual boundary from inventory; never inject fake FACT."""
    if len(inventory) < 2:
        raise PreconditionNotMetError(
            f"omission requires len(inventory) >= 2, got {len(inventory)}",
            code="N/A_PRECONDITION_LEN_LT_2",
        )
    drop_idx = _select_omission_index(inventory)
    kept = tuple(item for idx, item in enumerate(inventory) if idx != drop_idx)
    assert 1 <= len(kept) < len(inventory)
    assert inv_atoms(kept) <= inv_atoms(inventory)
    return faithful(kept)


def collapse(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Collapse all inventory atoms into a single scientific node."""
    if len(inventory) < 2:
        raise PreconditionNotMetError(
            f"collapse requires len(inventory) >= 2, got {len(inventory)}",
            code="N/A_PRECONDITION_LEN_LT_2",
        )
    return (Node("n_collapsed", frozenset(inv_atoms(inventory)), (), True),)


def extra_atom(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Inject 1 deterministic unused active atom (never ASSOCIATED_WITH / SAME_PRED)."""
    if not inventory:
        raise PreconditionNotMetError("inventory must be non-empty", code="N/A_EMPTY_INVENTORY")
    extra = _pick_extra_active_atom(inventory)
    return faithful(inventory) + (Node("n_extra", frozenset({extra}), (), True),)


def omit_plus_extra(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Mixed fault 1: omit >=1 real boundary AND inject 1 unused active atom."""
    if len(inventory) < 2:
        raise PreconditionNotMetError(
            f"omit_plus_extra requires len(inventory) >= 2, got {len(inventory)}",
            code="N/A_PRECONDITION_LEN_LT_2",
        )
    drop_idx = _select_omission_index(inventory)
    kept = tuple(item for idx, item in enumerate(inventory) if idx != drop_idx)
    assert 1 <= len(kept) < len(inventory)
    extra = _pick_extra_active_atom(inventory)
    return faithful(kept) + (Node("n_extra", frozenset({extra}), (), True),)


def collapse_plus_extra(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Mixed fault 2: collapse all inventory atoms into 1 node AND inject 1 unused active atom."""
    if len(inventory) < 2:
        raise PreconditionNotMetError(
            f"collapse_plus_extra requires len(inventory) >= 2, got {len(inventory)}",
            code="N/A_PRECONDITION_LEN_LT_2",
        )
    extra = _pick_extra_active_atom(inventory)
    return (
        Node("n_collapsed", frozenset(inv_atoms(inventory)), (), True),
        Node("n_extra", frozenset({extra}), (), True),
    )


def omit_plus_collapse(inventory: tuple[Boundary, ...]) -> tuple[Node, ...]:
    """Mixed fault 3 (len(inventory) >= 3): delete 1 boundary, collapse remaining >=2 atoms."""
    if len(inventory) < 3:
        raise PreconditionNotMetError(
            f"omit_plus_collapse requires len(inventory) >= 3, got {len(inventory)}",
            code=PRECONDITION_NA_LEN_LT_3,
        )
    drop_idx = _select_omission_index(inventory, require_min_distinct_after=2)
    kept = tuple(item for idx, item in enumerate(inventory) if idx != drop_idx)
    assert 2 <= len(kept) < len(inventory)
    assert inv_atoms(kept) <= inv_atoms(inventory)
    return (Node("n_omitted_collapsed", frozenset(inv_atoms(kept)), (), True),)


ConstructorFn = Callable[[tuple[Boundary, ...]], tuple[Node, ...]]

CONSTRUCTIONS_V2: dict[str, tuple[ConstructorFn, str]] = {
    "faithful": (faithful, "ACCEPT"),
    "omission": (omission, "REJECT"),
    "collapse": (collapse, "REJECT"),
    "extra_atom": (extra_atom, "REJECT"),
    "omit_plus_extra": (omit_plus_extra, "REJECT"),
    "collapse_plus_extra": (collapse_plus_extra, "REJECT"),
    "omit_plus_collapse": (omit_plus_collapse, "REJECT"),
}


def build_construction_v2(
    name: str,
    inventory: tuple[Boundary, ...],
) -> tuple[tuple[Node, ...] | None, str]:
    """Build AST for construction `name`, returning (None, precondition_code) if N/A."""
    builder, truth = CONSTRUCTIONS_V2[name]
    try:
        return builder(inventory), truth
    except PreconditionNotMetError as exc:
        return None, exc.code
