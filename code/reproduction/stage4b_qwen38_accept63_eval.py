#!/usr/bin/env python3
"""Reproducible Stage 4b unblinding and PPV evaluation script (Qwen3.8-27B, n=63 v2=ACCEPT).

Strictly follows `docs/stage4b_qwen38_accept63_protocol.md`:
- Read-only with respect to all raw returns, adjudication CSVs, blind key, eval_250, and Stage 4a files.
- Computes pre-adjudication IAA (S1 vs S2, n=63), 4-lens PPV (with both Wilson and exact Clopper-Pearson
  95% CIs), self_check=REJECT subset breakdown, human_100 overlap (24 vs 39) descriptive split,
  runtime vs metadata repeat-atom double check, failure-mode decomposition, and descriptive v1 vs v2
  adjudication audit comparison.
- Never computes or writes unidentifiable metrics: FPR, FNR, recall, specificity, accuracy.

Uses strictly relative repository paths so the script is reproducible from any checkout.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_CALC_ROOT = HERE.parent
REPO_ROOT = REPO_CALC_ROOT.parent

if str(REPO_CALC_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_CALC_ROOT))

from implementation.plos_one_v2 import compile_inventory_v2  # noqa: E402

try:
    from scipy import stats as scipy_stats  # type: ignore
except ImportError:
    scipy_stats = None

STAGE4B_DIR = REPO_ROOT / "outputs" / "stage4b_qwen38_accept63"
OUT_DIR = STAGE4B_DIR / "eval_stats_results"

PATHS = {
    "s1_raw": STAGE4B_DIR / "raw_returns" / "stage4b_annotator_s1_raw.csv",
    "s2_raw": STAGE4B_DIR / "raw_returns" / "stage4b_annotator_s2_raw.csv",
    "adj_v2": STAGE4B_DIR / "adjudication" / "stage4b_blind_adjudication_34items_completed_v2.csv",
    "adj_v1": STAGE4B_DIR / "adjudication" / "stage4b_blind_adjudication_34items_completed.csv",
    "blind_key": STAGE4B_DIR / "qwen38_accept63_blind_key_resolved.json",
    "per_item": REPO_ROOT / "outputs" / "eval_250_qwen38_27b" / "per_item_records.jsonl",
    "eval_250": HERE / "data" / "plos_one" / "eval_250.jsonl",
    "out_summary": OUT_DIR / "stage4b_summary.json",
    "out_merged": OUT_DIR / "stage4b_merged_63items.jsonl",
}

EXPECTED_SHA256 = {
    "s1_raw": "3e05539851484dd8f5c6adbafe6663da8f33ae27b955e6bce163ec0c705bcc8f",
    "s2_raw": "1e5bd963fb7e5bc266926e8c1001416e3b485c16ad4a28edb5206fbbd01dfb96",
    "adj_v2": "cf0466e846e6f4e352ad0dea3a5e089617f0fab2d0ba2e153451233698971f82",
    "adj_v1": "c728e85995fb65ffc87810967049c2e902d5454cdde396f3289576804f751152",
    "blind_key": "56b023b6cee5c2f7b2f8386b47e92e7253f0c37fe078b30c96001a1602593e36",
    "per_item": "c1c5c3d31351d4efb2758cca5fb628ca8501104ebd45eeb3fa4d062d10ea50cd",
    "eval_250": "b55131fd225008d5cb8c64c7e53f8ea66aac89c8b4bdb6a1d942a80cc822840d",
}

DEFECT_DIMS: tuple[str, ...] = (
    "omission",
    "collapse",
    "role_swap",
    "extra_atom",
    "ambiguous",
)
TRACK_DIMS: tuple[str, ...] = (*DEFECT_DIMS, "overall_faithful")
BLIND_CSV_COLUMNS: list[str] = [
    "blind_id",
    "source_sentence",
    "candidate_ast_json",
    *[f"t1_{d}" for d in TRACK_DIMS],
    *[f"t2_{d}" for d in TRACK_DIMS],
    "annotator_notes",
]
EXPECTED_IDS: frozenset[str] = frozenset(f"Q{i:03d}" for i in range(1, 64))
FORBIDDEN_METRIC_KEYS: frozenset[str] = frozenset(
    {"fpr", "fnr", "recall", "specificity", "accuracy", "tpr", "tnr", "f1", "mcc", "balanced_accuracy"}
)
Z_95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Low-level I/O and validation helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _parse_bool(raw: str, *, ctx: str) -> bool:
    s = raw.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    raise ValueError(f"{ctx}: expected strict lowercase 'true'/'false', got {raw!r}")


def _verify_input_hashes() -> dict[str, str]:
    actual: dict[str, str] = {}
    for key, expected in EXPECTED_SHA256.items():
        path = PATHS[key]
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input file: {path}")
        digest = _sha256_file(path)
        if digest != expected:
            raise ValueError(
                f"SHA-256 mismatch for {key} ({path}): expected {expected}, got {digest}"
            )
        actual[key] = digest
    return actual


def _load_annotator_csv(path: Path, label: str) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == BLIND_CSV_COLUMNS, (
            f"{label}: unexpected columns {reader.fieldnames}"
        )
        rows = list(reader)
    assert len(rows) == 63, f"{label}: expected 63 rows, got {len(rows)}"
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = row["blind_id"].strip()
        assert bid not in out, f"{label}: duplicate blind_id {bid}"
        rec: dict[str, Any] = {
            "blind_id": bid,
            "source_sentence": row["source_sentence"],
            "candidate_ast_json": row["candidate_ast_json"],
            "annotator_notes": row.get("annotator_notes", ""),
            "t1": {},
            "t2": {},
        }
        for track in ("t1", "t2"):
            for dim in TRACK_DIMS:
                col = f"{track}_{dim}"
                rec[track][dim] = _parse_bool(row[col], ctx=f"{label}:{bid}:{col}")
            expected_overall = not any(rec[track][d] for d in DEFECT_DIMS)
            assert rec[track]["overall_faithful"] == expected_overall, (
                f"{label}:{bid}:{track} overall_faithful inconsistency"
            )
        out[bid] = rec
    assert set(out.keys()) == EXPECTED_IDS, f"{label}: blind_id set mismatch"
    return out


def _load_adjudication_csv(path: Path, label: str) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 34, f"{label}: expected 34 rows, got {len(rows)}"
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = row["blind_id"].strip()
        assert bid not in out, f"{label}: duplicate blind_id {bid}"
        rec: dict[str, Any] = {
            "blind_id": bid,
            "disagreement_scope": row["disagreement_scope"].strip(),
            "pattern_flag": row["pattern_flag"].strip(),
            "adj_rule_cited": row["adj_rule_cited"].strip(),
            "adj_rationale": row["adj_rationale"].strip(),
            "t1": {},
            "t2": {},
        }
        for track in ("t1", "t2"):
            for dim in TRACK_DIMS:
                col = f"adj_{track}_{dim}"
                rec[track][dim] = _parse_bool(row[col], ctx=f"{label}:{bid}:{col}")
            expected_overall = not any(rec[track][d] for d in DEFECT_DIMS)
            assert rec[track]["overall_faithful"] == expected_overall, (
                f"{label}:{bid}:{track} adj_overall_faithful inconsistency"
            )
        out[bid] = rec
    return out


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            iid = obj["item_id"]
            assert iid not in out, f"{path}: duplicate item_id {iid}"
            out[iid] = obj
    return out


# ---------------------------------------------------------------------------
# Exact statistics (pure stdlib + optional scipy cross-verification)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 400
    eps = 1e-14
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError(f"_betacf did not converge for a={a}, b={b}, x={x}")


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in pure stdlib."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf_stdlib(q: float, a: float, b: float) -> float:
    """Inverse CDF of Beta(a, b) via monotone bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _betainc_reg(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi)


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval (matches build_plos_one_macros.py)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial CI with stdlib vs scipy cross-check."""
    if n <= 0:
        return (0.0, 0.0)
    lo_std = 0.0 if k == 0 else _beta_ppf_stdlib(alpha / 2.0, float(k), float(n - k + 1))
    hi_std = 1.0 if k == n else _beta_ppf_stdlib(1.0 - alpha / 2.0, float(k + 1), float(n - k))
    if scipy_stats is not None:
        lo_sci = 0.0 if k == 0 else float(scipy_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
        hi_sci = 1.0 if k == n else float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        assert abs(lo_std - lo_sci) < 1e-9 and abs(hi_std - hi_sci) < 1e-9, (
            f"Clopper-Pearson mismatch stdlib=({lo_std},{hi_std}) scipy=({lo_sci},{hi_sci})"
        )
        return (lo_sci, hi_sci)
    return (lo_std, hi_std)


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test (binomial exact test under p=0.5)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p_std = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    if scipy_stats is not None:
        p_sci = float(scipy_stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)
        assert abs(p_std - p_sci) < 1e-12, f"McNemar mismatch stdlib={p_std} scipy={p_sci}"
        return p_sci
    return p_std


def compute_binary_iaa(s1_vals: list[bool], s2_vals: list[bool]) -> dict[str, Any]:
    """Compute 2x2 table, raw agreement, Cohen's kappa, Gwet's AC1, and exact McNemar p."""
    assert len(s1_vals) == len(s2_vals) and s1_vals
    n = len(s1_vals)
    n11 = sum(1 for x, y in zip(s1_vals, s2_vals) if x and y)
    n10 = sum(1 for x, y in zip(s1_vals, s2_vals) if x and not y)
    n01 = sum(1 for x, y in zip(s1_vals, s2_vals) if not x and y)
    n00 = sum(1 for x, y in zip(s1_vals, s2_vals) if not x and not y)

    p_a = (n11 + n00) / n
    p1_yes = (n11 + n10) / n
    p2_yes = (n11 + n01) / n
    p1_no = (n01 + n00) / n
    p2_no = (n10 + n00) / n
    p_e_kappa = p1_yes * p2_yes + p1_no * p2_no
    denom_kappa = 1.0 - p_e_kappa
    kappa = None if abs(denom_kappa) <= 1e-12 else (p_a - p_e_kappa) / denom_kappa

    p_bar = (p1_yes + p2_yes) / 2.0
    p_e_ac1 = 2.0 * p_bar * (1.0 - p_bar)
    denom_ac1 = 1.0 - p_e_ac1
    ac1 = None if abs(denom_ac1) <= 1e-12 else (p_a - p_e_ac1) / denom_ac1

    mcnemar_p = exact_mcnemar_two_sided(n10, n01)

    return {
        "n": n,
        "contingency_s1_s2": {"TT": n11, "TF": n10, "FT": n01, "FF": n00},
        "raw_agreement": round(p_a, 6),
        "raw_agreement_count": n11 + n00,
        "p_e_kappa": round(p_e_kappa, 6),
        "cohens_kappa": round(kappa, 6) if kappa is not None else None,
        "p_e_ac1": round(p_e_ac1, 6),
        "gwets_ac1": round(ac1, 6) if ac1 is not None else None,
        "mcnemar_discordant": {"S1_only_true": n10, "S2_only_true": n01},
        "mcnemar_exact_two_sided_p": round(mcnemar_p, 8),
    }


def compute_ppv_block(k: int, n: int) -> dict[str, Any]:
    """Compute PPV with both Wilson 95% CI and exact Clopper-Pearson 95% CI."""
    assert 0 <= k <= n and n > 0
    w_lo, w_hi = wilson_ci(k, n)
    cp_lo, cp_hi = clopper_pearson_ci(k, n)
    return {
        "k_faithful": k,
        "n_total": n,
        "ppv": round(k / n, 6),
        "ppv_pct": round(100.0 * k / n, 2),
        "wilson_95ci": [round(w_lo, 6), round(w_hi, 6)],
        "wilson_95ci_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
        "clopper_pearson_95ci": [round(cp_lo, 6), round(cp_hi, 6)],
        "clopper_pearson_95ci_pct": [round(100.0 * cp_lo, 2), round(100.0 * cp_hi, 2)],
    }


def compute_cross_track_cells(t1_vals: list[bool], t2_vals: list[bool]) -> dict[str, int]:
    return {
        "T1_T_T2_T": sum(1 for a, b in zip(t1_vals, t2_vals) if a and b),
        "T1_T_T2_F": sum(1 for a, b in zip(t1_vals, t2_vals) if a and not b),
        "T1_F_T2_T": sum(1 for a, b in zip(t1_vals, t2_vals) if not a and b),
        "T1_F_T2_F": sum(1 for a, b in zip(t1_vals, t2_vals) if not a and not b),
    }


def _assert_no_forbidden_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if path == "$" and k == "unidentifiable_metrics_excluded":
                continue
            if k.lower() in FORBIDDEN_METRIC_KEYS:
                raise AssertionError(f"Forbidden metric key emitted at {path}.{k}")
            _assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{path}[{i}]")


def _active_defects(track_dict: dict[str, bool]) -> list[str]:
    return [d for d in DEFECT_DIMS if track_dict[d]]


def _build_merged_records(
    *,
    s1: dict[str, dict[str, Any]],
    s2: dict[str, dict[str, Any]],
    adj: dict[str, dict[str, Any]],
    mapping: dict[str, dict[str, Any]],
    eval_items: dict[str, dict[str, Any]],
    per_item: dict[str, dict[str, Any]],
    unanimous_ids: set[str],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for bid in sorted(EXPECTED_IDS):
        meta = mapping[bid]
        iid = meta["item_id"]
        assert meta["verifier_v2"] == "ACCEPT", f"{bid}/{iid}: blind_key verifier_v2 != ACCEPT"
        rec_p = per_item[iid]
        assert rec_p["verifier_v2"] == "ACCEPT", f"{bid}/{iid}: per_item verifier_v2 != ACCEPT"
        ev = eval_items[iid]
        inv_runtime = compile_inventory_v2(ev["text"])
        inv_atoms = [b.atom for b in inv_runtime]
        rt_dups = {a: c for a, c in Counter(inv_atoms).items() if c > 1}
        pa = rec_p.get("parsed_answer")
        ast_atoms = [a for n in pa.get("nodes", []) for a in n.get("atoms", [])] if isinstance(pa, dict) else []
        ast_dups = {a: c for a, c in Counter(ast_atoms).items() if c > 1}

        if bid in unanimous_ids:
            source_status = "pre_adjudication_unanimous"
            final_t1 = dict(s1[bid]["t1"])
            final_t2 = dict(s1[bid]["t2"])
            adj_info = None
        else:
            source_status = "adjudicated_v2"
            final_t1 = dict(adj[bid]["t1"])
            final_t2 = dict(adj[bid]["t2"])
            adj_info = {
                "disagreement_scope": adj[bid]["disagreement_scope"],
                "pattern_flag": adj[bid]["pattern_flag"],
                "adj_rule_cited": adj[bid]["adj_rule_cited"],
                "adj_rationale": adj[bid]["adj_rationale"],
            }

        merged.append(
            {
                "blind_id": bid,
                "item_id": iid,
                "dataset": meta["dataset"],
                "task": meta["task"],
                "source_record_id": meta["source_record_id"],
                "model": meta["model"],
                "in_human_100": bool(meta["in_human_100"]),
                "verifier_v2": meta["verifier_v2"],
                "verifier_v1": meta["verifier_v1"],
                "verifier_v2_r17_legacy": meta["verifier_v2_r17_legacy"],
                "schema_only": meta["schema_only"],
                "self_check": meta["self_check"],
                "has_repeat_atom_metadata": bool(meta["has_repeat_atom"]),
                "repeat_atoms_metadata": list(meta["repeat_atoms"]),
                "has_repeat_atom_runtime_v2": bool(rt_dups),
                "repeat_atoms_runtime_v2": rt_dups,
                "has_repeat_atom_candidate_ast": bool(ast_dups),
                "repeat_atoms_candidate_ast": ast_dups,
                "n_boundaries_metadata": int(meta["n_boundaries"]),
                "n_boundaries_runtime_v2": len(inv_runtime),
                "gold_source": source_status,
                "s1_t1": dict(s1[bid]["t1"]),
                "s1_t2": dict(s1[bid]["t2"]),
                "s2_t1": dict(s2[bid]["t1"]),
                "s2_t2": dict(s2[bid]["t2"]),
                "final_t1": final_t1,
                "final_t2": final_t2,
                "adjudication_v2": adj_info,
                "s1_notes": s1[bid]["annotator_notes"],
                "s2_notes": s2[bid]["annotator_notes"],
                "source_sentence": s1[bid]["source_sentence"],
                "candidate_ast_json": s1[bid]["candidate_ast_json"],
            }
        )
    return merged


def _summarize_lens(records: list[dict[str, Any]], t1_key: str, t2_key: str) -> dict[str, Any]:
    t1_vals = [bool(r[t1_key]["overall_faithful"]) for r in records]
    t2_vals = [bool(r[t2_key]["overall_faithful"]) for r in records]
    return {
        "n": len(records),
        "track1": compute_ppv_block(sum(t1_vals), len(t1_vals)),
        "track2": compute_ppv_block(sum(t2_vals), len(t2_vals)),
        "cross_track_cells": compute_cross_track_cells(t1_vals, t2_vals),
    }


def _failure_mode_breakdown(merged: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for track in ("t1", "t2"):
        fkey = f"final_{track}"
        total_unfaithful = sum(1 for r in merged if not r[fkey]["overall_faithful"])
        unanimous_unfaithful = sum(
            1
            for r in merged
            if r["gold_source"] == "pre_adjudication_unanimous" and not r[fkey]["overall_faithful"]
        )
        adjudicated_unfaithful = total_unfaithful - unanimous_unfaithful
        by_defect: dict[str, Any] = {}
        for d in DEFECT_DIMS:
            all_ids = [r["blind_id"] for r in merged if r[fkey][d]]
            unan_ids = [
                r["blind_id"]
                for r in merged
                if r["gold_source"] == "pre_adjudication_unanimous" and r[fkey][d]
            ]
            adj_ids = [
                r["blind_id"]
                for r in merged
                if r["gold_source"] == "adjudicated_v2" and r[fkey][d]
            ]
            by_defect[d] = {
                "total": len(all_ids),
                "from_unanimous": len(unan_ids),
                "from_adjudicated_v2": len(adj_ids),
                "blind_ids": all_ids,
            }
        out[track] = {
            "total_unfaithful_items": total_unfaithful,
            "from_unanimous_items": unanimous_unfaithful,
            "from_adjudicated_v2_items": adjudicated_unfaithful,
            "defect_counts_non_exclusive": by_defect,
        }
    return out


def _build_audit_notes(adj_v2: dict[str, dict[str, Any]]) -> dict[str, Any]:
    missing_rationale = sorted(
        bid for bid, r in adj_v2.items() if not r["adj_rationale"].strip()
    )
    role_swap_items: list[dict[str, Any]] = []
    for bid in sorted(adj_v2):
        r = adj_v2[bid]
        if r["t1"]["role_swap"] or r["t2"]["role_swap"]:
            role_swap_items.append(
                {
                    "blind_id": bid,
                    "disagreement_scope": r["disagreement_scope"],
                    "adj_t1_role_swap": r["t1"]["role_swap"],
                    "adj_t2_role_swap": r["t2"]["role_swap"],
                    "adj_t1_overall_faithful": r["t1"]["overall_faithful"],
                    "adj_t2_overall_faithful": r["t2"]["overall_faithful"],
                    "adj_rule_cited": r["adj_rule_cited"],
                    "adj_rationale": r["adj_rationale"],
                }
            )
    return {
        "human_judgments_modified": False,
        "missing_adj_rationale_count": len(missing_rationale),
        "missing_adj_rationale_blind_ids": missing_rationale,
        "role_swap_true_in_v2_count": len(role_swap_items),
        "role_swap_true_in_v2_note": (
            "6 items in v2 carry adj_t1_role_swap=true & adj_t2_role_swap=true without altering "
            "human labels: Q002 explicitly writes 'wrong agent span selected, not A/B swap' [translated from Chinese note]; Q004 and Q030 are "
            "defect_subtype_only items where S1 & S2 already agreed overall_faithful=false; "
            "Q013, Q014, and Q050 are S1=T vs S2=F disagreements involving passive/agent-phrase "
            "uncertainty (Q013/Q050 also lack adj_rationale)."
        ),
        "role_swap_true_in_v2_items": role_swap_items,
        "option_b_bias_disclosure": (
            "Pure 63-item v2=ACCEPT design without v2=REJECT decoys carries acceptance-rate "
            "expectation bias risk (may systematically overestimate PPV). FPR/FNR/recall/"
            "specificity/accuracy are unidentifiable and strictly excluded."
        ),
    }


def run_eval() -> dict[str, Any]:
    hashes = _verify_input_hashes()
    s1 = _load_annotator_csv(PATHS["s1_raw"], "S1")
    s2 = _load_annotator_csv(PATHS["s2_raw"], "S2")
    adj_v2 = _load_adjudication_csv(PATHS["adj_v2"], "adjudication_v2")
    adj_v1 = _load_adjudication_csv(PATHS["adj_v1"], "adjudication_v1")

    blind_key = json.loads(PATHS["blind_key"].read_text(encoding="utf-8"))
    mapping = blind_key["mapping"]
    assert set(mapping.keys()) == EXPECTED_IDS, "blind_key mapping IDs mismatch"
    assert blind_key["n_items"] == 63

    # Verify identical stimulus text/AST across S1 and S2
    for bid in sorted(EXPECTED_IDS):
        assert s1[bid]["source_sentence"] == s2[bid]["source_sentence"], f"{bid}: source_sentence mismatch"
        assert s1[bid]["candidate_ast_json"] == s2[bid]["candidate_ast_json"], f"{bid}: candidate_ast_json mismatch"

    # Identify exact pre-adjudication unanimous vs disagreement partition
    unanimous_ids: set[str] = set()
    disagreement_ids: set[str] = set()
    for bid in sorted(EXPECTED_IDS):
        same = all(
            s1[bid][t][d] == s2[bid][t][d]
            for t in ("t1", "t2")
            for d in TRACK_DIMS
        )
        if same:
            unanimous_ids.add(bid)
        else:
            disagreement_ids.add(bid)

    assert len(unanimous_ids) == 29, f"Expected 29 unanimous items, got {len(unanimous_ids)}"
    assert len(disagreement_ids) == 34, f"Expected 34 disagreement items, got {len(disagreement_ids)}"
    assert set(adj_v2.keys()) == disagreement_ids, "adjudication_v2 IDs != disagreement_ids"
    assert set(adj_v1.keys()) == disagreement_ids, "adjudication_v1 IDs != disagreement_ids"
    assert unanimous_ids.isdisjoint(disagreement_ids)
    assert len(unanimous_ids | disagreement_ids) == 63

    eval_items = _load_jsonl_by_id(PATHS["eval_250"])
    per_item = _load_jsonl_by_id(PATHS["per_item"])

    merged = _build_merged_records(
        s1=s1,
        s2=s2,
        adj=adj_v2,
        mapping=mapping,
        eval_items=eval_items,
        per_item=per_item,
        unanimous_ids=unanimous_ids,
    )
    assert len(merged) == 63

    # Build v1-merged solely for descriptive sensitivity audit
    merged_v1 = _build_merged_records(
        s1=s1,
        s2=s2,
        adj=adj_v1,
        mapping=mapping,
        eval_items=eval_items,
        per_item=per_item,
        unanimous_ids=unanimous_ids,
    )

    # Pre-adjudication IAA (n=63)
    s1_t1 = [bool(r["s1_t1"]["overall_faithful"]) for r in merged]
    s2_t1 = [bool(r["s2_t1"]["overall_faithful"]) for r in merged]
    s1_t2 = [bool(r["s1_t2"]["overall_faithful"]) for r in merged]
    s2_t2 = [bool(r["s2_t2"]["overall_faithful"]) for r in merged]

    unanimous_recs = [r for r in merged if r["gold_source"] == "pre_adjudication_unanimous"]
    unanimous_cells = compute_cross_track_cells(
        [bool(r["final_t1"]["overall_faithful"]) for r in unanimous_recs],
        [bool(r["final_t2"]["overall_faithful"]) for r in unanimous_recs],
    )

    # 4-lens PPV
    ppv_four_lenses = {
        "adjudicated_full_63": _summarize_lens(merged, "final_t1", "final_t2"),
        "pre_adjudication_unanimous_29": _summarize_lens(unanimous_recs, "final_t1", "final_t2"),
        "raw_s1_only_63": _summarize_lens(merged, "s1_t1", "s1_t2"),
        "raw_s2_only_63": _summarize_lens(merged, "s2_t1", "s2_t2"),
    }

    # self_check=REJECT subset
    sc_reject_items = [r for r in merged if r["self_check"] != "ACCEPT"]
    assert len(sc_reject_items) == 5, f"Expected 5 self_check!=ACCEPT items, got {len(sc_reject_items)}"
    sc_reject_detail = [
        {
            "blind_id": r["blind_id"],
            "item_id": r["item_id"],
            "dataset": r["dataset"],
            "self_check": r["self_check"],
            "verifier_v1": r["verifier_v1"],
            "verifier_v2": r["verifier_v2"],
            "in_human_100": r["in_human_100"],
            "gold_source": r["gold_source"],
            "final_t1_faithful": r["final_t1"]["overall_faithful"],
            "final_t1_defects": _active_defects(r["final_t1"]),
            "final_t2_faithful": r["final_t2"]["overall_faithful"],
            "final_t2_defects": _active_defects(r["final_t2"]),
            "adj_rule_cited": r["adjudication_v2"]["adj_rule_cited"] if r["adjudication_v2"] else None,
            "adj_rationale": r["adjudication_v2"]["adj_rationale"] if r["adjudication_v2"] else None,
        }
        for r in sc_reject_items
    ]

    # human_100 overlap (24) vs new sentences (39)
    overlap_recs = [r for r in merged if r["in_human_100"]]
    new_recs = [r for r in merged if not r["in_human_100"]]
    assert len(overlap_recs) == 24 and len(new_recs) == 39, (
        f"Unexpected overlap split: {len(overlap_recs)} vs {len(new_recs)}"
    )

    # Repeat atom double check
    meta_rep = [r["blind_id"] for r in merged if r["has_repeat_atom_metadata"]]
    rt_rep = [
        {
            "blind_id": r["blind_id"],
            "item_id": r["item_id"],
            "verifier_v1": r["verifier_v1"],
            "verifier_v2": r["verifier_v2"],
            "repeat_atoms_runtime_v2": r["repeat_atoms_runtime_v2"],
            "final_t1_faithful": r["final_t1"]["overall_faithful"],
            "final_t2_faithful": r["final_t2"]["overall_faithful"],
            "gold_source": r["gold_source"],
        }
        for r in merged
        if r["has_repeat_atom_runtime_v2"]
    ]
    ast_rep = [r["blind_id"] for r in merged if r["has_repeat_atom_candidate_ast"]]

    # v1 vs v2 descriptive comparison
    v1_lens = _summarize_lens(merged_v1, "final_t1", "final_t2")
    v2_lens = ppv_four_lenses["adjudicated_full_63"]
    changed_overall_items = []
    for r1, r2 in zip(merged_v1, merged):
        if (
            r1["final_t1"]["overall_faithful"] != r2["final_t1"]["overall_faithful"]
            or r1["final_t2"]["overall_faithful"] != r2["final_t2"]["overall_faithful"]
        ):
            changed_overall_items.append(
                {
                    "blind_id": r2["blind_id"],
                    "item_id": r2["item_id"],
                    "v1_t1_faithful": r1["final_t1"]["overall_faithful"],
                    "v2_t1_faithful": r2["final_t1"]["overall_faithful"],
                    "v1_t2_faithful": r1["final_t2"]["overall_faithful"],
                    "v2_t2_faithful": r2["final_t2"]["overall_faithful"],
                    "v1_t2_defects": _active_defects(r1["final_t2"]),
                    "v2_t2_defects": _active_defects(r2["final_t2"]),
                }
            )
    changed_any_bool_items = [
        r2["blind_id"]
        for r1, r2 in zip(merged_v1, merged)
        if r1["final_t1"] != r2["final_t1"] or r1["final_t2"] != r2["final_t2"]
    ]

    # Per-dataset descriptive breakdown
    by_dataset: dict[str, Any] = {}
    for ds in sorted({r["dataset"] for r in merged}):
        ds_recs = [r for r in merged if r["dataset"] == ds]
        by_dataset[ds] = _summarize_lens(ds_recs, "final_t1", "final_t2")

    summary: dict[str, Any] = {
        "schema_version": "stage4b_qwen38_accept63_eval_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": blind_key["model"],
        "design": "Option B pure v2=ACCEPT (n=63, no v2=REJECT decoys)",
        "unidentifiable_metrics_excluded": ["FPR", "FNR", "recall", "specificity", "accuracy"],
        "scipy_cross_check_enabled": scipy_stats is not None,
        "input_sha256": hashes,
        "counts": {
            "total_items": 63,
            "pre_adjudication_unanimous": len(unanimous_ids),
            "adjudicated_v2": len(disagreement_ids),
            "human_100_overlap": len(overlap_recs),
            "new_sentences_non_overlap": len(new_recs),
            "self_check_accept": 63 - len(sc_reject_items),
            "self_check_reject": len(sc_reject_items),
            "verifier_v1_accept": sum(1 for r in merged if r["verifier_v1"] == "ACCEPT"),
            "verifier_v1_fail_ambiguous": sum(1 for r in merged if r["verifier_v1"] == "FAIL-AMBIGUOUS"),
        },
        "pre_adjudication_iaa_n63": {
            "track1": compute_binary_iaa(s1_t1, s2_t1),
            "track2": compute_binary_iaa(s1_t2, s2_t2),
            "unanimous_29_cross_track_cells": unanimous_cells,
        },
        "ppv_four_lenses": ppv_four_lenses,
        "subsets": {
            "self_check_reject_but_v2_accept": {
                "n": len(sc_reject_detail),
                "track1_faithful_count": sum(1 for x in sc_reject_detail if x["final_t1_faithful"]),
                "track2_faithful_count": sum(1 for x in sc_reject_detail if x["final_t2_faithful"]),
                "items": sc_reject_detail,
            },
            "human_100_overlap_descriptive": {
                "note": "Descriptive split only; no strong significance claim.",
                "overlap_24_new_27b_ast": _summarize_lens(overlap_recs, "final_t1", "final_t2"),
                "new_39_sentences": _summarize_lens(new_recs, "final_t1", "final_t2"),
            },
            "by_dataset_descriptive": by_dataset,
        },
        "repeat_atom_audit": {
            "metadata_has_repeat_atom_count": len(meta_rep),
            "metadata_has_repeat_atom_blind_ids": meta_rep,
            "runtime_compile_inventory_v2_count": len(rt_rep),
            "runtime_compile_inventory_v2_items": rt_rep,
            "candidate_ast_duplicate_atom_count": len(ast_rep),
            "candidate_ast_duplicate_atom_blind_ids": ast_rep,
            "protocol_reconciliation_note": (
                "Matches protocol Section 1: runtime compile_inventory_v2 yields 1/63 "
                "(CliniFact/0b632bdbe590, Q049, HAS_AGENT=2, HAS_THEME=2, v1=FAIL-AMBIGUOUS -> "
                "v2=ACCEPT), whereas legacy metadata has_repeat_atom yields 0/63."
            ),
        },
        "failure_mode_breakdown_full63": _failure_mode_breakdown(merged),
        "sensitivity_v1_vs_v2_audit": {
            "note": "Descriptive audit comparison only; v2 (cf0466e8...) is the primary adjudicated gold.",
            "v1_sha256": hashes["adj_v1"],
            "v2_sha256": hashes["adj_v2"],
            "v1_full63": v1_lens,
            "v2_full63": v2_lens,
            "items_with_any_bool_change_count": len(changed_any_bool_items),
            "items_with_any_bool_change_blind_ids": changed_any_bool_items,
            "items_with_overall_faithful_change": changed_overall_items,
        },
        "audit_notes": _build_audit_notes(adj_v2),
    }

    _assert_no_forbidden_keys(summary)

    # Atomic writes
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_summary = PATHS["out_summary"].with_name(".stage4b_summary.json.tmp")
    tmp_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp_summary.replace(PATHS["out_summary"])

    tmp_merged = PATHS["out_merged"].with_name(".stage4b_merged_63items.jsonl.tmp")
    tmp_merged.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged),
        encoding="utf-8",
    )
    tmp_merged.replace(PATHS["out_merged"])

    summary["output_sha256"] = {
        "stage4b_summary.json": _sha256_file(PATHS["out_summary"]),
        "stage4b_merged_63items.jsonl": _sha256_file(PATHS["out_merged"]),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4b Qwen3.8-27B v2=ACCEPT PPV evaluation")
    parser.parse_args()
    summary = run_eval()
    print(json.dumps(summary["output_sha256"], indent=2))
    print("T1 IAA:", summary["pre_adjudication_iaa_n63"]["track1"])
    print("T2 IAA:", summary["pre_adjudication_iaa_n63"]["track2"])
    print("Unanimous 29 cells:", summary["pre_adjudication_iaa_n63"]["unanimous_29_cross_track_cells"])
    for lens_name, lens in summary["ppv_four_lenses"].items():
        print(
            f"PPV [{lens_name}]: "
            f"T1={lens['track1']['k_faithful']}/{lens['track1']['n_total']} ({lens['track1']['ppv_pct']}%) "
            f"W={lens['track1']['wilson_95ci_pct']} CP={lens['track1']['clopper_pearson_95ci_pct']} | "
            f"T2={lens['track2']['k_faithful']}/{lens['track2']['n_total']} ({lens['track2']['ppv_pct']}%) "
            f"W={lens['track2']['wilson_95ci_pct']} CP={lens['track2']['clopper_pearson_95ci_pct']}"
        )


if __name__ == "__main__":
    main()
