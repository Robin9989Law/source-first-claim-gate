#!/usr/bin/env python3
"""Post-lock exploratory 4-annotator comparison for Stage 4a human_100 (A1, A2, N1, N2).

Read-only with respect to all locked outputs (`metrics_locked.json`, `human_100_gold.jsonl`,
`long_table_human100_t{1,2}.jsonl`, and raw annotator CSVs). Writes only:
  outputs/stage4_human_100/reannotation_n1_n2/reannotation_4way_summary.json

Uses strictly relative repository paths so the script is reproducible from any checkout.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_CALC_ROOT = HERE.parent
REPO_ROOT = REPO_CALC_ROOT.parent

STAGE4_DIR = REPO_ROOT / "outputs" / "stage4_human_100"
FINAL_ANN_DIR = STAGE4_DIR / "final_annotations"
REANN_DIR = STAGE4_DIR / "reannotation_n1_n2"
EVAL_STATS_DIR = STAGE4_DIR / "eval_stats_results"

PATHS = {
    "a1_csv": FINAL_ANN_DIR / "human_100_blind_annotator1_r2.csv",
    "a2_csv": FINAL_ANN_DIR / "human_100_blind_annotator2_r3.csv",
    "n1_csv": REANN_DIR / "stage4a_reann_n1_raw.csv",
    "n2_csv": REANN_DIR / "stage4a_reann_n2_raw.csv",
    "gold_jsonl": STAGE4_DIR / "human_100_gold.jsonl",
    "blind_key_json": STAGE4_DIR / "human_100_blind_key_resolved.json",
    "long_t1_jsonl": EVAL_STATS_DIR / "long_table_human100_t1.jsonl",
    "long_t2_jsonl": EVAL_STATS_DIR / "long_table_human100_t2.jsonl",
    "metrics_locked_json": EVAL_STATS_DIR / "metrics_locked.json",
    "out_json": REANN_DIR / "reannotation_4way_summary.json",
}

EXPECTED_SHA256 = {
    "n1_csv": "eb26df0826c64e6f9fa9062c39a817d14f9da7dc19242a864baf1720165883c4",
    "n2_csv": "1f0cd07bf2d9422be6f68adc61ce6aa769e62fbd3a9ab45a7b0ca5b04c3660e6",
    "metrics_locked_json": "0fcfb56b3e8441f31dd24830666c5575295b8cb0a7a597a77f14b12664bf3fc3",
}

ARMS: tuple[str, ...] = ("v2", "self_check", "cross_judge", "majority_vote", "schema_only")
ANNOTATORS: tuple[str, ...] = ("A1", "A2", "N1", "N2")
DEFECT_DIMS: tuple[str, ...] = ("omission", "collapse", "role_swap", "extra_atom", "ambiguous")
TRACK_DIMS: tuple[str, ...] = (*DEFECT_DIMS, "overall_faithful")
NO_AMB_DEFECTS: tuple[str, ...] = ("omission", "collapse", "role_swap", "extra_atom")


def _load_stage4_module() -> Any:
    path = HERE / "stage4_human_eval.py"
    spec = importlib.util.spec_from_file_location("stage4_human_eval_4way", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stage4_human_eval_4way"] = mod
    spec.loader.exec_module(mod)
    return mod


STAGE4 = _load_stage4_module()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _parse_bool(raw: str, *, ctx: str) -> bool:
    s = raw.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    raise ValueError(f"{ctx}: invalid boolean {raw!r}")


def _load_annotator_csv(path: Path, name: str) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 200, f"{name}: expected 200 rows, got {len(rows)}"
    expected_cols = list(STAGE4.BLIND_CSV_COLUMNS)
    assert reader.fieldnames == expected_cols, (
        f"{name}: column mismatch {reader.fieldnames} != {expected_cols}"
    )
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = row["blind_id"].strip()
        assert bid not in out, f"{name}: duplicate blind_id {bid}"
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
                rec[track][dim] = _parse_bool(row[col], ctx=f"{name}:{bid}:{col}")
        out[bid] = rec
    expected_ids = {f"H{i:03d}" for i in range(1, 201)}
    assert set(out.keys()) == expected_ids, f"{name}: blind_id set != H001..H200"
    return out


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _fleiss_kappa_binary(ratings: list[list[bool]]) -> dict[str, Any]:
    """Binary Fleiss's kappa for N subjects each rated by k raters."""
    n = len(ratings)
    assert n > 0
    k = len(ratings[0])
    assert k >= 2 and all(len(r) == k for r in ratings)
    total_pos = 0
    p_i_sum = 0.0
    for r in ratings:
        n1 = sum(1 for v in r if v)
        n0 = k - n1
        total_pos += n1
        p_i_sum += (n1 * (n1 - 1) + n0 * (n0 - 1)) / (k * (k - 1))
    p_bar = p_i_sum / n
    p1 = total_pos / (n * k)
    p0 = 1.0 - p1
    p_e = p1 * p1 + p0 * p0
    denom = 1.0 - p_e
    kappa = None if abs(denom) <= 1e-12 else (p_bar - p_e) / denom
    return {
        "n": n,
        "k": k,
        "p_yes": round(p1, 6),
        "p_bar": round(p_bar, 6),
        "p_e": round(p_e, 6),
        "fleiss_kappa": round(kappa, 6) if kappa is not None else None,
    }


def _confusion_metrics(preds: list[bool], golds: list[bool]) -> dict[str, Any]:
    assert len(preds) == len(golds)
    n = len(golds)
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    acc = (tp + tn) / n if n else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else None
    tpr = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (tp + fn) if (tp + fn) else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    bacc = 0.5 * (tpr + tnr) if (tpr is not None and tnr is not None) else None
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "n": n,
        "pos": tp + fn,
        "pred_pos": tp + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 6),
        "ppv": round(ppv, 6) if ppv is not None else None,
        "tpr": round(tpr, 6) if tpr is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "fnr": round(fnr, 6) if fnr is not None else None,
        "f1": round(f1, 6),
        "balanced_accuracy": round(bacc, 6) if bacc is not None else None,
        "mcc": round(mcc, 6),
        "accept_rate": round((tp + fp) / n, 6) if n else 0.0,
    }


def _extract_ast_structural_flags(ast_json_str: str) -> dict[str, Any]:
    """Classify candidate AST evidence overlap / duplicate-atom structure."""
    try:
        obj = json.loads(ast_json_str)
    except json.JSONDecodeError:
        return {"parsed_ok": False, "has_nodes": False}
    if not isinstance(obj, dict) or not isinstance(obj.get("nodes"), list):
        return {"parsed_ok": False, "has_nodes": False}
    nodes = obj["nodes"]
    if not nodes:
        return {"parsed_ok": True, "has_nodes": False}

    evs = [str(nd.get("evidence", "")).strip().lower() for nd in nodes]
    non_empty_evs = [e for e in evs if e]
    ident_ev_dup = len(non_empty_evs) > len(set(non_empty_evs))

    atom_list: list[str] = []
    for nd in nodes:
        atoms = nd.get("atoms", [])
        if isinstance(atoms, list):
            atom_list.extend(str(a).strip() for a in atoms if str(a).strip())
    dup_atom = len(atom_list) > len(set(atom_list))

    substr_overlap = False
    for i in range(len(non_empty_evs)):
        for j in range(i + 1, len(non_empty_evs)):
            a, b = non_empty_evs[i], non_empty_evs[j]
            if a and b and a != b and (a in b or b in a):
                substr_overlap = True
                break
        if substr_overlap:
            break

    return {
        "parsed_ok": True,
        "has_nodes": True,
        "n_nodes": len(nodes),
        "ident_evidence_multi_node": ident_ev_dup,
        "duplicate_atom": dup_atom,
        "substring_evidence_overlap": substr_overlap,
        "dup_atom_or_substr_overlap": dup_atom or substr_overlap,
    }


def _pairwise_block(
    ann_data: dict[str, dict[str, dict[str, Any]]],
    bids: list[str],
    track: str,
    dim: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for a, b in itertools.combinations(ANNOTATORS, 2):
        va = [ann_data[a][bid][track][dim] for bid in bids]
        vb = [ann_data[b][bid][track][dim] for bid in bids]
        iaa = STAGE4.compute_binary_iaa(va, vb)
        iaa["mcnemar_exact_p"] = round(_exact_mcnemar_two_sided(iaa["n10"], iaa["n01"]), 8)
        out[f"{a}_vs_{b}"] = iaa
    return out


def _no_amb_faithful(rec: dict[str, Any], track: str) -> bool:
    return not any(rec[track][d] for d in NO_AMB_DEFECTS)


def main() -> None:
    # 1. Verify verbatim SHA-256 hashes of inputs.
    sha_actual = {}
    for key, expected in EXPECTED_SHA256.items():
        actual = _sha256_file(PATHS[key])
        assert actual == expected, f"SHA-256 mismatch for {key}: {actual} != {expected}"
        sha_actual[key] = actual

    # 2. Load all four annotators.
    ann: dict[str, dict[str, dict[str, Any]]] = {
        "A1": _load_annotator_csv(PATHS["a1_csv"], "A1"),
        "A2": _load_annotator_csv(PATHS["a2_csv"], "A2"),
        "N1": _load_annotator_csv(PATHS["n1_csv"], "N1"),
        "N2": _load_annotator_csv(PATHS["n2_csv"], "N2"),
    }
    all_bids = sorted(f"H{i:03d}" for i in range(1, 201))

    # 3. Assert exact template parity across all 4 annotators on H001..H200.
    ref = ann["A1"]
    for name in ("A2", "N1", "N2"):
        for bid in all_bids:
            assert ann[name][bid]["source_sentence"] == ref[bid]["source_sentence"], (
                f"source_sentence mismatch for {name} {bid}"
            )
            assert ann[name][bid]["candidate_ast_json"] == ref[bid]["candidate_ast_json"], (
                f"candidate_ast_json mismatch for {name} {bid}"
            )

    # 4. Assert 800/800 internal 6-column consistency (and 1600/1600 annotator-track checks).
    ann_rows_ok = 0
    ann_track_ok = 0
    for name in ANNOTATORS:
        for bid in all_bids:
            row_ok = True
            for track in ("t1", "t2"):
                any_defect = any(ann[name][bid][track][d] for d in DEFECT_DIMS)
                expected_faith = not any_defect
                actual_faith = ann[name][bid][track]["overall_faithful"]
                assert actual_faith == expected_faith, (
                    f"Internal consistency failed for {name}:{bid}:{track}: "
                    f"overall_faithful={actual_faith} vs not any(defects)={expected_faith}"
                )
                ann_track_ok += 1
            if row_ok:
                ann_rows_ok += 1
    assert ann_rows_ok == 800
    assert ann_track_ok == 1600

    # 5. Load gold, blind key, long tables, and metrics_locked.json.
    gold_rows = _load_jsonl(PATHS["gold_jsonl"])
    assert len(gold_rows) == 200
    gold_by_bid = {r["blind_id"]: r for r in gold_rows}
    assert set(gold_by_bid.keys()) == set(all_bids)

    metrics_locked = json.loads(PATHS["metrics_locked_json"].read_text(encoding="utf-8"))

    # Collapse long tables (6 rows per (item_id, model)) back to 200 unique records per track.
    def _load_records_by_bid(long_path: Path) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], bool]]:
        rows = _load_jsonl(long_path)
        assert len(rows) == 1200
        rec_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        correct_by_arm_key: dict[tuple[str, str, str], bool] = {}
        for r in rows:
            k = (r["item_id"], r["model"])
            correct_by_arm_key[(r["arm"], k[0], k[1])] = bool(r["correct"])
            if k not in rec_by_key:
                rec_by_key[k] = r
        assert len(rec_by_key) == 200
        by_bid: dict[str, dict[str, Any]] = {}
        for bid in all_bids:
            g = gold_by_bid[bid]
            k = (g["item_id"], g["model"])
            assert k in rec_by_key, f"Missing record for {bid} {k}"
            by_bid[bid] = rec_by_key[k]
        # Verify internal consistency between long_table correct flag and gold_by_bid.
        return by_bid, {
            k: correct_by_arm_key[("v2", k[0], k[1])] for k in rec_by_key
        }

    recs_t1, _ = _load_records_by_bid(PATHS["long_t1_jsonl"])
    recs_t2, _ = _load_records_by_bid(PATHS["long_t2_jsonl"])

    # Determine valid_179 (matches stage4_human_eval._is_parsed_ast_ok) and valid_180.
    valid_179_bids = [bid for bid in all_bids if STAGE4._is_parsed_ast_ok(recs_t1[bid])]
    valid_180_bids = [
        bid
        for bid in all_bids
        if isinstance(recs_t1[bid].get("parsed_answer"), dict)
        and isinstance(recs_t1[bid]["parsed_answer"].get("nodes"), list)
        and len(recs_t1[bid]["parsed_answer"]["nodes"]) > 0
    ]
    assert len(valid_179_bids) == 179, f"Expected 179 valid parsed ASTs, got {len(valid_179_bids)}"
    assert len(valid_180_bids) == 180, f"Expected 180 non-empty ASTs, got {len(valid_180_bids)}"

    # Binary arm decisions on all 200 records.
    arm_preds: dict[str, dict[str, bool]] = {}
    for arm in ARMS:
        arm_preds[arm] = {
            bid: (STAGE4._arm_decision_binary(recs_t1[bid], arm) == "ACCEPT")
            for bid in all_bids
        }
    # Confirm t1 and t2 long tables encode identical arm decisions.
    for arm in ARMS:
        for bid in all_bids:
            d1 = STAGE4._arm_decision_binary(recs_t1[bid], arm)
            d2 = STAGE4._arm_decision_binary(recs_t2[bid], arm)
            assert d1 == d2, f"t1/t2 arm decision mismatch for {arm} {bid}: {d1} vs {d2}"

    # 6. Assert exact parity of ADJ_locked with metrics_locked.json!
    locked_parity_checks = []
    for track_key in ("t1", "t2"):
        golds = [bool(gold_by_bid[bid][track_key]["overall_faithful"]) for bid in all_bids]
        locked_arms = metrics_locked["tracks"][track_key]["arms"]
        for arm in ARMS:
            preds = [arm_preds[arm][bid] for bid in all_bids]
            got = _confusion_metrics(preds, golds)
            exp = locked_arms[arm]
            for fld in ("tp", "fp", "tn", "fn"):
                assert got[fld] == exp[fld], (
                    f"ADJ_locked parity mismatch {track_key}/{arm}/{fld}: got {got[fld]} != locked {exp[fld]}"
                )
            for fld in ("accuracy", "precision", "recall", "f1"):
                got_fld = "ppv" if fld == "precision" else ("tpr" if fld == "recall" else fld)
                assert abs((got[got_fld] or 0.0) - exp[fld]) <= 1e-6, (
                    f"ADJ_locked metric mismatch {track_key}/{arm}/{fld}: got {got[got_fld]} != locked {exp[fld]}"
                )
            locked_parity_checks.append(f"{track_key}/{arm}:OK")

    # 7. N1/N2 ambiguous structural root-cause analysis.
    ast_flags = {bid: _extract_ast_structural_flags(ref[bid]["candidate_ast_json"]) for bid in all_bids}
    ident_ev_bids = [bid for bid in all_bids if ast_flags[bid].get("ident_evidence_multi_node")]
    other_overlap_bids = [
        bid
        for bid in all_bids
        if (not ast_flags[bid].get("ident_evidence_multi_node"))
        and ast_flags[bid].get("dup_atom_or_substr_overlap")
    ]
    outside_bids = [
        bid
        for bid in all_bids
        if (not ast_flags[bid].get("ident_evidence_multi_node"))
        and (not ast_flags[bid].get("dup_atom_or_substr_overlap"))
    ]

    def _amb_breakdown(name: str) -> dict[str, Any]:
        amb_t1 = [bid for bid in all_bids if ann[name][bid]["t1"]["ambiguous"]]
        amb_t2 = [bid for bid in all_bids if ann[name][bid]["t2"]["ambiguous"]]
        assert amb_t1 == amb_t2, f"{name}: t1/t2 ambiguous sets differ"
        amb_set = set(amb_t1)
        gate_accepts = [bid for bid in all_bids if arm_preds["v2"][bid]]
        pure_amb_gate_rejects = [
            bid
            for bid in gate_accepts
            if ann[name][bid]["t1"]["ambiguous"]
            and not any(ann[name][bid]["t1"][d] for d in NO_AMB_DEFECTS)
        ]
        gate_accept_rejects = [
            bid for bid in gate_accepts if not ann[name][bid]["t1"]["overall_faithful"]
        ]
        return {
            "ambiguous_total": len(amb_t1),
            "ambiguous_rate": round(len(amb_t1) / 200, 6),
            "on_ident_evidence_multi_node": {
                "flagged": sum(1 for b in ident_ev_bids if b in amb_set),
                "total": len(ident_ev_bids),
            },
            "on_remaining_dup_atom_or_substr_overlap": {
                "flagged": sum(1 for b in other_overlap_bids if b in amb_set),
                "total": len(other_overlap_bids),
            },
            "outside_both_categories": {
                "flagged": sum(1 for b in outside_bids if b in amb_set),
                "total": len(outside_bids),
            },
            "gate_accept_total": len(gate_accepts),
            "gate_accept_rejected_t1": len(gate_accept_rejects),
            "gate_accept_pure_ambiguous_rejects_t1": len(pure_amb_gate_rejects),
            "gate_accept_pure_ambiguous_reject_ids": pure_amb_gate_rejects,
        }

    amb_root_cause = {
        "N1": _amb_breakdown("N1"),
        "N2": _amb_breakdown("N2"),
        "A1": _amb_breakdown("A1"),
        "A2": _amb_breakdown("A2"),
        "structural_bucket_counts": {
            "ident_evidence_multi_node": len(ident_ev_bids),
            "remaining_dup_atom_or_substr_overlap": len(other_overlap_bids),
            "outside_both": len(outside_bids),
        },
    }

    # 8. N2 early-row slips check (H056, H082).
    n2_slips = {}
    for bid in ("H056", "H082"):
        n2_slips[bid] = {
            "annotator_notes": ann["N2"][bid]["annotator_notes"],
            "t1": ann["N2"][bid]["t1"],
            "t2": ann["N2"][bid]["t2"],
            "ast_parsed_ok": ast_flags[bid]["parsed_ok"],
            "n_nodes": ast_flags[bid].get("n_nodes"),
            "A1_t1": ann["A1"][bid]["t1"],
            "A2_t1": ann["A2"][bid]["t1"],
            "ADJ_t1": gold_by_bid[bid]["t1"],
            "v2_decision": STAGE4._arm_decision_binary(recs_t1[bid], "v2"),
        }

    # 9. N1 vs N2 pairwise IAA across all 6 cols x 2 tracks.
    n1_vs_n2_all: dict[str, dict[str, Any]] = {"t1": {}, "t2": {}}
    n1_vs_n2_valid179: dict[str, dict[str, Any]] = {"t1": {}, "t2": {}}
    for track in ("t1", "t2"):
        for dim in TRACK_DIMS:
            v1 = [ann["N1"][bid][track][dim] for bid in all_bids]
            v2 = [ann["N2"][bid][track][dim] for bid in all_bids]
            iaa = STAGE4.compute_binary_iaa(v1, v2)
            iaa["mcnemar_exact_p"] = round(_exact_mcnemar_two_sided(iaa["n10"], iaa["n01"]), 8)
            n1_vs_n2_all[track][dim] = iaa

            v1v = [ann["N1"][bid][track][dim] for bid in valid_179_bids]
            v2v = [ann["N2"][bid][track][dim] for bid in valid_179_bids]
            iaav = STAGE4.compute_binary_iaa(v1v, v2v)
            iaav["mcnemar_exact_p"] = round(_exact_mcnemar_two_sided(iaav["n10"], iaav["n01"]), 8)
            n1_vs_n2_valid179[track][dim] = iaav

    # 10. 4x4 pairwise IAA + 4-annotator Fleiss's kappa (all_200 & valid_179).
    pairwise_overall = {
        "all_200": {
            "t1": _pairwise_block(ann, all_bids, "t1", "overall_faithful"),
            "t2": _pairwise_block(ann, all_bids, "t2", "overall_faithful"),
        },
        "valid_179": {
            "t1": _pairwise_block(ann, valid_179_bids, "t1", "overall_faithful"),
            "t2": _pairwise_block(ann, valid_179_bids, "t2", "overall_faithful"),
        },
    }
    # Also compute pairwise vs ADJ_locked for completeness.
    adj_vs_ann: dict[str, dict[str, Any]] = {"t1": {}, "t2": {}}
    for track in ("t1", "t2"):
        g_adj = [bool(gold_by_bid[bid][track]["overall_faithful"]) for bid in all_bids]
        for name in ANNOTATORS:
            va = [ann[name][bid][track]["overall_faithful"] for bid in all_bids]
            iaa = STAGE4.compute_binary_iaa(g_adj, va)
            iaa["mcnemar_exact_p"] = round(_exact_mcnemar_two_sided(iaa["n10"], iaa["n01"]), 8)
            adj_vs_ann[track][name] = iaa

    fleiss_4way: dict[str, dict[str, dict[str, Any]]] = {
        "all_200": {"t1": {}, "t2": {}},
        "valid_179": {"t1": {}, "t2": {}},
    }
    for cohort_name, bids in (("all_200", all_bids), ("valid_179", valid_179_bids)):
        for track in ("t1", "t2"):
            for dim in TRACK_DIMS:
                ratings = [[ann[name][bid][track][dim] for name in ANNOTATORS] for bid in bids]
                fleiss_4way[cohort_name][track][dim] = _fleiss_kappa_binary(ratings)

    # 11. noAmb comparison (positives before vs after dropping `ambiguous`).
    no_amb_shift: dict[str, dict[str, Any]] = {}
    for name in ANNOTATORS:
        no_amb_shift[name] = {}
        for track in ("t1", "t2"):
            orig_pos = sum(1 for bid in all_bids if ann[name][bid][track]["overall_faithful"])
            noamb_pos = sum(1 for bid in all_bids if _no_amb_faithful(ann[name][bid], track))
            no_amb_shift[name][track] = {
                "orig_faithful": orig_pos,
                "no_amb_faithful": noamb_pos,
                "delta": noamb_pos - orig_pos,
            }

    # 12. Build all 8 truth cohorts x 2 tracks x 5 arms.
    def _build_cohort_truths(track: str) -> list[tuple[str, list[tuple[str, bool]]]]:
        adj_pairs = [(bid, bool(gold_by_bid[bid][track]["overall_faithful"])) for bid in all_bids]
        n1_pairs = [(bid, ann["N1"][bid][track]["overall_faithful"]) for bid in all_bids]
        n2_pairs = [(bid, ann["N2"][bid][track]["overall_faithful"]) for bid in all_bids]
        n1_n2_agree = [
            (bid, ann["N1"][bid][track]["overall_faithful"])
            for bid in all_bids
            if ann["N1"][bid][track]["overall_faithful"] == ann["N2"][bid][track]["overall_faithful"]
        ]
        maj_drop_ties: list[tuple[str, bool]] = []
        maj_ties_false: list[tuple[str, bool]] = []
        n_ties = 0
        for bid in all_bids:
            votes = sum(1 for name in ANNOTATORS if ann[name][bid][track]["overall_faithful"])
            if votes >= 3:
                maj_drop_ties.append((bid, True))
                maj_ties_false.append((bid, True))
            elif votes <= 1:
                maj_drop_ties.append((bid, False))
                maj_ties_false.append((bid, False))
            else:
                n_ties += 1
                maj_ties_false.append((bid, False))
        assert len(maj_drop_ties) + n_ties == 200
        n1_noamb = [(bid, _no_amb_faithful(ann["N1"][bid], track)) for bid in all_bids]
        n2_noamb = [(bid, _no_amb_faithful(ann["N2"][bid], track)) for bid in all_bids]
        return [
            ("ADJ_locked", adj_pairs),
            ("N1", n1_pairs),
            ("N2", n2_pairs),
            ("N1_cap_N2", n1_n2_agree),
            ("4ann_ge3_4_drop_ties", maj_drop_ties),
            ("4ann_ge3_4_ties_to_F", maj_ties_false),
            ("N1_noAmb", n1_noamb),
            ("N2_noAmb", n2_noamb),
        ]

    exploratory_arms: dict[str, dict[str, Any]] = {"t1": {}, "t2": {}}
    tie_counts: dict[str, int] = {}
    for track in ("t1", "t2"):
        cohorts = _build_cohort_truths(track)
        for cohort_label, pairs in cohorts:
            bids = [b for b, _ in pairs]
            golds = [g for _, g in pairs]
            if cohort_label == "4ann_ge3_4_drop_ties":
                tie_counts[track] = 200 - len(bids)
            arm_metrics: dict[str, dict[str, Any]] = {}
            for arm in ARMS:
                preds = [arm_preds[arm][b] for b in bids]
                arm_metrics[arm] = _confusion_metrics(preds, golds)
            exploratory_arms[track][cohort_label] = {
                "n": len(bids),
                "pos": sum(1 for g in golds if g),
                "arms": arm_metrics,
            }

    # Check N1_cap_N2 and 4ann majority rankings cleanly for verification logging.
    summary = {
        "metadata": {
            "status": "post_lock_exploratory_robustness_check",
            "replaces_metrics_locked": False,
            "touches_holdout_63": False,
            "distinct_from_a1_a2": True,
            "distinct_from_stage4b_63_annotators": True,
            "inputs_sha256": sha_actual,
            "assertions": {
                "n_rows_per_annotator": 200,
                "template_parity_h001_h200": True,
                "internal_consistency_annotator_rows": f"{ann_rows_ok}/800",
                "internal_consistency_annotator_track_checks": f"{ann_track_ok}/1600",
                "adj_locked_parity_with_metrics_locked": locked_parity_checks,
                "valid_179_count": len(valid_179_bids),
                "valid_180_count": len(valid_180_bids),
            },
        },
        "ambiguous_root_cause": amb_root_cause,
        "n2_early_row_slips": n2_slips,
        "n1_vs_n2_iaa": {
            "all_200": n1_vs_n2_all,
            "valid_179": n1_vs_n2_valid179,
        },
        "pairwise_4x4_overall_faithful": pairwise_overall,
        "adj_locked_vs_annotators_all_200": adj_vs_ann,
        "fleiss_kappa_4way": fleiss_4way,
        "no_amb_positive_shift": no_amb_shift,
        "four_annotator_tie_counts": tie_counts,
        "exploratory_arm_comparison": exploratory_arms,
    }

    PATHS["out_json"].parent.mkdir(parents=True, exist_ok=True)
    PATHS["out_json"].write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Concise stdout summary.
    print("OK: all assertions passed.")
    print("Output:", PATHS["out_json"].relative_to(REPO_ROOT))
    print(
        f"N1 ambiguous: {amb_root_cause['N1']['ambiguous_total']}/200 "
        f"(ident_ev_multi_node={amb_root_cause['N1']['on_ident_evidence_multi_node']}, "
        f"remaining_dup_or_substr={amb_root_cause['N1']['on_remaining_dup_atom_or_substr_overlap']}, "
        f"outside={amb_root_cause['N1']['outside_both_categories']}, "
        f"pure_amb_gate_rejects={amb_root_cause['N1']['gate_accept_pure_ambiguous_rejects_t1']}/"
        f"{amb_root_cause['N1']['gate_accept_rejected_t1']})"
    )
    print(
        f"N2 ambiguous: {amb_root_cause['N2']['ambiguous_total']}/200 "
        f"(outside={amb_root_cause['N2']['outside_both_categories']})"
    )
    print(
        "Fleiss kappa (all_200 overall_faithful): "
        f"t1={fleiss_4way['all_200']['t1']['overall_faithful']['fleiss_kappa']}, "
        f"t2={fleiss_4way['all_200']['t2']['overall_faithful']['fleiss_kappa']}"
    )
    print(
        "Fleiss kappa (valid_179 overall_faithful): "
        f"t1={fleiss_4way['valid_179']['t1']['overall_faithful']['fleiss_kappa']}, "
        f"t2={fleiss_4way['valid_179']['t2']['overall_faithful']['fleiss_kappa']}"
    )
    print(
        f"N1 noAmb shift: t1 {no_amb_shift['N1']['t1']['orig_faithful']}->{no_amb_shift['N1']['t1']['no_amb_faithful']}, "
        f"t2 {no_amb_shift['N1']['t2']['orig_faithful']}->{no_amb_shift['N1']['t2']['no_amb_faithful']}"
    )


if __name__ == "__main__":
    main()
