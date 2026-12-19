#!/usr/bin/env python3
"""Reproducible Stage 4 4-way sensitivity, confusion-matrix, and Stage 3 cohort verifier.

Formalizes [LOCK-S5-7](a) in read-only mode against the frozen Stage 3 and Stage 4
artifacts without modifying or overwriting any locked output files.

Key responsibilities:
1. Recompute full confusion matrices (TP, FP, TN, FN, Precision/PPV, Recall/TPR,
   FPR, FNR, TNR, Accuracy, Balanced Accuracy, F1, MCC, Accept Rate) across all
   4 Stage 4 truth definitions (`adj_full`, `agreed`, `pure_a1_r2`, `pure_a2_r3`),
   both tracks (`t1`, `t2`), and all 4 record cohorts (`all`, `valid_ast_180`,
   `parsed_only_179`, `non_empty_inv_v2`), including `v2_r17_legacy` and
   `always_reject`.
2. Explicitly document and reconcile `valid_ast_180` (excludes 19 JSON parse
   failures + `H084` empty AST) vs `parsed_only_179` (additionally excludes `H136`,
   `CliniFact/aacd2e658a02` `Qwen2.5-7B-Instruct`, which has `len(nodes)=16` and
   `verifier_v2="FAIL-SCHEMA-AST"`).
3. Reproduce the `60/68` Track 1 disagreement adjudication breakdown, the `7`
   Track 2 monotonicity flips (`H004, H017, H031, H037, H041, H047, H062`), and
   per-model heterogeneity (`Qwen2.5-7B-Instruct` vs `Llama-3.1-8B-Instruct`).
4. Verify Stage 3 `eval_250` (`N=500`) and `eval_250_qwen38_27b` (`N=250`) cohort
   counts and accept rates across `all`, `parsed_only`, `valid_ast`, and
   `non_empty_inv_v2`.
5. Assert zero numeric drift against frozen `metrics_locked.json`,
   `sensitivity_cond_s4_3.json`, `eval_250/summary_diagnostics.json`, and
   `eval_250_qwen38_27b/summary_diagnostics.json`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_CALC_ROOT = HERE.parent
REPO_ROOT = REPO_CALC_ROOT.parent

if str(REPO_CALC_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_CALC_ROOT))

from implementation.plos_one_v2 import compile_inventory_v2  # noqa: E402


def _load_module(name: str, path: Path) -> Any:
    """Dynamically load a local Python module by explicit path."""
    if not path.is_file():
        raise FileNotFoundError(f"Required module file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


STAGE4 = _load_module("stage4_human_eval_for_cm", HERE / "stage4_human_eval.py")

ARMS_WITH_EXTRA: tuple[str, ...] = (
    "v2",
    "v1",
    "v2_r17_legacy",
    "self_check",
    "cross_judge",
    "majority_vote",
    "schema_only",
    "always_reject",
)

CORE_ARMS: tuple[str, ...] = tuple(STAGE4.ARMS)
BASELINES: tuple[str, ...] = ("self_check", "cross_judge", "majority_vote", "schema_only", "v1")
BOOT_BASELINES: tuple[str, ...] = ("self_check", "cross_judge", "majority_vote", "schema_only", "v1")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{idx}: expected JSON object")
            rows.append(obj)
    return rows


def _load_csv_by_blind_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        bid = str(row.get("blind_id", "")).strip()
        if not bid:
            raise ValueError(f"{path}: missing blind_id")
        if bid in out:
            raise ValueError(f"{path}: duplicate blind_id {bid}")
        out[bid] = row
    return out


def is_valid_ast_record(rec: dict[str, Any]) -> bool:
    """Return True iff parsed_answer is a dict with non-empty nodes (valid_ast_180 rule).

    Note: This retains `H136` (`CliniFact/aacd2e658a02`, `Qwen2.5-7B-Instruct`),
    which has `len(nodes) == 16` but `verifier_v2 == "FAIL-SCHEMA-AST"`.
    """
    pa = rec.get("parsed_answer")
    return isinstance(pa, dict) and isinstance(pa.get("nodes"), list) and len(pa["nodes"]) > 0


def is_parsed_only_record(rec: dict[str, Any]) -> bool:
    """Return True iff parsed_answer is not None and verifier_v2 != FAIL-SCHEMA-AST.

    Note: Matches `stage4_human_eval._is_parsed_ast_ok` (`parsed_only_179`),
    excluding both `H084` (empty AST) and `H136` (`len(nodes)=16`, `FAIL-SCHEMA-AST`).
    """
    return bool(STAGE4._is_parsed_ast_ok(rec))


def arm_decision_binary_extended(rec: dict[str, Any], arm: str) -> str:
    """Return binary decision ('ACCEPT', 'REJECT', or 'N/A_SINGLE_MODEL') for an arm."""
    if arm == "always_reject":
        return "REJECT"
    if arm == "v2_r17_legacy":
        return STAGE4.GPU_RUNNER.extract_binary_decision(rec["verifier_v2_r17_legacy"])
    return STAGE4._arm_decision_binary(rec, arm)


def compute_confusion_metrics(preds: list[bool], golds: list[bool]) -> dict[str, Any]:
    """Compute exact confusion matrix and derived binary classification metrics."""
    if len(preds) != len(golds):
        raise ValueError(f"Length mismatch: preds={len(preds)} vs golds={len(golds)}")
    n = len(golds)
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    acc = (tp + tn) / n if n > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    tnr = tn / (tn + fp) if (tn + fp) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (tp + fn) if (tp + fn) > 0 else None
    bal_acc = 0.5 * (tpr + tnr) if (tpr is not None and tnr is not None) else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else 0.0
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_pos": tp + fn,
        "pred_pos": tp + fp,
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "tpr": round(tpr, 6) if tpr is not None else None,
        "tnr": round(tnr, 6) if tnr is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "fnr": round(fnr, 6) if fnr is not None else None,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "mcc": round(mcc, 6),
        "accept_rate": round((tp + fp) / n, 6) if n > 0 else 0.0,
    }


def _score_cohort_arms(
    records: list[dict[str, Any]],
    truth_by_key: dict[tuple[str, str], bool],
    *,
    arms: tuple[str, ...] = ARMS_WITH_EXTRA,
) -> dict[str, dict[str, Any]]:
    golds = [truth_by_key[(r["item_id"], r["model"])] for r in records]
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        decisions = [arm_decision_binary_extended(r, arm) for r in records]
        valid_idx = [i for i, d in enumerate(decisions) if d != "N/A_SINGLE_MODEL"]
        if records and not valid_idx:
            out[arm] = {"status": "N/A_SINGLE_MODEL", "n": 0, "na_single_model_count": len(records)}
            continue
        v_preds = [decisions[i] == "ACCEPT" for i in valid_idx]
        v_golds = [golds[i] for i in valid_idx]
        out[arm] = compute_confusion_metrics(v_preds, v_golds)
    return out


def _compute_bootstrap_and_mcnemar(
    *,
    records: list[dict[str, Any]],
    truth_by_key: dict[tuple[str, str], bool],
    audit_stats_mod: Any,
    n_boot: int = 10000,
    seed: int = 202603,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run cluster bootstrap (by item_id) and McNemar-Bonferroni for v2 vs baselines."""
    long_rows = STAGE4.GPU_RUNNER.export_long_table_6arms(records, gold_truth_by_key=truth_by_key)
    with tempfile.TemporaryDirectory() as tmp_dir:
        lt_path = Path(tmp_dir) / "long_table.jsonl"
        STAGE4._atomic_write_jsonl(lt_path, long_rows)
        boot_out: dict[str, Any] = {}
        mc_out: dict[str, Any] = {}
        for base in BOOT_BASELINES:
            boot_res, boot_code = audit_stats_mod.run_cluster_bootstrap(
                input_path=lt_path,
                treatment="v2",
                control=base,
                expected_arms_raw=",".join(CORE_ARMS),
                n_boot=n_boot,
                seed=seed,
                alpha=0.05,
                margin=0.05,
                require_non_inferior=True,
            )
            boot_res["exit_code"] = boot_code
            boot_out[base] = boot_res

            b01 = 0
            b10 = 0
            for r in records:
                g_ok = truth_by_key[(r["item_id"], r["model"])]
                v_ok = (arm_decision_binary_extended(r, "v2") == "ACCEPT") == g_ok
                b_ok = (arm_decision_binary_extended(r, base) == "ACCEPT") == g_ok
                if (not b_ok) and v_ok:
                    b01 += 1
                elif b_ok and (not v_ok):
                    b10 += 1
            mc_out[base] = audit_stats_mod.run_mcnemar(
                b01=b01,
                b10=b10,
                input_path=None,
                alpha_raw="0.05",
                n_tests=len(BOOT_BASELINES),
                correction="bonferroni",
                alternative="two-sided",
            )
    return boot_out, mc_out


def _build_annotator_truth(
    blind_rows: dict[str, dict[str, str]],
    mapping: dict[str, dict[str, Any]],
    track: str,
) -> dict[tuple[str, str], bool]:
    col = f"{track}_overall_faithful"
    out: dict[tuple[str, str], bool] = {}
    for bid, meta in mapping.items():
        key = (str(meta["item_id"]), str(meta["model"]))
        out[key] = STAGE4.parse_strict_bool(blind_rows[bid][col], context=f"{bid}.{col}")
    return out


def _verify_arms_parity(
    recomputed: dict[str, dict[str, Any]],
    frozen_arms: dict[str, dict[str, Any]],
    *,
    label: str,
    errors: list[str],
) -> None:
    fields = ("n", "tp", "fp", "tn", "fn", "support_pos", "pred_pos", "accuracy", "balanced_accuracy", "tpr", "tnr", "precision", "recall", "f1", "accept_rate")
    for arm in CORE_ARMS:
        if arm not in frozen_arms:
            errors.append(f"{label}: missing arm {arm} in frozen artifact")
            continue
        r_m = recomputed[arm]
        f_m = frozen_arms[arm]
        for k in fields:
            if r_m.get(k) != f_m.get(k):
                errors.append(f"{label}.{arm}.{k}: recomputed={r_m.get(k)} != frozen={f_m.get(k)}")


def verify_stage4_and_stage3(
    *,
    repo_root: Path = REPO_ROOT,
    run_bootstrap: bool = False,
    n_boot: int = 10000,
    seed: int = 202603,
) -> dict[str, Any]:
    """Recompute all Stage 4 4-way sensitivity confusion matrices and verify Stage 3/4 parity."""
    gold_path = repo_root / "outputs" / "stage4_human_100" / "human_100_gold.jsonl"
    a1_path = repo_root / "outputs" / "stage4_human_100" / "round2_annotated" / "human_100_blind_annotator1_r2.csv"
    a2_path = repo_root / "outputs" / "stage4_human_100" / "round3_annotated" / "human_100_blind_annotator2_r3.csv"
    bkey_path = repo_root / "outputs" / "stage4_human_100" / "human_100_blind_key_resolved.json"
    locked_path = repo_root / "outputs" / "stage4_human_100" / "eval_stats_results" / "metrics_locked.json"
    sens_path = repo_root / "outputs" / "stage4_human_100" / "eval_stats_results" / "sensitivity_cond_s4_3.json"
    recs_250_path = repo_root / "outputs" / "eval_250" / "per_item_records.jsonl"
    diag_250_path = repo_root / "outputs" / "eval_250" / "summary_diagnostics.json"
    recs_27b_path = repo_root / "outputs" / "eval_250_qwen38_27b" / "per_item_records.jsonl"
    diag_27b_path = repo_root / "outputs" / "eval_250_qwen38_27b" / "summary_diagnostics.json"
    eval_json_path = repo_root / "code" / "reproduction" / "data" / "plos_one" / "eval_250.json"

    gold_rows = _load_jsonl(gold_path)
    a1_rows = _load_csv_by_blind_id(a1_path)
    a2_rows = _load_csv_by_blind_id(a2_path)
    bkey = _load_json(bkey_path)
    mapping: dict[str, dict[str, Any]] = bkey["mapping"]
    locked = _load_json(locked_path)
    frozen_sens = _load_json(sens_path)
    eval_250_recs = _load_jsonl(recs_250_path)
    diag_250 = _load_json(diag_250_path)
    eval_27b_recs = _load_jsonl(recs_27b_path)
    diag_27b = _load_json(diag_27b_path)
    items_by_id = STAGE4._load_eval_items_by_id(eval_json_path)

    rec_250_by_key = {(r["item_id"], r["model"]): r for r in eval_250_recs}
    gold_by_key = {(g["item_id"], g["model"]): g for g in gold_rows}
    matched_records = [rec_250_by_key[k] for k in sorted(gold_by_key.keys())]

    empty_inv_ids = {
        iid for iid, item in items_by_id.items() if len(compile_inventory_v2(item["text"], None)) == 0
    }

    # Document H084 vs H136 explicitly
    h084_rec = rec_250_by_key[(mapping["H084"]["item_id"], mapping["H084"]["model"])]
    h136_rec = rec_250_by_key[(mapping["H136"]["item_id"], mapping["H136"]["model"])]
    h136_nodes = (
        h136_rec["parsed_answer"].get("nodes", [])
        if isinstance(h136_rec.get("parsed_answer"), dict)
        else []
    )
    h084_nodes = (
        h084_rec["parsed_answer"].get("nodes", [])
        if isinstance(h084_rec.get("parsed_answer"), dict)
        else []
    )
    ast_boundary_doc = {
        "valid_ast_180_rule": "parsed_answer is dict with len(nodes) > 0 (excludes 19 parsed_answer=None + H084 empty AST)",
        "parsed_only_179_rule": "parsed_answer is not None and verifier_v2 != 'FAIL-SCHEMA-AST' (additionally excludes H136)",
        "H084": {
            "item_id": h084_rec["item_id"],
            "model": h084_rec["model"],
            "verifier_v2": h084_rec["verifier_v2"],
            "len_nodes": len(h084_nodes),
            "in_valid_ast_180": is_valid_ast_record(h084_rec),
            "in_parsed_only_179": is_parsed_only_record(h084_rec),
        },
        "H136": {
            "item_id": h136_rec["item_id"],
            "model": h136_rec["model"],
            "verifier_v2": h136_rec["verifier_v2"],
            "len_nodes": len(h136_nodes),
            "in_valid_ast_180": is_valid_ast_record(h136_rec),
            "in_parsed_only_179": is_parsed_only_record(h136_rec),
            "all_core_arms_correct_false": all(
                arm_decision_binary_extended(h136_rec, arm) != "ACCEPT"
                and not bool(gold_by_key[(h136_rec["item_id"], h136_rec["model"])]["t1"]["overall_faithful"])
                for arm in CORE_ARMS
            ),
        },
    }

    # Build 4 truth maps per track
    truth_maps: dict[str, dict[str, dict[tuple[str, str], bool]]] = {"t1": {}, "t2": {}}
    for track in ("t1", "t2"):
        truth_maps[track]["adj_full"] = {
            k: bool(g[track]["overall_faithful"]) for k, g in gold_by_key.items()
        }
        truth_maps[track]["pure_a1_r2"] = _build_annotator_truth(a1_rows, mapping, track)
        truth_maps[track]["pure_a2_r3"] = _build_annotator_truth(a2_rows, mapping, track)
        truth_maps[track]["agreed"] = {
            k: truth_maps[track]["pure_a1_r2"][k]
            for k in truth_maps[track]["pure_a1_r2"]
            if truth_maps[track]["pure_a1_r2"][k] == truth_maps[track]["pure_a2_r3"][k]
        }

    # Disagreement adjudication & t2 flip checks
    t1_dis_records = [
        rec_250_by_key[k]
        for k in sorted(gold_by_key.keys())
        if k not in truth_maps["t1"]["agreed"]
    ]
    t1_dis_adj_false = sum(1 for r in t1_dis_records if not truth_maps["t1"]["adj_full"][(r["item_id"], r["model"])])
    t1_dis_metrics = _score_cohort_arms(t1_dis_records, truth_maps["t1"]["adj_full"])

    t2_agreed_true_keys = [k for k, v in truth_maps["t2"]["agreed"].items() if v]
    t2_flips_blind_ids = sorted(
        gold_by_key[k]["blind_id"]
        for k in t2_agreed_true_keys
        if not truth_maps["t2"]["adj_full"][k]
    )

    # Filter predicates for the 4 record cohorts
    cohort_filters: dict[str, Any] = {
        "all": lambda r: True,
        "valid_ast": is_valid_ast_record,
        "parsed_only": is_parsed_only_record,
        "non_empty_inv_v2": lambda r: r["item_id"] not in empty_inv_ids,
    }

    stage4_results: dict[str, Any] = {}
    parity_errors: list[str] = []

    for truth_name in ("adj_full", "agreed", "pure_a1_r2", "pure_a2_r3"):
        stage4_results[truth_name] = {}
        for track in ("t1", "t2"):
            t_map = truth_maps[track][truth_name]
            eligible = [r for r in matched_records if (r["item_id"], r["model"]) in t_map]
            stage4_results[truth_name][track] = {}
            for cohort_name, pred_fn in cohort_filters.items():
                sub = [r for r in eligible if pred_fn(r)]
                arm_metrics = _score_cohort_arms(sub, t_map)
                pos_cnt = sum(1 for r in sub if t_map[(r["item_id"], r["model"])])
                entry = {
                    "n_items": len({r["item_id"] for r in sub}),
                    "n_records": len(sub),
                    "gold_faithful_count": pos_cnt,
                    "gold_faithful_rate": round(pos_cnt / len(sub), 6) if sub else 0.0,
                    "arms": arm_metrics,
                }
                stage4_results[truth_name][track][cohort_name] = entry

                # Parity checks against frozen metrics_locked.json & sensitivity_cond_s4_3.json
                if truth_name == "adj_full":
                    if cohort_name == "all":
                        _verify_arms_parity(arm_metrics, locked["tracks"][track]["arms"], label=f"locked.all.{track}", errors=parity_errors)
                        _verify_arms_parity(arm_metrics, frozen_sens["adjudicated_gold"]["all_200_reference"]["tracks"][track]["arms"], label=f"sens.adj_full.all_200.{track}", errors=parity_errors)
                    elif cohort_name == "valid_ast":
                        _verify_arms_parity(arm_metrics, frozen_sens["adjudicated_gold"]["valid_ast_180"]["tracks"][track]["arms"], label=f"sens.adj_full.valid_ast_180.{track}", errors=parity_errors)
                    elif cohort_name == "parsed_only":
                        f_acc = locked["sensitivity_cohorts_human100"]["parsed_only"][f"{track}_arm_accuracy"]
                        for arm in CORE_ARMS:
                            if arm_metrics[arm]["accuracy"] != f_acc[arm]:
                                parity_errors.append(f"locked.parsed_only.{track}.{arm}.accuracy: {arm_metrics[arm]['accuracy']} != {f_acc[arm]}")
                    elif cohort_name == "non_empty_inv_v2":
                        f_acc = locked["sensitivity_cohorts_human100"]["non_empty_inv_v2"][f"{track}_arm_accuracy"]
                        for arm in CORE_ARMS:
                            if arm_metrics[arm]["accuracy"] != f_acc[arm]:
                                parity_errors.append(f"locked.non_empty_inv_v2.{track}.{arm}.accuracy: {arm_metrics[arm]['accuracy']} != {f_acc[arm]}")
                elif truth_name == "agreed":
                    ag_key = f"{track}_agreed"
                    if cohort_name == "all":
                        sub_key = "all_132" if track == "t1" else "all_136"
                        _verify_arms_parity(arm_metrics, frozen_sens["naturally_agreed_pre_adjudication"][ag_key][sub_key][track]["arms"], label=f"sens.{ag_key}.{sub_key}", errors=parity_errors)
                    elif cohort_name == "valid_ast":
                        sub_key = "valid_ast_112" if track == "t1" else "valid_ast_116"
                        _verify_arms_parity(arm_metrics, frozen_sens["naturally_agreed_pre_adjudication"][ag_key][sub_key][track]["arms"], label=f"sens.{ag_key}.{sub_key}", errors=parity_errors)
                    elif cohort_name == "parsed_only":
                        _verify_arms_parity(arm_metrics, frozen_sens["naturally_agreed_pre_adjudication"][ag_key]["parsed_only"][track]["arms"], label=f"sens.{ag_key}.parsed_only", errors=parity_errors)
                elif truth_name in ("pure_a1_r2", "pure_a2_r3"):
                    sens_cohort_map = {"all": "all_200", "valid_ast": "valid_ast_180", "parsed_only": "parsed_only_179"}
                    if cohort_name in sens_cohort_map:
                        sk = sens_cohort_map[cohort_name]
                        _verify_arms_parity(arm_metrics, frozen_sens[truth_name][sk]["tracks"][track]["arms"], label=f"sens.{truth_name}.{sk}.{track}", errors=parity_errors)

    # Per-model heterogeneity on T1 Adj Full (all 200)
    per_model_t1_adj: dict[str, Any] = {}
    for model_name in sorted({r["model"] for r in matched_records}):
        m_recs = [r for r in matched_records if r["model"] == model_name]
        per_model_t1_adj[model_name] = _score_cohort_arms(m_recs, truth_maps["t1"]["adj_full"])

    # Optional 10,000-rep bootstrap + McNemar parity check
    bootstrap_checks: dict[str, Any] = {}
    if run_bootstrap:
        audit_stats_mod = _load_module("audit_stats_for_cm", STAGE4.DEFAULT_AUDIT_STATS_PATH)
        targets = (
            ("adj_full", "t1", "all", locked["tracks"]["t1"]),
            ("adj_full", "t2", "all", locked["tracks"]["t2"]),
            ("agreed", "t1", "all", frozen_sens["naturally_agreed_pre_adjudication"]["t1_agreed"]["all_132"]["t1"]),
            ("agreed", "t2", "all", frozen_sens["naturally_agreed_pre_adjudication"]["t2_agreed"]["all_136"]["t2"]),
            ("pure_a1_r2", "t1", "all", frozen_sens["pure_a1_r2"]["all_200"]["tracks"]["t1"]),
            ("pure_a2_r3", "t1", "all", frozen_sens["pure_a2_r3"]["all_200"]["tracks"]["t1"]),
        )
        for truth_name, track, cohort_name, frozen_node in targets:
            t_map = truth_maps[track][truth_name]
            sub = [r for r in matched_records if (r["item_id"], r["model"]) in t_map and cohort_filters[cohort_name](r)]
            boot_res, mc_res = _compute_bootstrap_and_mcnemar(
                records=sub,
                truth_by_key=t_map,
                audit_stats_mod=audit_stats_mod,
                n_boot=n_boot,
                seed=seed,
            )
            bootstrap_checks[f"{truth_name}.{track}.{cohort_name}"] = {
                "cluster_bootstrap": boot_res,
                "mcnemar_bonferroni": mc_res,
            }
            for base in BOOT_BASELINES:
                fb = frozen_node["v2_vs_baselines_cluster_bootstrap"][base]
                rb = boot_res[base]
                if abs(float(fb["observed_diff"]) - float(rb["observed_diff"])) > 1e-9 or abs(float(fb["p_value"]) - float(rb["p_value"])) > 1e-9:
                    parity_errors.append(f"bootstrap.{truth_name}.{track}.{cohort_name}.{base} mismatch")
                fm = frozen_node["v2_vs_baselines_mcnemar_bonferroni"][base]
                rm = mc_res[base]
                if (fm["b01"], fm["b10"]) != (rm["b01"], rm["b10"]) or abs(float(fm["p_value"]) - float(rm["p_value"])) > 1e-9:
                    parity_errors.append(f"mcnemar.{truth_name}.{track}.{cohort_name}.{base} mismatch")

    # Stage 3 cohort verification (eval_250 N=500 & eval_250_qwen38_27b N=250)
    def _summarize_stage3(recs: list[dict[str, Any]], frozen_diag: dict[str, Any], frozen_sens_e250: dict[str, Any] | None, tag: str) -> dict[str, Any]:
        s3_sens = STAGE4._compute_eval250_sensitivity(eval_records=recs, items_by_id=items_by_id)
        valid_ast_recs = [r for r in recs if is_valid_ast_record(r)]
        s3_sens["valid_ast"] = {
            "n_items": len({r["item_id"] for r in valid_ast_recs}),
            "n_records": len(valid_ast_recs),
            "arm_accept_counts": {
                arm: (
                    "N/A_SINGLE_MODEL"
                    if all(arm_decision_binary_extended(r, arm) == "N/A_SINGLE_MODEL" for r in valid_ast_recs)
                    else sum(1 for r in valid_ast_recs if arm_decision_binary_extended(r, arm) == "ACCEPT")
                )
                for arm in CORE_ARMS
            },
        }
        # Parity with summary_diagnostics.json
        for arm in CORE_ARMS:
            f_rate = frozen_diag["light_4_non_holdout_diagnostics"]["arm_accept_rates"].get(arm)
            r_rate = s3_sens["all"]["arm_accept_rates"].get(arm)
            if f_rate != r_rate:
                parity_errors.append(f"stage3.{tag}.all.{arm}: recomputed={r_rate} != summary_diagnostics={f_rate}")
        if frozen_sens_e250 is not None:
            for c_key in ("all", "parsed_only", "non_empty_inv_v2"):
                if s3_sens[c_key]["n_records"] != frozen_sens_e250[c_key]["n_records"]:
                    parity_errors.append(f"stage3.{tag}.{c_key}.n_records mismatch")
                if s3_sens[c_key]["arm_accept_counts"] != frozen_sens_e250[c_key]["arm_accept_counts"]:
                    parity_errors.append(f"stage3.{tag}.{c_key}.arm_accept_counts mismatch")
        return s3_sens

    stage3_summary = {
        "eval_250": _summarize_stage3(eval_250_recs, diag_250, locked.get("eval_250_sensitivity"), "eval_250"),
        "eval_250_qwen38_27b": _summarize_stage3(eval_27b_recs, diag_27b, None, "eval_250_qwen38_27b"),
    }

    return {
        "ast_boundary_documentation": ast_boundary_doc,
        "disagreement_and_flip_diagnostics": {
            "t1_disagreements_total": len(t1_dis_records),
            "t1_disagreements_adjudicated_false": t1_dis_adj_false,
            "t1_disagreements_adjudicated_true": len(t1_dis_records) - t1_dis_adj_false,
            "t1_disagreements_adjudicated_false_rate": round(t1_dis_adj_false / len(t1_dis_records), 6),
            "t1_disagreement_subset_metrics": t1_dis_metrics,
            "t2_agreed_true_count": len(t2_agreed_true_keys),
            "t2_monotonic_flips_count": len(t2_flips_blind_ids),
            "t2_monotonic_flips_blind_ids": t2_flips_blind_ids,
        },
        "stage4_four_way_sensitivity": stage4_results,
        "stage4_per_model_t1_adj_full": per_model_t1_adj,
        "stage3_cohort_verification": stage3_summary,
        "bootstrap_checks": bootstrap_checks,
        "parity_errors": parity_errors,
        "parity_ok": len(parity_errors) == 0,
    }


def _format_summary_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=== Stage 4 4-Way Sensitivity & Confusion Matrices (Verified Read-Only) ===")
    ast_doc = report["ast_boundary_documentation"]
    lines.append(
        f"AST Boundary: valid_ast_180 excludes 19 parse-fail + H084(nodes=0); "
        f"parsed_only_179 additionally excludes H136({ast_doc['H136']['item_id']} {ast_doc['H136']['model']}, "
        f"len(nodes)={ast_doc['H136']['len_nodes']}, {ast_doc['H136']['verifier_v2']})"
    )
    dis = report["disagreement_and_flip_diagnostics"]
    lines.append(
        f"T1 Disagreements: {dis['t1_disagreements_adjudicated_false']}/{dis['t1_disagreements_total']} "
        f"({dis['t1_disagreements_adjudicated_false_rate']:.2%}) adj False; "
        f"T2 Flips ({dis['t2_monotonic_flips_count']}): {', '.join(dis['t2_monotonic_flips_blind_ids'])}"
    )
    lines.append("")
    header = (
        f"{'Truth/Track/Cohort':<30} {'Arm':<14} {'N':>4} {'TP/FP/TN/FN':<15} "
        f"{'Acc':>6} {'PPV':>6} {'TPR':>6} {'FPR':>6} {'FNR':>6} {'F1':>6} {'BalAcc':>6} {'MCC':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    s4 = report["stage4_four_way_sensitivity"]
    rows_spec = (
        ("adj_full", "t1", "all", ARMS_WITH_EXTRA),
        ("adj_full", "t1", "valid_ast", ("v2", "self_check", "cross_judge", "always_reject")),
        ("adj_full", "t1", "parsed_only", ("v2", "self_check", "cross_judge", "always_reject")),
        ("adj_full", "t1", "non_empty_inv_v2", ("v2", "self_check", "cross_judge", "always_reject")),
        ("agreed", "t1", "all", ("v2", "self_check", "cross_judge", "majority_vote", "always_reject")),
        ("pure_a1_r2", "t1", "all", ("v2", "self_check", "cross_judge", "always_reject")),
        ("pure_a2_r3", "t1", "all", ("v2", "self_check", "cross_judge", "always_reject")),
        ("adj_full", "t2", "all", ("v2", "self_check", "cross_judge", "majority_vote", "always_reject")),
        ("agreed", "t2", "all", ("v2", "self_check", "cross_judge", "always_reject")),
        ("pure_a1_r2", "t2", "all", ("v2", "self_check", "cross_judge", "always_reject")),
        ("pure_a2_r3", "t2", "all", ("v2", "self_check", "cross_judge", "always_reject")),
    )
    for truth_name, track, cohort_name, arms in rows_spec:
        block = s4[truth_name][track][cohort_name]
        label = f"{truth_name}/{track}/{cohort_name}"
        for arm in arms:
            m = block["arms"][arm]
            cm = f"{m['tp']}/{m['fp']}/{m['tn']}/{m['fn']}"
            lines.append(
                f"{label:<30} {arm:<14} {m['n']:>4} {cm:<15} "
                f"{m['accuracy']:>6.3f} {m['precision']:>6.3f} {m['recall']:>6.3f} "
                f"{m['fpr']:>6.3f} {m['fnr']:>6.3f} {m['f1']:>6.3f} "
                f"{m['balanced_accuracy']:>6.3f} {m['mcc']:>+7.3f}"
            )
    lines.append("")
    s3 = report["stage3_cohort_verification"]
    for ds_name in ("eval_250", "eval_250_qwen38_27b"):
        d = s3[ds_name]
        lines.append(
            f"Stage3 {ds_name}: all={d['all']['n_records']}, valid_ast={d['valid_ast']['n_records']}, "
            f"parsed_only={d['parsed_only']['n_records']}, non_empty_inv_v2={d['non_empty_inv_v2']['n_records']}, "
            f"v2_acc_all={d['all']['arm_accept_rates']['v2']}"
        )
    lines.append(f"Parity check: ok={report['parity_ok']} (errors={len(report['parity_errors'])})")
    return "\n".join(lines)


def _is_frozen_path(path: Path, repo_root: Path) -> bool:
    resolved = path.resolve()
    protected_names = {
        "human_100_gold.jsonl",
        "metrics_locked.json",
        "sensitivity_cond_s4_3.json",
        "long_table_human100_t1.jsonl",
        "long_table_human100_t2.jsonl",
        "summary_diagnostics.json",
        "per_item_records.jsonl",
    }
    if resolved.name in protected_names:
        return True
    for protected_dir in (
        (repo_root / "outputs" / "eval_250").resolve(),
        (repo_root / "outputs" / "eval_250_qwen38_27b").resolve(),
    ):
        if resolved == protected_dir or protected_dir in resolved.parents:
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Stage 4 4-way sensitivity and full confusion matrices.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--with-bootstrap", action="store_true", help="Also re-run 10,000-rep cluster bootstrap and McNemar-Bonferroni parity checks.")
    ap.add_argument("--json", action="store_true", help="Emit full machine-readable JSON to stdout.")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write verification JSON (refuses frozen paths).")
    args = ap.parse_args(argv)

    report = verify_stage4_and_stage3(
        repo_root=args.repo_root,
        run_bootstrap=args.with_bootstrap,
    )
    if args.out is not None:
        if _is_frozen_path(args.out, args.repo_root):
            raise ValueError(f"Refusing to overwrite frozen output path: {args.out}")
        STAGE4._atomic_write_json(args.out, report)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(_format_summary_table(report))

    return 0 if report["parity_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
