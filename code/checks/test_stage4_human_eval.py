"""Deterministic 0-compute unit tests for Stage 4 (stage4_human_eval.py).

All fixtures are strictly synthetic and constructed inside tmp_path.
Zero access to data/plos_one/, outputs/eval_250/, or outputs/smoke_20/.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE4_PATH = REPO_ROOT / "code" / "reproduction" / "stage4_human_eval.py"
AUDIT_STATS_PATH = Path(
    os.environ.get(
        "AUDIT_STATS_PATH",
        str(
            Path.home()
            / ".gemini"
            / "config"
            / "plugins"
            / "llm-research"
            / "skills"
            / "experiment-redline-audit"
            / "scripts"
            / "audit_stats.py"
        ),
    )
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


stage4 = _load_module("stage4_human_eval_for_test", STAGE4_PATH)
audit_stats = (
    _load_module("audit_stats_for_stage4_test", AUDIT_STATS_PATH)
    if AUDIT_STATS_PATH.is_file()
    else None
)
requires_audit_stats = pytest.mark.skipif(
    audit_stats is None,
    reason="Requires optional external audit_stats.py helper (set AUDIT_STATS_PATH)",
)

DATASETS = ("BioRED", "SciERC", "HealthFC", "NLI4CT-P", "CliniFact")
MODELS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")

# Valid clean single-sentence biomedical texts (1-18 give non-empty inv_v2; empty text triggers empty inv_v2)
SAMPLE_SCI_SENTENCES = (
    "Aspirin treats acute fever in adults.",
    "Metformin reduces hepatic glucose production.",
    "Smoking causes chronic lung inflammation.",
    "Trastuzumab inhibits HER2-positive tumor growth.",
    "Insulin stimulates cellular glucose uptake.",
    "Chemotherapy affects rapidly dividing cells.",
)
EMPTY_INV_SENTENCE = "Water boils at one hundred degrees."


def _norm_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, str(STAGE4_PATH), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _build_synthetic_human100_bundle(
    tmp_path: Path,
    *,
    seed: int = 202603,
    include_empty_inv: bool = True,
    n_parse_fail_qwen: int = 4,
    n_parse_fail_llama: int = 2,
) -> dict[str, Any]:
    """Create synthetic 100-sentence x 2-model Stage 3 + Stage 1 blind template bundle."""
    items: list[dict[str, Any]] = []
    for ds_idx, ds in enumerate(DATASETS):
        for i in range(20):
            global_idx = ds_idx * 20 + i
            if include_empty_inv and global_idx in (0, 1):
                text = f"{EMPTY_INV_SENTENCE}" if global_idx == 0 else "Ice melts above zero degrees."
            else:
                base = SAMPLE_SCI_SENTENCES[global_idx % len(SAMPLE_SCI_SENTENCES)]
                text = f"Cohort {global_idx}: {base}"
            item_id = f"{ds}/syn_{global_idx:03d}"
            items.append(
                {
                    "item_id": item_id,
                    "dataset": ds,
                    "task": ds,
                    "text": text,
                    "text_sha256": _norm_sha256(text),
                }
            )

    eval_json_path = tmp_path / "synthetic_eval_items.json"
    eval_json_path.write_text(
        json.dumps({"items": items}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ordered_ids = [it["item_id"] for it in items]
    item_ids_sha256 = hashlib.sha256(
        json.dumps(ordered_ids, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    dataset_sha256 = hashlib.sha256(eval_json_path.read_bytes()).hexdigest()

    eval_ids_json_path = tmp_path / "synthetic_eval_ids.json"
    eval_ids_json_path.write_text(
        json.dumps(ordered_ids, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    human_ids_json_path = tmp_path / "human_100_ids.json"
    human_ids_json_path.write_text(
        json.dumps(
            {
                "split": "human_100",
                "parent_split": "eval_250",
                "seed": seed,
                "n_items": len(items),
                "items": [
                    {
                        "item_id": it["item_id"],
                        "dataset": it["dataset"],
                        "text_sha256": it["text_sha256"],
                    }
                    for it in items
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run_fingerprint = {
        "split": "eval_250",
        "smoke_n": None,
        "item_ids_sha256": item_ids_sha256,
        "dataset_sha256": dataset_sha256,
        "models": list(MODELS),
        "mode": "gpu",
    }
    eval_manifest_path = tmp_path / "eval_manifest.json"
    eval_manifest_path.write_text(
        json.dumps(run_fingerprint, indent=2),
        encoding="utf-8",
    )

    summary_diagnostics_path = tmp_path / "summary_diagnostics.json"
    summary_diagnostics_path.write_text(
        json.dumps(
            {
                "run_metadata": {
                    "split": "eval_250",
                    "mode": "gpu",
                    "models": list(MODELS),
                    "n_items": len(items),
                    "input_fingerprint": item_ids_sha256,
                    "run_fingerprint": run_fingerprint,
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Build blind_key (bijection: 100 items x 2 slots = 200 entries)
    rng = random.Random(seed)
    blind_entries: list[dict[str, Any]] = []
    for it in items:
        slots = ["model_slot_a", "model_slot_b"]
        rng.shuffle(slots)
        for sl in slots:
            blind_entries.append(
                {
                    "item_id": it["item_id"],
                    "dataset": it["dataset"],
                    "text_sha256": it["text_sha256"],
                    "source_sentence": it["text"],
                    "blind_model_slot": sl,
                }
            )
    random.Random(seed + 101).shuffle(blind_entries)
    for idx, entry in enumerate(blind_entries, start=1):
        entry["blind_id"] = f"H{idx:03d}"

    ann1_rows = list(blind_entries)
    ann2_rows = list(blind_entries)
    random.Random(seed + 201).shuffle(ann1_rows)
    random.Random(seed + 301).shuffle(ann2_rows)

    tpl1_path = tmp_path / "tpl_annotator1.csv"
    tpl2_path = tmp_path / "tpl_annotator2.csv"
    for p, rows in ((tpl1_path, ann1_rows), (tpl2_path, ann2_rows)):
        with p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stage4.BLIND_CSV_COLUMNS)
            writer.writeheader()
            for r in rows:
                row = {
                    "blind_id": r["blind_id"],
                    "source_sentence": r["source_sentence"],
                    "candidate_ast_json": "",
                }
                for col in stage4.BLIND_CSV_COLUMNS[3:]:
                    row[col] = ""
                writer.writerow(row)

    blind_key_path = tmp_path / "human_100_blind_key.json"
    blind_key_payload = {
        "seed": seed,
        "n_sentences": 100,
        "n_blind_slots": 200,
        "annotator1_order": [r["blind_id"] for r in ann1_rows],
        "annotator2_order": [r["blind_id"] for r in ann2_rows],
        "mapping": {
            r["blind_id"]: {
                "item_id": r["item_id"],
                "dataset": r["dataset"],
                "text_sha256": r["text_sha256"],
                "blind_model_slot": r["blind_model_slot"],
            }
            for r in blind_entries
        },
    }
    blind_key_path.write_text(json.dumps(blind_key_payload, indent=2), encoding="utf-8")

    # Build synthetic per_item_records.jsonl (200 records)
    records: list[dict[str, Any]] = []
    qwen_idx = 0
    llama_idx = 0
    for idx_it, it in enumerate(items):
        for model in MODELS:
            is_qwen = model == "Qwen2.5-7B-Instruct"
            m_idx = qwen_idx if is_qwen else llama_idx
            if is_qwen:
                qwen_idx += 1
            else:
                llama_idx += 1

            is_json_fail = (is_qwen and m_idx < n_parse_fail_qwen) or (
                (not is_qwen) and m_idx < n_parse_fail_llama
            )
            is_schema_fail = (not is_json_fail) and (idx_it == 5 and is_qwen)

            if is_json_fail:
                parsed_answer = None
                raw_output = '{"nodes": [{"node_id": "n1"'  # broken JSON
                v1 = "FAIL-JSON-PARSE"
                v2 = "FAIL-JSON-PARSE"
                schema_only = "REJECT"
                self_check = "REJECT (Omission)"
                cross_judge = "REJECT (Omission)"
            elif is_schema_fail:
                parsed_answer = {"nodes": []}
                raw_output = '{"nodes": []}'
                v1 = "FAIL-SCHEMA-AST"
                v2 = "FAIL-SCHEMA-AST"
                schema_only = "REJECT"
                self_check = "REJECT (Omission)"
                cross_judge = "REJECT (Omission)"
            else:
                parsed_answer = {
                    "nodes": [
                        {
                            "node_id": "n1",
                            "atoms": ["TREATS"],
                            "rules": [],
                            "scientific": True,
                            "evidence": "treats",
                        }
                    ]
                }
                raw_output = json.dumps(parsed_answer)
                # Pattern varied across items so all arms have discordant pairs
                if idx_it % 5 == 0:
                    v1 = "ACCEPT"
                    v2 = "ACCEPT"
                    schema_only = "ACCEPT"
                    self_check = "ACCEPT"
                    cross_judge = "ACCEPT"
                elif idx_it % 5 == 1:
                    v1 = "FAIL-OMISSION"
                    v2 = "FAIL-OMISSION"
                    schema_only = "ACCEPT"
                    self_check = "ACCEPT"
                    cross_judge = "REJECT (Omission)"
                elif idx_it % 5 == 2:
                    v1 = "FAIL-AMBIGUOUS"
                    v2 = "FAIL-COLLAPSE"
                    schema_only = "ACCEPT"
                    self_check = "REJECT (Collapse)"
                    cross_judge = "ACCEPT"
                elif idx_it % 5 == 3:
                    v1 = "FAIL-SPURIOUS-ATOM"
                    v2 = "FAIL-EXTRA"
                    schema_only = "ACCEPT"
                    self_check = "REJECT (Extra-Atom)"
                    cross_judge = "REJECT (Extra-Atom)"
                else:
                    v1 = "FAIL-AMBIGUOUS"
                    v2 = "FAIL-AMBIGUOUS"
                    schema_only = "ACCEPT"
                    self_check = "REJECT (Role-Swap)"
                    cross_judge = "ACCEPT"

            records.append(
                {
                    "item_id": it["item_id"],
                    "task": it["task"],
                    "dataset": it["dataset"],
                    "model": model,
                    "arm": "v2",
                    "raw_output": raw_output,
                    "parsed_answer": parsed_answer,
                    "correct": None,
                    "verifier_v1": v1,
                    "verifier_v2": v2,
                    "schema_only": schema_only,
                    "self_check": self_check,
                    "cross_judge": cross_judge,
                    "truncated": False,
                    "tokens": 120,
                    "latency_ms": 50.0,
                }
            )

    records_path = tmp_path / "per_item_records.jsonl"
    records_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )

    return {
        "items": items,
        "records": records,
        "item_ids_sha256": item_ids_sha256,
        "dataset_sha256": dataset_sha256,
        "eval_json": eval_json_path,
        "eval_ids_json": eval_ids_json_path,
        "human_ids_json": human_ids_json_path,
        "eval_manifest": eval_manifest_path,
        "summary_diagnostics": summary_diagnostics_path,
        "blind_key": blind_key_path,
        "tpl1": tpl1_path,
        "tpl2": tpl2_path,
        "records_jsonl": records_path,
    }


# ---------------------------------------------------------------------------
# 1. Backfill Tests
# ---------------------------------------------------------------------------


def test_backfill_bijection_zero_leak_parse_fail_and_order(tmp_path: Path) -> None:
    bundle = _build_synthetic_human100_bundle(
        tmp_path, n_parse_fail_qwen=4, n_parse_fail_llama=2
    )
    out_dir = tmp_path / "backfill_out"

    proc = _run_cli(
        [
            "backfill",
            "--records-jsonl",
            str(bundle["records_jsonl"]),
            "--blind-key",
            str(bundle["blind_key"]),
            "--annotator1-csv",
            str(bundle["tpl1"]),
            "--annotator2-csv",
            str(bundle["tpl2"]),
            "--out-dir",
            str(out_dir),
            "--eval-manifest",
            str(bundle["eval_manifest"]),
            "--eval-json",
            str(bundle["eval_json"]),
            "--json",
        ]
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    summary = json.loads(proc.stdout)
    assert summary["status"] == "OK"
    assert summary["n_sentences"] == 100
    assert summary["n_blind_slots"] == 200
    assert summary["parse_fail_count"] == 6

    blind_key = json.loads(bundle["blind_key"].read_text(encoding="utf-8"))
    resolved = json.loads((out_dir / "human_100_blind_key_resolved.json").read_text(encoding="utf-8"))
    assert len(resolved["mapping"]) == 200

    # Verify slot -> model 50/50 split and exact bijection
    model_counts: dict[str, int] = {}
    for entry in resolved["mapping"].values():
        expected_model = (
            "Qwen2.5-7B-Instruct"
            if entry["blind_model_slot"] == "model_slot_a"
            else "Llama-3.1-8B-Instruct"
        )
        assert entry["model"] == expected_model
        model_counts[entry["model"]] = model_counts.get(entry["model"], 0) + 1
    assert model_counts == {"Qwen2.5-7B-Instruct": 100, "Llama-3.1-8B-Instruct": 100}

    # Verify zero leakage, strict column contract, row orders, and retained parse_fail items
    parse_fail_rows = 0
    for csv_name, expected_order in (
        ("human_100_blind_annotator1.csv", blind_key["annotator1_order"]),
        ("human_100_blind_annotator2.csv", blind_key["annotator2_order"]),
    ):
        with (out_dir / csv_name).open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == stage4.BLIND_CSV_COLUMNS
            assert {c.lower() for c in reader.fieldnames}.isdisjoint(stage4.FORBIDDEN_BLIND_COLUMNS)
            rows = list(reader)
        assert len(rows) == 200
        assert [r["blind_id"] for r in rows] == expected_order
        for r in rows:
            assert r["candidate_ast_json"] != ""
            cand_obj = json.loads(r["candidate_ast_json"])
            if cand_obj.get("parse_status") == "FAIL_EXTRACT_PARSE":
                parse_fail_rows += 1
            for col in stage4.BLIND_CSV_COLUMNS[3:]:
                assert r[col] == ""
            for forbidden_tok in ("verifier_v1", "verifier_v2", "self_check", "cross_judge", "schema_only"):
                assert forbidden_tok not in r["candidate_ast_json"]
    assert parse_fail_rows == 12  # 6 parse failures present in each of the 2 CSVs

    manifest = json.loads((out_dir / "backfill_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parse_fail_count"] == 6
    assert manifest["eval_manifest"]["split"] == "eval_250"
    assert manifest["eval_manifest"]["item_ids_sha256"] == bundle["item_ids_sha256"]
    assert manifest["eval_manifest"]["eval_json_item_ids_sha256"] == bundle["item_ids_sha256"]
    assert manifest["eval_manifest"]["dataset_sha256"] == bundle["dataset_sha256"]
    assert manifest["eval_manifest"]["eval_json_sha256"] == manifest["eval_manifest"]["dataset_sha256"]
    assert "eval_ids_json_path" not in manifest["eval_manifest"]
    assert "mapping" not in manifest


def test_backfill_rejects_imbalanced_slots_missing_manifest_and_plos_data_dir(tmp_path: Path) -> None:
    bundle = _build_synthetic_human100_bundle(tmp_path)

    # 1. Refuse writing into Stage 1 data/plos_one dir and any subdirectory under it
    for blocked_dir in (
        stage4.DEFAULT_PLOS_DATA_DIR,
        stage4.DEFAULT_PLOS_DATA_DIR / "nested" / "subdir",
    ):
        with pytest.raises(ValueError, match="Refusing to write"):
            stage4.run_backfill(
                records_jsonl=bundle["records_jsonl"],
                blind_key_path=bundle["blind_key"],
                annotator1_csv=bundle["tpl1"],
                annotator2_csv=bundle["tpl2"],
                out_dir=blocked_dir,
            )

    # 2. Imbalanced slot mapping (101 slot_a, 99 slot_b) -> fail
    bad_key = json.loads(bundle["blind_key"].read_text(encoding="utf-8"))
    for bid, entry in bad_key["mapping"].items():
        if entry["blind_model_slot"] == "model_slot_b":
            entry["blind_model_slot"] = "model_slot_a"
            break
    bad_key_path = tmp_path / "bad_key.json"
    bad_key_path.write_text(json.dumps(bad_key), encoding="utf-8")

    proc_bad = _run_cli(
        [
            "backfill",
            "--records-jsonl",
            str(bundle["records_jsonl"]),
            "--blind-key",
            str(bad_key_path),
            "--annotator1-csv",
            str(bundle["tpl1"]),
            "--annotator2-csv",
            str(bundle["tpl2"]),
            "--out-dir",
            str(tmp_path / "bad_out"),
        ]
    )
    assert proc_bad.returncode != 0

    # 3. Missing item_ids_sha256 in eval-manifest -> fail
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps({"split": "eval_250", "dataset_sha256": "a" * 64}), encoding="utf-8"
    )
    proc_man = _run_cli(
        [
            "backfill",
            "--records-jsonl",
            str(bundle["records_jsonl"]),
            "--blind-key",
            str(bundle["blind_key"]),
            "--annotator1-csv",
            str(bundle["tpl1"]),
            "--annotator2-csv",
            str(bundle["tpl2"]),
            "--out-dir",
            str(tmp_path / "bad_out2"),
            "--eval-manifest",
            str(bad_manifest),
        ]
    )
    assert proc_man.returncode != 0


def test_backfill_rejects_bad_split_tampered_eval_json_ids_and_records(tmp_path: Path) -> None:
    bundle = _build_synthetic_human100_bundle(tmp_path)
    base_manifest = json.loads(bundle["eval_manifest"].read_text(encoding="utf-8"))

    # 1. Wrong split -> fail
    wrong_split_man = tmp_path / "wrong_split_manifest.json"
    wrong_split_man.write_text(
        json.dumps({**base_manifest, "split": "smoke_20"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="split mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_wrong_split",
            eval_manifest_path=wrong_split_man,
            eval_json_path=bundle["eval_json"],
            eval_ids_json_path=bundle["eval_ids_json"],
        )

    # 2. Missing split -> fail
    no_split_man = tmp_path / "no_split_manifest.json"
    no_split_man.write_text(
        json.dumps(
            {
                "item_ids_sha256": base_manifest["item_ids_sha256"],
                "dataset_sha256": base_manifest["dataset_sha256"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_no_split",
            eval_manifest_path=no_split_man,
        )

    # 3. Non-64-hex SHA-256 -> fail
    bad_hex_man = tmp_path / "bad_hex_manifest.json"
    bad_hex_man.write_text(
        json.dumps({**base_manifest, "dataset_sha256": "deadbeef"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="64-char hex SHA-256"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_bad_hex",
            eval_manifest_path=bad_hex_man,
        )

    # 4a. Tampered eval_json text -> fail via dataset_sha256
    tampered_eval_json = tmp_path / "tampered_eval_items.json"
    eval_payload = json.loads(bundle["eval_json"].read_text(encoding="utf-8"))
    eval_payload["items"][0]["text"] = "Tampered sentence text."
    tampered_eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_json SHA-256 mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_tampered_eval",
            eval_manifest_path=bundle["eval_manifest"],
            eval_json_path=tampered_eval_json,
        )

    # 4b. Tampered item_id order in eval_json (even when dataset_sha256 matches tampered file) -> fail via item_ids_sha256
    swapped_eval_json = tmp_path / "swapped_order_eval_items.json"
    swapped_payload = json.loads(bundle["eval_json"].read_text(encoding="utf-8"))
    swapped_payload["items"][0], swapped_payload["items"][1] = (
        swapped_payload["items"][1],
        swapped_payload["items"][0],
    )
    swapped_eval_json.write_text(json.dumps(swapped_payload), encoding="utf-8")
    swapped_man = tmp_path / "swapped_order_manifest.json"
    swapped_man.write_text(
        json.dumps(
            {
                **base_manifest,
                "dataset_sha256": hashlib.sha256(swapped_eval_json.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eval_json item_ids SHA-256 mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_swapped_eval",
            eval_manifest_path=swapped_man,
            eval_json_path=swapped_eval_json,
        )

    # 4c. Tampered item_id in eval_json (even when dataset_sha256 matches tampered file) -> fail via item_ids_sha256
    tampered_id_eval_json = tmp_path / "tampered_id_eval_items.json"
    tampered_id_payload = json.loads(bundle["eval_json"].read_text(encoding="utf-8"))
    tampered_id_payload["items"][0]["item_id"] = "BioRED/tampered_999"
    tampered_id_eval_json.write_text(json.dumps(tampered_id_payload), encoding="utf-8")
    tampered_id_man = tmp_path / "tampered_id_manifest.json"
    tampered_id_man.write_text(
        json.dumps(
            {
                **base_manifest,
                "dataset_sha256": hashlib.sha256(tampered_id_eval_json.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eval_json item_ids SHA-256 mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_tampered_id_eval",
            eval_manifest_path=tampered_id_man,
            eval_json_path=tampered_id_eval_json,
        )

    # 4d. Hash-matched eval_json missing an item needed by blind_key/records -> fail subset check
    subset_eval_json = tmp_path / "subset_eval_items.json"
    subset_eval_payload = json.loads(bundle["eval_json"].read_text(encoding="utf-8"))
    subset_eval_payload["items"] = subset_eval_payload["items"][1:]
    subset_eval_json.write_text(json.dumps(subset_eval_payload), encoding="utf-8")
    subset_eval_man = tmp_path / "subset_eval_manifest.json"
    subset_eval_man.write_text(
        json.dumps(
            {
                **base_manifest,
                "dataset_sha256": hashlib.sha256(subset_eval_json.read_bytes()).hexdigest(),
                "item_ids_sha256": hashlib.sha256(
                    json.dumps(
                        [it["item_id"] for it in subset_eval_payload["items"]],
                        ensure_ascii=True,
                    ).encode("utf-8")
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absent from eval_json"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_subset_eval",
            eval_manifest_path=subset_eval_man,
            eval_json_path=subset_eval_json,
        )

    # 5. Tampered eval_ids_json -> fail
    tampered_ids_json = tmp_path / "tampered_eval_ids.json"
    ids_payload = json.loads(bundle["eval_ids_json"].read_text(encoding="utf-8"))
    ids_payload[0] = "BioRED/tampered_999"
    tampered_ids_json.write_text(json.dumps(ids_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_ids_json item_ids SHA-256 mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_tampered_ids",
            eval_manifest_path=bundle["eval_manifest"],
            eval_json_path=bundle["eval_json"],
            eval_ids_json_path=tampered_ids_json,
        )

    # 6. Hash-matched eval_ids_json missing a blind_key item_id -> fail
    subset_ids_json = tmp_path / "subset_eval_ids.json"
    subset_ids_json.write_text(json.dumps(ids_payload[1:]), encoding="utf-8")
    subset_man = tmp_path / "subset_ids_manifest.json"
    subset_man.write_text(
        json.dumps(
            {
                **base_manifest,
                "item_ids_sha256": hashlib.sha256(
                    json.dumps(ids_payload[1:], ensure_ascii=True).encode("utf-8")
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absent from eval_ids_json"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_subset_ids",
            eval_manifest_path=subset_man,
            eval_ids_json_path=subset_ids_json,
        )

    # 7. Hash-matched eval_json missing an extra item_id present in records_jsonl -> fail
    extra_rec_path = tmp_path / "extra_records.jsonl"
    extra_rec = dict(bundle["records"][0])
    extra_rec["item_id"] = "BioRED/rogue_999"
    extra_rec_path.write_text(
        bundle["records_jsonl"].read_text(encoding="utf-8") + json.dumps(extra_rec) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absent from eval_json"):
        stage4.run_backfill(
            records_jsonl=extra_rec_path,
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_extra_rec",
            eval_manifest_path=bundle["eval_manifest"],
            eval_json_path=bundle["eval_json"],
        )

    # 8. per_item_records_sha256 mismatch -> fail; matching -> pass
    rec_man = tmp_path / "rec_hash_manifest.json"
    rec_man.write_text(
        json.dumps({**base_manifest, "per_item_records_sha256": "f" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="records_jsonl SHA-256 mismatch"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_bad_rec_sha",
            eval_manifest_path=rec_man,
        )

    rec_sha = hashlib.sha256(bundle["records_jsonl"].read_bytes()).hexdigest()
    rec_man_ok = tmp_path / "rec_hash_manifest_ok.json"
    rec_man_ok.write_text(
        json.dumps({**base_manifest, "per_item_records_sha256": rec_sha}),
        encoding="utf-8",
    )
    res_ok = stage4.run_backfill(
        records_jsonl=bundle["records_jsonl"],
        blind_key_path=bundle["blind_key"],
        annotator1_csv=bundle["tpl1"],
        annotator2_csv=bundle["tpl2"],
        out_dir=tmp_path / "out_good_rec_sha",
        eval_manifest_path=rec_man_ok,
        eval_json_path=bundle["eval_json"],
        eval_ids_json_path=bundle["eval_ids_json"],
    )
    assert res_ok["status"] == "OK"


def test_backfill_summary_diagnostics_human_ids_and_id_list_formats(tmp_path: Path) -> None:
    bundle = _build_synthetic_human100_bundle(tmp_path)
    ordered_ids = [it["item_id"] for it in bundle["items"]]

    # 1. summary_diagnostics.json + eval_json + human_100_ids.json (with eval superset)
    extra_items = list(bundle["items"]) + [
        {
            "item_id": f"BioRED/extra_{i:03d}",
            "dataset": "BioRED",
            "task": "BioRED",
            "text": f"Extra eval sentence {i}: Aspirin treats fever.",
            "text_sha256": _norm_sha256(f"Extra eval sentence {i}: Aspirin treats fever."),
        }
        for i in range(5)
    ]
    superset_eval_json = tmp_path / "superset_eval_250.json"
    superset_eval_json.write_text(
        json.dumps({"split": "eval_250", "items": extra_items}, indent=2),
        encoding="utf-8",
    )
    sup_item_ids_sha = hashlib.sha256(
        json.dumps([it["item_id"] for it in extra_items], ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    sup_dataset_sha = hashlib.sha256(superset_eval_json.read_bytes()).hexdigest()
    sup_summary_diag = tmp_path / "superset_summary_diagnostics.json"
    sup_summary_diag.write_text(
        json.dumps(
            {
                "run_metadata": {
                    "split": "eval_250",
                    "input_fingerprint": sup_item_ids_sha,
                    "run_fingerprint": {
                        "split": "eval_250",
                        "item_ids_sha256": sup_item_ids_sha,
                        "dataset_sha256": sup_dataset_sha,
                    },
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_sup = tmp_path / "out_superset"
    proc_sup = _run_cli(
        [
            "backfill",
            "--records-jsonl",
            str(bundle["records_jsonl"]),
            "--blind-key",
            str(bundle["blind_key"]),
            "--annotator1-csv",
            str(bundle["tpl1"]),
            "--annotator2-csv",
            str(bundle["tpl2"]),
            "--out-dir",
            str(out_sup),
            "--eval-manifest",
            str(sup_summary_diag),
            "--eval-json",
            str(superset_eval_json),
            "--human-ids-json",
            str(bundle["human_ids_json"]),
            "--json",
        ]
    )
    assert proc_sup.returncode == 0, f"stderr={proc_sup.stderr}\nstdout={proc_sup.stdout}"
    sup_manifest = json.loads((out_sup / "backfill_manifest.json").read_text(encoding="utf-8"))
    assert sup_manifest["eval_manifest"]["item_ids_sha256"] == sup_item_ids_sha
    assert sup_manifest["eval_manifest"]["eval_json_item_ids_sha256"] == sup_item_ids_sha
    assert sup_manifest["eval_manifest"]["human_ids_count"] == 100

    # 2. --eval-ids-json supports pretty-printed list, {"ids": ...}, {"item_ids": ...}
    for idx, (label, payload) in enumerate(
        (
            ("flat_pretty", ordered_ids),
            ("ids_dict", {"ids": ordered_ids}),
            ("item_ids_dict", {"split": "eval_250", "item_ids": ordered_ids}),
        )
    ):
        ids_file = tmp_path / f"ids_{label}.json"
        ids_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        res = stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / f"out_ids_{idx}",
            eval_manifest_path=bundle["summary_diagnostics"],
            eval_json_path=bundle["eval_json"],
            eval_ids_json_path=ids_file,
        )
        assert res["status"] == "OK"

    # 3. Passing human_100_ids.json to --eval-ids-json works WITH --eval-json, fails WITHOUT --eval-json
    res_human_via_eval_ids = stage4.run_backfill(
        records_jsonl=bundle["records_jsonl"],
        blind_key_path=bundle["blind_key"],
        annotator1_csv=bundle["tpl1"],
        annotator2_csv=bundle["tpl2"],
        out_dir=tmp_path / "out_human_via_eval_ids",
        eval_manifest_path=bundle["summary_diagnostics"],
        eval_json_path=bundle["eval_json"],
        eval_ids_json_path=bundle["human_ids_json"],
    )
    assert res_human_via_eval_ids["status"] == "OK"

    with pytest.raises(ValueError, match="pass it via --human-ids-json"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_human_no_eval_json",
            eval_manifest_path=bundle["summary_diagnostics"],
            eval_ids_json_path=bundle["human_ids_json"],
        )

    # 4. Mismatched human_100_ids.json is rejected
    bad_human_ids = tmp_path / "bad_human_100_ids.json"
    bad_human_payload = json.loads(bundle["human_ids_json"].read_text(encoding="utf-8"))
    bad_human_payload["items"][0]["item_id"] = "BioRED/extra_000"
    bad_human_ids.write_text(json.dumps(bad_human_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match human_ids_json"):
        stage4.run_backfill(
            records_jsonl=bundle["records_jsonl"],
            blind_key_path=bundle["blind_key"],
            annotator1_csv=bundle["tpl1"],
            annotator2_csv=bundle["tpl2"],
            out_dir=tmp_path / "out_bad_human_ids",
            eval_manifest_path=sup_summary_diag,
            eval_json_path=superset_eval_json,
            human_ids_json_path=bad_human_ids,
        )


# ---------------------------------------------------------------------------
# 2. Validate-IAA Tests
# ---------------------------------------------------------------------------


def _write_annotator_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stage4.BLIND_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _make_clean_blind_row(
    blind_id: str,
    *,
    t1_defects: tuple[str, ...] = (),
    t2_defects: tuple[str, ...] = (),
    sentence: str = "Aspirin treats acute fever.",
    ast_json: str = '{"nodes": []}',
) -> dict[str, str]:
    row = {
        "blind_id": blind_id,
        "source_sentence": sentence,
        "candidate_ast_json": ast_json,
        "annotator_notes": "",
    }
    for prefix, defects in (("t1", t1_defects), ("t2", t2_defects)):
        for d in stage4.DEFECT_DIMS:
            row[f"{prefix}_{d}"] = "true" if d in defects else "false"
        row[f"{prefix}_overall_faithful"] = "false" if defects else "true"
    return row


def test_validate_iaa_exact_kappa_ac1_boundary_and_disagreements(tmp_path: Path) -> None:
    # Construct 10 rows where t1_overall_faithful has exact 2x2 counts: n11=5, n10=1, n01=2, n00=2
    # And t2_role_swap is all False (n00=10 -> kappa p_e=1 boundary, AC1=1.0)
    a1_rows: list[dict[str, str]] = []
    a2_rows: list[dict[str, str]] = []
    for i in range(10):
        bid = f"H{i + 1:03d}"
        if i < 5:
            # Both faithful on t1 (n11=5)
            r1 = _make_clean_blind_row(bid)
            r2 = _make_clean_blind_row(bid)
        elif i == 5:
            # a1 faithful, a2 omission on t1 (n10=1) -> disagreement
            r1 = _make_clean_blind_row(bid)
            r2 = _make_clean_blind_row(bid, t1_defects=("omission",))
        elif i in (6, 7):
            # a1 omission, a2 faithful on t1 (n01=2) -> disagreement
            r1 = _make_clean_blind_row(bid, t1_defects=("omission",))
            r2 = _make_clean_blind_row(bid)
        else:
            # Both omission on t1 (n00=2)
            r1 = _make_clean_blind_row(bid, t1_defects=("omission",))
            r2 = _make_clean_blind_row(bid, t1_defects=("omission",))
        # Test case-insensitive yes/no/1/0 acceptance on row 0
        if i == 0:
            r1["t1_overall_faithful"] = "YES"
            r1["t1_omission"] = "0"
            r2["t1_overall_faithful"] = "1"
            r2["t1_omission"] = "NO"
        a1_rows.append(r1)
        a2_rows.append(r2)

    p1 = tmp_path / "ann1.csv"
    p2 = tmp_path / "ann2.csv"
    _write_annotator_csv(p1, a1_rows)
    _write_annotator_csv(p2, a2_rows)

    out_dir = tmp_path / "iaa_out"
    proc = _run_cli(
        [
            "validate-iaa",
            "--annotator1-csv",
            str(p1),
            "--annotator2-csv",
            str(p2),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    iaa = json.loads((out_dir / "iaa_summary.json").read_text(encoding="utf-8"))

    t1_overall = iaa["tracks"]["t1"]["overall_faithful"]
    assert (t1_overall["n11"], t1_overall["n10"], t1_overall["n01"], t1_overall["n00"]) == (5, 1, 2, 2)
    assert t1_overall["raw_agreement"] == pytest.approx(0.7, abs=1e-6)
    assert t1_overall["kappa"] == pytest.approx(0.16 / 0.46, abs=1e-5)
    assert t1_overall["ac1"] == pytest.approx(0.245 / 0.545, abs=1e-5)

    # Boundary: p_e == 1.0 when all ratings are False
    t2_role_swap = iaa["tracks"]["t2"]["role_swap"]
    assert (t2_role_swap["n11"], t2_role_swap["n10"], t2_role_swap["n01"], t2_role_swap["n00"]) == (0, 0, 0, 10)
    assert t2_role_swap["raw_agreement"] == 1.0
    assert t2_role_swap["kappa"] is None
    assert t2_role_swap["kappa_boundary"] == "zero_denominator_p_e_eq_1"
    assert t2_role_swap["ac1"] == 1.0

    # Check disagreements_blind.csv
    assert iaa["n_disagreements"] == 3
    assert iaa["disagreement_blind_ids"] == ["H006", "H007", "H008"]
    with (out_dir / "disagreements_blind.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == stage4.DISAGREEMENT_CSV_COLUMNS
        assert {c.lower() for c in reader.fieldnames}.isdisjoint(stage4.FORBIDDEN_BLIND_COLUMNS)
        d_rows = list(reader)
    assert [r["blind_id"] for r in d_rows] == ["H006", "H007", "H008"]
    for dr in d_rows:
        assert dr["adjudication_reason"] == ""
        for d in stage4.TRACK_DIMS:
            assert dr[f"final_t1_{d}"] == ""
            assert dr[f"final_t2_{d}"] == ""


def test_validate_iaa_rejects_missing_empty_invalid_and_6dim_violations(tmp_path: Path) -> None:
    base_rows = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]

    # Case A: Missing row in annotator2
    p1 = tmp_path / "a1.csv"
    p2 = tmp_path / "a2_missing.csv"
    _write_annotator_csv(p1, base_rows)
    _write_annotator_csv(p2, base_rows[:1])
    assert _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2), "--out-dir", str(tmp_path / "o1")]).returncode != 0

    # Case B: Blank boolean cell
    blank_rows = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]
    blank_rows[1]["t1_collapse"] = ""
    p2_blank = tmp_path / "a2_blank.csv"
    _write_annotator_csv(p2_blank, blank_rows)
    assert _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2_blank), "--out-dir", str(tmp_path / "o2")]).returncode != 0

    # Case C: Invalid boolean literal
    inv_rows = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]
    inv_rows[0]["t2_ambiguous"] = "maybe"
    p2_inv = tmp_path / "a2_inv.csv"
    _write_annotator_csv(p2_inv, inv_rows)
    assert _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2_inv), "--out-dir", str(tmp_path / "o3")]).returncode != 0

    # Case D: overall_faithful=True while defect=True
    bad_inv1 = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]
    bad_inv1[1]["t1_omission"] = "true"
    bad_inv1[1]["t1_overall_faithful"] = "true"
    p2_v1 = tmp_path / "a2_v1.csv"
    _write_annotator_csv(p2_v1, bad_inv1)
    proc_v1 = _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2_v1), "--out-dir", str(tmp_path / "o4")])
    assert proc_v1.returncode != 0
    assert "H002" in proc_v1.stderr

    # Case E: overall_faithful=False while all 5 defects=False
    bad_inv2 = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]
    bad_inv2[0]["t2_overall_faithful"] = "false"
    p2_v2 = tmp_path / "a2_v2.csv"
    _write_annotator_csv(p2_v2, bad_inv2)
    proc_v2 = _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2_v2), "--out-dir", str(tmp_path / "o5")])
    assert proc_v2.returncode != 0
    assert "H001" in proc_v2.stderr


# ---------------------------------------------------------------------------
# 3. Merge-Gold Tests
# ---------------------------------------------------------------------------


def test_merge_gold_validation_and_unblinding(tmp_path: Path) -> None:
    a1_rows = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002", t1_defects=("collapse",))]
    a2_rows = [_make_clean_blind_row("H001"), _make_clean_blind_row("H002")]
    p1 = tmp_path / "a1.csv"
    p2 = tmp_path / "a2.csv"
    _write_annotator_csv(p1, a1_rows)
    _write_annotator_csv(p2, a2_rows)

    iaa_dir = tmp_path / "iaa"
    assert _run_cli(["validate-iaa", "--annotator1-csv", str(p1), "--annotator2-csv", str(p2), "--out-dir", str(iaa_dir)]).returncode == 0
    disagreements_csv = iaa_dir / "disagreements_blind.csv"

    key_resolved_path = tmp_path / "resolved_key.json"
    key_resolved_path.write_text(
        json.dumps(
            {
                "mapping": {
                    "H001": {"item_id": "BioRED/001", "dataset": "BioRED", "model": "Llama-3.1-8B-Instruct"},
                    "H002": {"item_id": "BioRED/001", "dataset": "BioRED", "model": "Qwen2.5-7B-Instruct"},
                }
            }
        ),
        encoding="utf-8",
    )

    with disagreements_csv.open(encoding="utf-8", newline="") as f:
        d_rows = list(csv.DictReader(f))
    assert len(d_rows) == 1

    # Missing reason -> fail
    adj_no_reason = tmp_path / "adj_no_reason.csv"
    r_bad = dict(d_rows[0])
    for d in stage4.DEFECT_DIMS:
        r_bad[f"final_t1_{d}"] = "false"
        r_bad[f"final_t2_{d}"] = "false"
    r_bad["final_t1_overall_faithful"] = "true"
    r_bad["final_t2_overall_faithful"] = "true"
    r_bad["adjudication_reason"] = "   "
    stage4._atomic_write_csv(adj_no_reason, stage4.DISAGREEMENT_CSV_COLUMNS, [r_bad])
    assert _run_cli([
        "merge-gold",
        "--annotator1-csv", str(p1),
        "--annotator2-csv", str(p2),
        "--adjudicated-csv", str(adj_no_reason),
        "--blind-key-resolved", str(key_resolved_path),
        "--out-gold-jsonl", str(tmp_path / "g1.jsonl"),
    ]).returncode != 0

    # 6-dim invariant violation -> fail
    adj_bad_inv = tmp_path / "adj_bad_inv.csv"
    r_bad_inv = dict(r_bad)
    r_bad_inv["final_t1_collapse"] = "true"
    r_bad_inv["final_t1_overall_faithful"] = "true"
    r_bad_inv["adjudication_reason"] = "Verified collapse."
    stage4._atomic_write_csv(adj_bad_inv, stage4.DISAGREEMENT_CSV_COLUMNS, [r_bad_inv])
    assert _run_cli([
        "merge-gold",
        "--annotator1-csv", str(p1),
        "--annotator2-csv", str(p2),
        "--adjudicated-csv", str(adj_bad_inv),
        "--blind-key-resolved", str(key_resolved_path),
        "--out-gold-jsonl", str(tmp_path / "g2.jsonl"),
    ]).returncode != 0

    # Valid adjudication -> success & unblinded sorting
    adj_ok = tmp_path / "adj_ok.csv"
    r_ok = dict(r_bad_inv)
    r_ok["final_t1_overall_faithful"] = "false"
    r_ok["adjudication_reason"] = "Confirmed two boundaries collapsed into one node."
    stage4._atomic_write_csv(adj_ok, stage4.DISAGREEMENT_CSV_COLUMNS, [r_ok])
    out_gold = tmp_path / "human_100_gold.jsonl"
    proc_ok = _run_cli([
        "merge-gold",
        "--annotator1-csv", str(p1),
        "--annotator2-csv", str(p2),
        "--adjudicated-csv", str(adj_ok),
        "--blind-key-resolved", str(key_resolved_path),
        "--out-gold-jsonl", str(out_gold),
        "--json",
    ])
    assert proc_ok.returncode == 0, proc_ok.stderr
    gold_rows = [json.loads(line) for line in out_gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(gold_rows) == 2
    # Sorted by (item_id, model): Llama comes before Qwen
    assert [(g["item_id"], g["model"]) for g in gold_rows] == [
        ("BioRED/001", "Llama-3.1-8B-Instruct"),
        ("BioRED/001", "Qwen2.5-7B-Instruct"),
    ]
    assert gold_rows[0]["adjudicated"] is False
    assert gold_rows[1]["adjudicated"] is True
    assert gold_rows[1]["t1"]["collapse"] is True
    assert gold_rows[1]["t1"]["overall_faithful"] is False
    assert gold_rows[1]["adjudication_reason"] == "Confirmed two boundaries collapsed into one node."


# ---------------------------------------------------------------------------
# 4. End-to-End Stage 4 Eval-Stats Tests
# ---------------------------------------------------------------------------


@requires_audit_stats
def test_end_to_end_eval_stats_with_sensitivity_cohorts_and_light3(tmp_path: Path) -> None:
    bundle = _build_synthetic_human100_bundle(
        tmp_path, include_empty_inv=True, n_parse_fail_qwen=4, n_parse_fail_llama=2
    )
    backfill_dir = tmp_path / "backfill"
    assert _run_cli([
        "backfill",
        "--records-jsonl", str(bundle["records_jsonl"]),
        "--blind-key", str(bundle["blind_key"]),
        "--annotator1-csv", str(bundle["tpl1"]),
        "--annotator2-csv", str(bundle["tpl2"]),
        "--out-dir", str(backfill_dir),
    ]).returncode == 0

    resolved_key = json.loads((backfill_dir / "human_100_blind_key_resolved.json").read_text(encoding="utf-8"))
    rec_by_key = {(r["item_id"], r["model"]): r for r in bundle["records"]}

    # Fill annotator1 & annotator2 CSVs synthetically from blind rows (with 10 disagreements)
    ann1_filled = tmp_path / "ann1_filled.csv"
    ann2_filled = tmp_path / "ann2_filled.csv"
    for idx_ann, (src_name, dst_path) in enumerate(
        (
            ("human_100_blind_annotator1.csv", ann1_filled),
            ("human_100_blind_annotator2.csv", ann2_filled),
        )
    ):
        with (backfill_dir / src_name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        out_rows = []
        for r in rows:
            meta = resolved_key["mapping"][r["blind_id"]]
            rec = rec_by_key[(meta["item_id"], meta["model"])]
            v2 = rec["verifier_v2"]
            t1_def: tuple[str, ...] = ()
            if v2 in ("FAIL-OMISSION", "FAIL-JSON-PARSE", "FAIL-SCHEMA-AST"):
                t1_def = ("omission",)
            elif v2 == "FAIL-COLLAPSE":
                t1_def = ("collapse",)
            elif v2 == "FAIL-EXTRA":
                t1_def = ("extra_atom",)
            elif v2 == "FAIL-AMBIGUOUS":
                t1_def = ("ambiguous",)

            # Track 2 has extra omission on every 4th item to diverge from Track 1
            t2_def = t1_def if t1_def else (("omission",) if int(r["blind_id"][1:]) % 4 == 0 else ())

            # Inject deterministic disagreements on H001..H010 for annotator2
            if idx_ann == 1 and int(r["blind_id"][1:]) <= 10:
                t1_def = ("role_swap",) if not t1_def else ()

            filled = _make_clean_blind_row(
                r["blind_id"],
                t1_defects=t1_def,
                t2_defects=t2_def,
                sentence=r["source_sentence"],
                ast_json=r["candidate_ast_json"],
            )
            out_rows.append(filled)
        _write_annotator_csv(dst_path, out_rows)

    iaa_dir = tmp_path / "iaa"
    assert _run_cli([
        "validate-iaa",
        "--annotator1-csv", str(ann1_filled),
        "--annotator2-csv", str(ann2_filled),
        "--out-dir", str(iaa_dir),
    ]).returncode == 0

    with (iaa_dir / "disagreements_blind.csv").open(encoding="utf-8", newline="") as f:
        dis_rows = list(csv.DictReader(f))
    assert len(dis_rows) == 10
    adj_rows = []
    for dr in dis_rows:
        row = dict(dr)
        for d in stage4.TRACK_DIMS:
            row[f"final_t1_{d}"] = dr[f"a1_t1_{d}"]
            row[f"final_t2_{d}"] = dr[f"a1_t2_{d}"]
        row["adjudication_reason"] = "Resolved in favor of Track 1/2 protocol."
        adj_rows.append(row)
    adj_csv = tmp_path / "adjudicated.csv"
    stage4._atomic_write_csv(adj_csv, stage4.DISAGREEMENT_CSV_COLUMNS, adj_rows)

    gold_jsonl = tmp_path / "human_100_gold.jsonl"
    assert _run_cli([
        "merge-gold",
        "--annotator1-csv", str(ann1_filled),
        "--annotator2-csv", str(ann2_filled),
        "--adjudicated-csv", str(adj_csv),
        "--blind-key-resolved", str(backfill_dir / "human_100_blind_key_resolved.json"),
        "--out-gold-jsonl", str(gold_jsonl),
    ]).returncode == 0

    # Also synthesize eval_records_jsonl containing Light 3 v1_ambig -> v2 shift cases:
    # (1) priority reorder (has FAIL-OMISSION + FAIL-AMBIGUOUS),
    # (2) collapse reclassification,
    # (3) true elimination
    eval_items_by_id = {it["item_id"]: it for it in bundle["items"]}
    eval_recs = [dict(r) for r in bundle["records"]]
    # Find 3 non-empty items (past parse-failure indices) and give them real ASTs triggering the 3 Light 3 shift categories
    non_empty_items = [it for it in bundle["items"] if it["item_id"] not in ("BioRED/syn_000", "BioRED/syn_001")]
    # Item A: 2 duplicate nodes for first inventory atom while omitting others -> v2 returns FAIL-OMISSION while failures includes FAIL-AMBIGUOUS!
    for r in eval_recs:
        if r["item_id"] == non_empty_items[10]["item_id"] and r["model"] == "Qwen2.5-7B-Instruct":
            inv10 = stage4.compile_inventory_v2(eval_items_by_id[r["item_id"]]["text"], None)
            first_atom = inv10[0].atom
            r["parsed_answer"] = {
                "nodes": [
                    {"node_id": "n1", "atoms": [first_atom], "rules": [], "scientific": True, "evidence": inv10[0].text},
                    {"node_id": "n2", "atoms": [first_atom], "rules": [], "scientific": True, "evidence": inv10[0].text},
                ]
            }
            r["verifier_v1"] = "FAIL-AMBIGUOUS"
            r["verifier_v2"] = "FAIL-OMISSION"
        elif r["item_id"] == non_empty_items[11]["item_id"] and r["model"] == "Qwen2.5-7B-Instruct":
            # Collapse reclassification: 1 node containing all distinct inventory atoms -> v2=FAIL-COLLAPSE
            inv11 = stage4.compile_inventory_v2(eval_items_by_id[r["item_id"]]["text"], None)
            distinct_atoms = list(dict.fromkeys(b.atom for b in inv11))
            r["parsed_answer"] = {
                "nodes": [
                    {"node_id": "n1", "atoms": distinct_atoms, "rules": [], "scientific": True, "evidence": inv11[0].text},
                ]
            }
            r["verifier_v1"] = "FAIL-AMBIGUOUS"
            r["verifier_v2"] = "FAIL-COLLAPSE"
        elif r["item_id"] == non_empty_items[12]["item_id"] and r["model"] == "Qwen2.5-7B-Instruct":
            # True elimination: clean 1-to-1 AST -> ACCEPT in v2
            inv = stage4.compile_inventory_v2(eval_items_by_id[r["item_id"]]["text"], None)
            r["parsed_answer"] = {
                "nodes": [
                    {"node_id": f"n{k+1}", "atoms": [b.atom], "rules": [], "scientific": True, "evidence": b.text}
                    for k, b in enumerate(inv)
                ]
            }
            r["verifier_v1"] = "FAIL-AMBIGUOUS"
            r["verifier_v2"] = "ACCEPT"

    eval_recs_path = tmp_path / "eval_records.jsonl"
    eval_recs_path.write_text("".join(json.dumps(r) + "\n" for r in eval_recs), encoding="utf-8")

    stats_dir = tmp_path / "stats_out"
    proc_stats = _run_cli([
        "eval-stats",
        "--gold-jsonl", str(gold_jsonl),
        "--records-jsonl", str(bundle["records_jsonl"]),
        "--out-dir", str(stats_dir),
        "--eval-json", str(bundle["eval_json"]),
        "--eval-records-jsonl", str(eval_recs_path),
        "--audit-stats-path", str(AUDIT_STATS_PATH),
        "--n-boot", "10000",
        "--seed", "202603",
        "--json",
    ])
    assert proc_stats.returncode == 0, f"stderr={proc_stats.stderr}\nstdout={proc_stats.stdout}"

    lt1 = [json.loads(l) for l in (stats_dir / "long_table_human100_t1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lt2 = [json.loads(l) for l in (stats_dir / "long_table_human100_t2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lt1) == 1200
    assert len(lt2) == 1200
    assert all(isinstance(r["correct"], bool) for r in lt1)
    assert all(isinstance(r["correct"], bool) for r in lt2)

    metrics = json.loads((stats_dir / "metrics_locked.json").read_text(encoding="utf-8"))
    assert metrics["defect_f1_source"] == "full_failures_recomputed"
    assert metrics["metadata"]["defect_f1_source"] == "full_failures_recomputed"
    pe = metrics["primary_endpoint"]
    assert pe["track"] == "t1"
    assert pe["treatment"] == "v2"
    assert pe["control"] == "self_check"
    assert pe["n_clusters"] == 100
    assert pe["n_records"] == 200
    assert pe["n_boot"] == 10000
    assert pe["seed"] == 202603
    assert pe["cluster_bootstrap"]["status"] == "OK"

    # Cross-check directly against audit_stats.run_cluster_bootstrap
    direct_boot, direct_code = audit_stats.run_cluster_bootstrap(
        input_path=stats_dir / "long_table_human100_t1.jsonl",
        treatment="v2",
        control="self_check",
        expected_arms_raw="v2,v1,schema_only,self_check,cross_judge,majority_vote",
        n_boot=10000,
        seed=202603,
        alpha=0.05,
        margin=0.05,
        require_non_inferior=True,
    )
    assert direct_code == 0
    assert pe["cluster_bootstrap"]["observed_diff"] == direct_boot["observed_diff"]
    assert pe["cluster_bootstrap"]["ci_low"] == direct_boot["ci_low"]
    assert pe["cluster_bootstrap"]["p_value"] == direct_boot["p_value"]

    # Verify McNemar Bonferroni (n_tests=5 -> alpha_adjusted=0.01) & Balanced Acc & Subclass F1 & by_dataset
    for track in ("t1", "t2"):
        t_block = metrics["tracks"][track]
        assert set(t_block["v2_vs_baselines_mcnemar_bonferroni"].keys()) == {
            "v1", "schema_only", "cross_judge", "majority_vote", "self_check"
        }
        for mc in t_block["v2_vs_baselines_mcnemar_bonferroni"].values():
            assert mc["correction"] == "bonferroni"
            assert mc["alpha_adjusted"] == pytest.approx(0.01)
        for arm in stage4.ARMS:
            arm_m = t_block["arms"][arm]
            assert 0.0 <= arm_m["accuracy"] <= 1.0
            assert arm_m["balanced_accuracy"] is not None
            assert set(arm_m["defect_metrics"].keys()) == set(stage4.DEFECT_DIMS)
        assert set(t_block["by_dataset"].keys()) == set(DATASETS)
        for ds_info in t_block["by_dataset"].values():
            assert ds_info["n_items"] == 20
            assert ds_info["descriptive_only"] is True
            assert "descriptive_only" in ds_info["scope_note"]

    # Verify [NB-S3R4-3] & [NB-S3R3-4] sensitivity cohorts on human_100
    sens = metrics["sensitivity_cohorts_human100"]
    assert sens["all"]["n_records"] == 200
    assert sens["parsed_only"]["n_records"] == 193  # 200 - (4 + 2 + 1 schema_fail)
    assert sens["parsed_only"]["excluded_parse_fail_count"] == 7
    assert sens["non_empty_inv_v2"]["status"] == "computed"
    assert sens["non_empty_inv_v2"]["empty_inv_v2_item_count"] == 2
    assert sens["non_empty_inv_v2"]["empty_inv_v2_record_count"] == 4
    assert sens["non_empty_inv_v2"]["n_records"] == 196

    # Verify [NB-S3F-1] Light 3 ambiguity breakdown on eval_250_sensitivity
    ev_sens = metrics["eval_250_sensitivity"]
    assert ev_sens["all"]["n_records"] == 200
    assert ev_sens["parsed_only"]["n_records"] == 193
    assert ev_sens["non_empty_inv_v2"]["n_records"] == 196
    l3 = ev_sens["light_3_ambiguity_breakdown"]
    assert l3["priority_reordered_still_has_fail_ambiguous"] >= 1
    assert l3["reclassified_to_collapse"] >= 1
    assert l3["true_ambiguity_eliminated"] >= 1


@requires_audit_stats
def test_eval_stats_recomputes_concurrent_masked_defects_for_f1(tmp_path: Path) -> None:
    # Sentence compiles multiple boundaries (TREATS + argument/event atoms);
    # AST has 1 node with ["TREATS", "CAUSES"] -> triggers BOTH FAIL-OMISSION and FAIL-EXTRA/FAIL-SPURIOUS-ATOM,
    # while primary verdict string only records "FAIL-OMISSION" (masking FAIL-EXTRA).
    sent = "Aspirin treats acute fever in adults."
    inv = stage4.compile_inventory_v2(sent, None)
    assert len(inv) >= 2
    assert any(b.atom == "TREATS" for b in inv)
    assert all(b.atom != "CAUSES" for b in inv)

    parsed_ast = {
        "nodes": [
            {
                "node_id": "n1",
                "atoms": ["TREATS", "CAUSES"],
                "rules": [],
                "scientific": True,
                "evidence": "treats",
            }
        ]
    }
    nodes, schema_verdict, _ = stage4.GPU_RUNNER.validate_and_build_ast(parsed_ast)
    assert nodes is not None
    v2_res = stage4.verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True)
    v1_failures = stage4.decide_mapping_v1_failures(inv, None, nodes)
    assert v2_res.decision == "FAIL-OMISSION"
    assert "FAIL-OMISSION" in v2_res.failures and "FAIL-EXTRA" in v2_res.failures
    assert "FAIL-OMISSION" in v1_failures and "FAIL-SPURIOUS-ATOM" in v1_failures

    eval_json = tmp_path / "eval_items.json"
    eval_json.write_text(
        json.dumps(
            {
                "items": [
                    {"item_id": "BioRED/m1", "dataset": "BioRED", "task": "BioRED", "text": sent},
                    {"item_id": "BioRED/m2", "dataset": "BioRED", "task": "BioRED", "text": sent},
                ]
            }
        ),
        encoding="utf-8",
    )

    records = []
    gold_rows = []
    clean_ast = {
        "nodes": [
            {"node_id": f"n{i+1}", "atoms": [b.atom], "rules": [], "scientific": True, "evidence": b.text}
            for i, b in enumerate(inv)
        ]
    }
    for item_id, is_masked in (("BioRED/m1", True), ("BioRED/m2", False)):
        for model in MODELS:
            ast_obj = parsed_ast if is_masked else clean_ast
            records.append(
                {
                    "item_id": item_id,
                    "task": "BioRED",
                    "dataset": "BioRED",
                    "model": model,
                    "arm": "v2",
                    "raw_output": json.dumps(ast_obj),
                    "parsed_answer": ast_obj,
                    "correct": None,
                    "verifier_v1": "FAIL-OMISSION" if is_masked else "ACCEPT",
                    "verifier_v2": "FAIL-OMISSION" if is_masked else "ACCEPT",
                    "schema_only": schema_verdict,
                    "self_check": "REJECT (Omission)" if is_masked else "ACCEPT",
                    "cross_judge": "REJECT (Omission)" if is_masked else "ACCEPT",
                    "truncated": False,
                    "tokens": 50,
                    "latency_ms": 10.0,
                }
            )
            track_truth = {
                "omission": is_masked,
                "collapse": False,
                "role_swap": False,
                "extra_atom": is_masked,
                "ambiguous": False,
                "overall_faithful": not is_masked,
            }
            gold_rows.append(
                {
                    "item_id": item_id,
                    "dataset": "BioRED",
                    "model": model,
                    "t1": dict(track_truth),
                    "t2": dict(track_truth),
                    "adjudicated": False,
                }
            )

    records_jsonl = tmp_path / "records.jsonl"
    records_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    gold_jsonl = tmp_path / "gold.jsonl"
    gold_jsonl.write_text("".join(json.dumps(g) + "\n" for g in gold_rows), encoding="utf-8")

    # 1. Without eval_json -> primary_code_only (extra_atom masked!)
    out_no_eval = tmp_path / "stats_no_eval"
    stage4.run_eval_stats(
        gold_jsonl=gold_jsonl,
        records_jsonl=records_jsonl,
        out_dir=out_no_eval,
        eval_json=None,
        audit_stats_path=AUDIT_STATS_PATH,
        n_boot=200,
    )
    m_primary = json.loads((out_no_eval / "metrics_locked.json").read_text(encoding="utf-8"))
    assert m_primary["defect_f1_source"] == "primary_code_only"
    assert m_primary["metadata"]["defect_f1_source"] == "primary_code_only"
    assert m_primary["tracks"]["t1"]["defect_f1_source"] == "primary_code_only"
    assert m_primary["tracks"]["t1"]["arms"]["v2"]["defect_metrics"]["extra_atom"]["pred_pos"] == 0
    assert m_primary["tracks"]["t1"]["arms"]["v1"]["defect_metrics"]["extra_atom"]["pred_pos"] == 0

    # 2. With eval_json -> full_failures_recomputed (both omission and extra_atom detected!)
    out_with_eval = tmp_path / "stats_with_eval"
    stage4.run_eval_stats(
        gold_jsonl=gold_jsonl,
        records_jsonl=records_jsonl,
        out_dir=out_with_eval,
        eval_json=eval_json,
        audit_stats_path=AUDIT_STATS_PATH,
        n_boot=200,
    )
    m_full = json.loads((out_with_eval / "metrics_locked.json").read_text(encoding="utf-8"))
    assert m_full["defect_f1_source"] == "full_failures_recomputed"
    assert m_full["metadata"]["defect_f1_source"] == "full_failures_recomputed"
    assert m_full["tracks"]["t1"]["defect_f1_source"] == "full_failures_recomputed"
    for arm in ("v2", "v1"):
        extra_m = m_full["tracks"]["t1"]["arms"][arm]["defect_metrics"]["extra_atom"]
        assert extra_m["pred_pos"] == 2
        assert extra_m["tp"] == 2
        assert extra_m["f1"] == pytest.approx(1.0)


def test_compute_eval250_sensitivity_rejects_missing_item_id() -> None:
    eval_records = [
        {
            "item_id": "BioRED/missing_999",
            "model": "Qwen2.5-7B-Instruct",
            "parsed_answer": None,
            "verifier_v1": "FAIL-OMISSION",
            "verifier_v2": "FAIL-OMISSION",
            "schema_only": "ACCEPT",
            "self_check": "ACCEPT",
            "cross_judge": "ACCEPT",
        }
    ]
    items_by_id = {
        "BioRED/001": {"item_id": "BioRED/001", "text": "Aspirin treats acute fever."}
    }
    with pytest.raises(ValueError, match="missing 1 item_id"):
        stage4._compute_eval250_sensitivity(
            eval_records=eval_records, items_by_id=items_by_id
        )


@requires_audit_stats
def test_eval_stats_single_model_na_and_correct_none_compatible(tmp_path: Path) -> None:
    """Single-model outputs (cross_judge='N/A_SINGLE_MODEL', correct=None) must run cleanly."""
    sent_clean = "Aspirin treats acute fever in adults."
    sent_empty = EMPTY_INV_SENTENCE
    inv_clean = stage4.compile_inventory_v2(sent_clean, None)
    assert len(inv_clean) >= 2
    clean_ast = {
        "nodes": [
            {"node_id": f"n{i+1}", "atoms": [b.atom], "rules": [], "scientific": True, "evidence": b.text}
            for i, b in enumerate(inv_clean)
        ]
    }
    _, schema_ok, _ = stage4.GPU_RUNNER.validate_and_build_ast(clean_ast)

    items = [
        {"item_id": "BioRED/s0", "dataset": "BioRED", "task": "BioRED", "text": sent_empty},
        {"item_id": "BioRED/s1", "dataset": "BioRED", "task": "BioRED", "text": sent_clean},
        {"item_id": "BioRED/s2", "dataset": "BioRED", "task": "BioRED", "text": sent_clean},
        {"item_id": "SciERC/s3", "dataset": "SciERC", "task": "SciERC", "text": sent_clean},
        {"item_id": "SciERC/s4", "dataset": "SciERC", "task": "SciERC", "text": sent_clean},
    ]
    eval_json = tmp_path / "single_eval_items.json"
    eval_json.write_text(json.dumps({"items": items}), encoding="utf-8")

    records: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    model_name = "Qwen3.8-27B"
    for idx, it in enumerate(items):
        is_parse_fail = idx == 0
        is_faithful = idx in (1, 3)
        parsed = None if is_parse_fail else clean_ast
        v2_verdict = "FAIL-JSON-PARSE" if is_parse_fail else ("ACCEPT" if is_faithful else "FAIL-OMISSION")
        v1_verdict = "FAIL-JSON-PARSE" if is_parse_fail else ("ACCEPT" if idx != 4 else "FAIL-AMBIGUOUS")
        sc_verdict = "REJECT (Omission)" if not is_faithful else "ACCEPT"
        records.append(
            {
                "item_id": it["item_id"],
                "task": it["task"],
                "dataset": it["dataset"],
                "model": model_name,
                "arm": "v2",
                "raw_output": "" if is_parse_fail else json.dumps(clean_ast),
                "parsed_answer": parsed,
                "correct": None,
                "verifier_v1": v1_verdict,
                "verifier_v2": v2_verdict,
                "schema_only": "REJECT" if is_parse_fail else schema_ok,
                "self_check": sc_verdict,
                "cross_judge": "N/A_SINGLE_MODEL",
                "truncated": False,
                "tokens": 40,
                "latency_ms": 12.0,
            }
        )
        track_truth = {
            "omission": not is_faithful,
            "collapse": False,
            "role_swap": False,
            "extra_atom": False,
            "ambiguous": False,
            "overall_faithful": is_faithful,
        }
        gold_rows.append(
            {
                "item_id": it["item_id"],
                "dataset": it["dataset"],
                "model": model_name,
                "t1": dict(track_truth),
                "t2": dict(track_truth),
                "adjudicated": False,
            }
        )

    records_jsonl = tmp_path / "single_records.jsonl"
    records_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    gold_jsonl = tmp_path / "single_gold.jsonl"
    gold_jsonl.write_text("".join(json.dumps(g) + "\n" for g in gold_rows), encoding="utf-8")

    out_dir = tmp_path / "single_stats_out"
    res = stage4.run_eval_stats(
        gold_jsonl=gold_jsonl,
        records_jsonl=records_jsonl,
        out_dir=out_dir,
        eval_json=eval_json,
        eval_records_jsonl=records_jsonl,
        audit_stats_path=AUDIT_STATS_PATH,
        n_boot=200,
        seed=202603,
    )
    assert res["status"] == "OK"

    # Long tables preserve 6-arm schema with correct=None for cross_judge & majority_vote
    for lt_name in ("long_table_human100_t1.jsonl", "long_table_human100_t2.jsonl"):
        lt_rows = [
            json.loads(line)
            for line in (out_dir / lt_name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lt_rows) == len(items) * 6
        for row in lt_rows:
            if row["arm"] in ("cross_judge", "majority_vote"):
                assert row["correct"] is None
            else:
                assert isinstance(row["correct"], bool)

    metrics = json.loads((out_dir / "metrics_locked.json").read_text(encoding="utf-8"))
    assert metrics["metadata"]["models"] == [model_name]
    assert metrics["primary_endpoint"]["cluster_bootstrap"]["status"] == "OK"
    assert metrics["primary_endpoint"]["n_clusters"] == len(items)

    for track in ("t1", "t2"):
        tb = metrics["tracks"][track]
        for na_arm in ("cross_judge", "majority_vote"):
            arm_m = tb["arms"][na_arm]
            assert arm_m["status"] == "N/A_SINGLE_MODEL"
            assert arm_m["accuracy"] == "N/A_SINGLE_MODEL"
            assert arm_m["na_single_model_count"] == len(items)
            assert arm_m["defect_metrics"]["omission"]["f1"] == "N/A_SINGLE_MODEL"
            assert tb["v2_vs_baselines_cluster_bootstrap"][na_arm]["status"] == "N/A_SINGLE_MODEL"
            assert tb["v2_vs_baselines_mcnemar_bonferroni"][na_arm]["status"] == "N/A_SINGLE_MODEL"

        for ok_arm in ("v2", "v1", "schema_only", "self_check"):
            assert isinstance(tb["arms"][ok_arm]["accuracy"], float)

        for ok_base in ("self_check", "schema_only", "v1"):
            assert tb["v2_vs_baselines_cluster_bootstrap"][ok_base]["status"] == "OK"
            mc = tb["v2_vs_baselines_mcnemar_bonferroni"][ok_base]
            assert mc["correction"] == "bonferroni"
            assert mc["alpha_adjusted"] == pytest.approx(0.05 / 3)

        for ds_info in tb["by_dataset"].values():
            assert ds_info["arms"]["cross_judge"]["status"] == "N/A_SINGLE_MODEL"
            assert ds_info["arms"]["majority_vote"]["accuracy"] == "N/A_SINGLE_MODEL"
            assert isinstance(ds_info["arms"]["v2"]["accuracy"], float)

    sens = metrics["sensitivity_cohorts_human100"]
    for cohort_key in ("all", "parsed_only", "non_empty_inv_v2"):
        assert sens[cohort_key]["t1_arm_accuracy"]["cross_judge"] == "N/A_SINGLE_MODEL"
        assert sens[cohort_key]["t1_arm_accuracy"]["majority_vote"] == "N/A_SINGLE_MODEL"
        assert isinstance(sens[cohort_key]["t1_arm_accuracy"]["v2"], float)

    ev_sens = metrics["eval_250_sensitivity"]
    for cohort_key in ("all", "parsed_only", "non_empty_inv_v2"):
        assert ev_sens[cohort_key]["arm_accept_counts"]["cross_judge"] == "N/A_SINGLE_MODEL"
        assert ev_sens[cohort_key]["arm_accept_counts"]["majority_vote"] == "N/A_SINGLE_MODEL"
        assert ev_sens[cohort_key]["arm_accept_rates"]["cross_judge"] == "N/A_SINGLE_MODEL"
        assert ev_sens[cohort_key]["arm_accept_rates"]["majority_vote"] == "N/A_SINGLE_MODEL"
        assert isinstance(ev_sens[cohort_key]["arm_accept_rates"]["v2"], float)


@requires_audit_stats
def test_eval_stats_mixed_partial_na_single_model(tmp_path: Path) -> None:
    """Mixed cohort (partial N/A_SINGLE_MODEL rows) scores only valid pairs without crashing."""
    sent = "Aspirin treats acute fever in adults."
    inv = stage4.compile_inventory_v2(sent, None)
    clean_ast = {
        "nodes": [
            {"node_id": f"n{i+1}", "atoms": [b.atom], "rules": [], "scientific": True, "evidence": b.text}
            for i, b in enumerate(inv)
        ]
    }
    _, schema_ok, _ = stage4.GPU_RUNNER.validate_and_build_ast(clean_ast)

    records = []
    gold_rows = []
    for idx in range(3):
        item_id = f"BioRED/m{idx}"
        is_na = idx == 0
        records.append(
            {
                "item_id": item_id,
                "task": "BioRED",
                "dataset": "BioRED",
                "model": "Qwen2.5-7B-Instruct",
                "arm": "v2",
                "raw_output": json.dumps(clean_ast),
                "parsed_answer": clean_ast,
                "correct": None,
                "verifier_v1": "ACCEPT",
                "verifier_v2": "ACCEPT",
                "schema_only": schema_ok,
                "self_check": "ACCEPT",
                "cross_judge": "N/A_SINGLE_MODEL" if is_na else "ACCEPT",
                "truncated": False,
                "tokens": 30,
                "latency_ms": 5.0,
            }
        )
        truth = {
            "omission": False,
            "collapse": False,
            "role_swap": False,
            "extra_atom": False,
            "ambiguous": False,
            "overall_faithful": True,
        }
        gold_rows.append(
            {
                "item_id": item_id,
                "dataset": "BioRED",
                "model": "Qwen2.5-7B-Instruct",
                "t1": dict(truth),
                "t2": dict(truth),
                "adjudicated": False,
            }
        )

    records_jsonl = tmp_path / "mixed_records.jsonl"
    records_jsonl.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    gold_jsonl = tmp_path / "mixed_gold.jsonl"
    gold_jsonl.write_text("".join(json.dumps(g) + "\n" for g in gold_rows), encoding="utf-8")

    out_dir = tmp_path / "mixed_out"
    res = stage4.run_eval_stats(
        gold_jsonl=gold_jsonl,
        records_jsonl=records_jsonl,
        out_dir=out_dir,
        audit_stats_path=AUDIT_STATS_PATH,
        n_boot=100,
    )
    assert res["status"] == "OK"
    metrics = json.loads((out_dir / "metrics_locked.json").read_text(encoding="utf-8"))
    t1 = metrics["tracks"]["t1"]
    assert t1["arms"]["cross_judge"]["n"] == 2
    assert t1["arms"]["cross_judge"]["na_single_model_count"] == 1
    assert t1["arms"]["majority_vote"]["n"] == 2
    assert t1["arms"]["majority_vote"]["na_single_model_count"] == 1
    assert t1["arms"]["v2"]["n"] == 3
    assert "na_single_model_count" not in t1["arms"]["v2"]
    assert t1["v2_vs_baselines_cluster_bootstrap"]["cross_judge"]["status"] == "OK"
    assert t1["v2_vs_baselines_cluster_bootstrap"]["cross_judge"]["n_clusters"] == 2
    assert t1["v2_vs_baselines_cluster_bootstrap"]["self_check"]["n_clusters"] == 3
