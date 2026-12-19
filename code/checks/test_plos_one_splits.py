"""Verification suite for PLOS ONE Route A clean single-sentence splits & blind sheets."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "code" / "reproduction" / "data" / "plos_one"
RAW_DIR = REPO_ROOT / "code" / "reproduction" / "data" / "raw"
BUILDER_PATH = REPO_ROOT / "code" / "reproduction" / "build_plos_one_splits.py"
R17_PATH = REPO_ROOT / "code" / "implementation" / "r17_source_analyze_e16.py"

_REQUIRED_RAW = ("biored.zip", "scierc.jsonl", "healthfc.csv", "nli4ct.parquet", "clinicfact.csv")
_REQUIRED_SPLITS = ("dev_15.json", "smoke_20.json", "eval_250.json", "human_100_annotator1.csv", "human_100_annotator2.csv")

pytestmark = pytest.mark.skipif(
    not (
        all((RAW_DIR / name).is_file() for name in _REQUIRED_RAW)
        and all((DATA_DIR / name).is_file() for name in _REQUIRED_SPLITS)
    ),
    reason="Requires externally downloaded raw corpora and generated splits (run build_plos_one_splits.py)",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R17 = _load_module("r17_for_splits_test", R17_PATH)
BUILDER = _load_module("build_plos_one_splits_for_test", BUILDER_PATH)

DATASETS = ("BioRED", "SciERC", "HealthFC", "NLI4CT-P", "CliniFact")
INACTIVE_ATOMS = frozenset({"ASSOCIATED_WITH", "SAME_PRED"})
ACTIVE_ATOMS = R17.SIGMA_ATOMS - INACTIVE_ATOMS

FORBIDDEN_BLIND_COLUMNS = {
    "item_id",
    "dataset",
    "task",
    "source_record_id",
    "model",
    "arm",
    "blind_model_slot",
    "slot",
    "gold",
    "truth",
    "correct",
    "inventory",
    "atoms",
    "n_boundaries",
    "has_repeat_atom",
    "repeat_atoms",
    "verifier_v1",
    "verifier_v2",
    "v1",
    "v2",
    "schema_only",
    "self_check",
    "cross_judge",
    "majority_vote",
    "gate",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _load_jsonl(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_split_exact_counts_and_disjointness():
    dev = _load_json("dev_15.json")
    smoke = _load_json("smoke_20.json")
    ev = _load_json("eval_250.json")
    human = _load_json("human_100_ids.json")

    assert len(dev["items"]) == 15
    assert len(smoke["items"]) == 20
    assert len(ev["items"]) == 250
    assert len(human["items"]) == 100

    # JSONL parity
    assert _load_jsonl("dev_15.jsonl") == dev["items"]
    assert _load_jsonl("smoke_20.jsonl") == smoke["items"]
    assert _load_jsonl("eval_250.jsonl") == ev["items"]

    for items, per_ds in ((dev["items"], 3), (smoke["items"], 4), (ev["items"], 50), (human["items"], 20)):
        counts = Counter(item["dataset"] for item in items)
        assert dict(counts) == {ds: per_ds for ds in DATASETS}

    dev_ids = {item["item_id"] for item in dev["items"]}
    smoke_ids = {item["item_id"] for item in smoke["items"]}
    eval_ids = {item["item_id"] for item in ev["items"]}
    human_ids = {item["item_id"] for item in human["items"]}

    assert len(dev_ids) == 15
    assert len(smoke_ids) == 20
    assert len(eval_ids) == 250
    assert len(human_ids) == 100

    assert dev_ids.isdisjoint(smoke_ids)
    assert dev_ids.isdisjoint(eval_ids)
    assert smoke_ids.isdisjoint(eval_ids)
    assert human_ids.issubset(eval_ids)

    dev_texts = {re.sub(r"\s+", " ", item["text"].strip().lower()) for item in dev["items"]}
    smoke_texts = {re.sub(r"\s+", " ", item["text"].strip().lower()) for item in smoke["items"]}
    eval_texts = {re.sub(r"\s+", " ", item["text"].strip().lower()) for item in ev["items"]}
    assert dev_texts.isdisjoint(smoke_texts)
    assert dev_texts.isdisjoint(eval_texts)
    assert smoke_texts.isdisjoint(eval_texts)


def test_clean_single_sentence_and_active_atom_invariants():
    for fname in ("dev_15.json", "smoke_20.json", "eval_250.json"):
        payload = _load_json(fname)
        for item in payload["items"]:
            text = item["text"]
            assert 30 <= len(text) <= 360
            assert BUILDER.is_clean_single_sentence(text)
            assert not any(tok in text for tok in BUILDER.PTB_RESIDUE_TOKENS)

            inv = R17.compile_inventory(text, None)
            atoms = [b.atom for b in inv]
            assert 2 <= len(inv) <= 8
            assert any(atom in R17.EVENT_ATOMS for atom in atoms)
            assert INACTIVE_ATOMS.isdisjoint(atoms)
            assert set(atoms).issubset(ACTIVE_ATOMS)
            assert atoms == item["atoms"]
            assert len(inv) == item["n_boundaries"]


def test_human_100_repeat_atom_stratification():
    ev_items = _load_json("eval_250.json")["items"]
    human_items = _load_json("human_100_ids.json")["items"]

    ev_by_ds = {ds: [x for x in ev_items if x["dataset"] == ds] for ds in DATASETS}
    hu_by_ds = {ds: [x for x in human_items if x["dataset"] == ds] for ds in DATASETS}

    for ds in DATASETS:
        n_rep_eval = sum(1 for x in ev_by_ds[ds] if x["has_repeat_atom"])
        n_rep_hu = sum(1 for x in hu_by_ds[ds] if x["has_repeat_atom"])
        expected_rep = min(n_rep_eval, max(1, round(20 * n_rep_eval / 50))) if n_rep_eval > 0 else 0
        assert n_rep_hu == expected_rep


def test_blind_sheets_no_leaks_and_bijective_key():
    key_data = _load_json("human_100_blind_key.json")
    human_ids = {item["item_id"] for item in _load_json("human_100_ids.json")["items"]}
    eval_by_id = {item["item_id"]: item for item in _load_json("eval_250.json")["items"]}

    mapping = key_data["mapping"]
    assert len(mapping) == 200
    slot_pairs = Counter((entry["item_id"], entry["blind_model_slot"]) for entry in mapping.values())
    assert len(slot_pairs) == 200
    assert set(slot_pairs.values()) == {1}
    assert {entry["item_id"] for entry in mapping.values()} == human_ids
    assert {entry["blind_model_slot"] for entry in mapping.values()} == {"model_slot_a", "model_slot_b"}

    orders = []
    for csv_name in ("human_100_annotator1.csv", "human_100_annotator2.csv"):
        with (DATA_DIR / csv_name).open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames is not None
            lowered_cols = {c.lower() for c in reader.fieldnames}
            assert lowered_cols.isdisjoint(FORBIDDEN_BLIND_COLUMNS)
            assert reader.fieldnames == BUILDER.BLIND_CSV_COLUMNS

            rows = list(reader)
            assert len(rows) == 200
            blind_ids = [r["blind_id"] for r in rows]
            assert set(blind_ids) == set(mapping.keys())
            orders.append(blind_ids)

            for r in rows:
                meta = mapping[r["blind_id"]]
                assert r["source_sentence"] == eval_by_id[meta["item_id"]]["text"]
                assert r["candidate_ast_json"] == ""
                for col in BUILDER.BLIND_CSV_COLUMNS[3:]:
                    assert r[col] == ""

    assert orders[0] != orders[1]
    assert orders[0] != sorted(orders[0])
    assert orders[1] != sorted(orders[1])


def test_manifest_checksums_and_determinism(tmp_path: Path):
    manifest = _load_json("splits_manifest.json")
    assert manifest["seed"] == 202603

    for ds, info in manifest["raw_files"].items():
        p = REPO_ROOT / info["path"]
        assert p.exists(), ds
        assert p.stat().st_size == info["bytes"]
        assert _sha256(p) == info["sha256"]

    for fname, info in manifest["output_files"].items():
        p = DATA_DIR / fname
        assert p.exists(), fname
        assert p.stat().st_size == info["bytes"]
        assert _sha256(p) == info["sha256"]

    # Determinism: rebuilding into tmp_path must match every tracked output byte-for-byte
    BUILDER.build_splits(out_dir=tmp_path, seed=202603)
    for fname, info in manifest["output_files"].items():
        assert _sha256(tmp_path / fname) == info["sha256"], fname
