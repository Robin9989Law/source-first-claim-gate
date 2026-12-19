#!/usr/bin/env python3
"""Stage 4 human_100 dual-blind preparation, IAA validation, adjudication merge, and stats.

Subcommands:
  backfill      Populate blinded annotator CSVs from per_item_records.jsonl + blind_key.
  validate-iaa  Validate 12 boolean columns & 6-dim invariants; compute kappa/AC1; export disagreements.
  merge-gold    Validate adjudicated disagreements and unblind into human_100_gold.jsonl.
  eval-stats    Export 6-arm long tables, run audit_stats.py tests, and lock metrics_locked.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_CALC_ROOT = HERE.parent
DEFAULT_PLOS_DATA_DIR = HERE / "data" / "plos_one"
DEFAULT_BACKFILL_OUT_DIR = HERE / "outputs" / "human_100_blind"
DEFAULT_AUDIT_STATS_PATH = (
    Path.home()
    / ".gemini"
    / "config"
    / "plugins"
    / "llm-research"
    / "skills"
    / "experiment-redline-audit"
    / "scripts"
    / "audit_stats.py"
)

if str(REPO_CALC_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_CALC_ROOT))

from implementation.plos_one_v2 import (  # noqa: E402
    ACCEPT,
    FAIL_AMBIGUOUS,
    FAIL_COLLAPSE,
    FAIL_EXTRA,
    FAIL_OMISSION,
    compile_inventory_v2,
    decide_mapping_v1_failures,
    verify_mapping_v2,
)


def _load_module(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required module file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GPU_RUNNER = _load_module("run_plos_one_gpu_stage4", HERE / "run_plos_one_gpu.py")

ARMS: tuple[str, ...] = tuple(GPU_RUNNER.ARMS)
DEFAULT_MODELS: tuple[str, ...] = tuple(GPU_RUNNER.DEFAULT_MODELS)

SLOT_TO_MODEL: dict[str, str] = {
    "model_slot_a": "Qwen2.5-7B-Instruct",
    "model_slot_b": "Llama-3.1-8B-Instruct",
}

BLIND_CSV_COLUMNS: list[str] = [
    "blind_id",
    "source_sentence",
    "candidate_ast_json",
    "t1_omission",
    "t1_collapse",
    "t1_role_swap",
    "t1_extra_atom",
    "t1_ambiguous",
    "t1_overall_faithful",
    "t2_omission",
    "t2_collapse",
    "t2_role_swap",
    "t2_extra_atom",
    "t2_ambiguous",
    "t2_overall_faithful",
    "annotator_notes",
]

FORBIDDEN_BLIND_COLUMNS: frozenset[str] = frozenset(
    {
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
)

DEFECT_DIMS: tuple[str, ...] = (
    "omission",
    "collapse",
    "role_swap",
    "extra_atom",
    "ambiguous",
)
TRACK_DIMS: tuple[str, ...] = (*DEFECT_DIMS, "overall_faithful")

DISAGREEMENT_CSV_COLUMNS: list[str] = [
    "blind_id",
    "source_sentence",
    "candidate_ast_json",
    *[f"a1_t1_{d}" for d in TRACK_DIMS],
    *[f"a2_t1_{d}" for d in TRACK_DIMS],
    *[f"a1_t2_{d}" for d in TRACK_DIMS],
    *[f"a2_t2_{d}" for d in TRACK_DIMS],
    *[f"final_t1_{d}" for d in TRACK_DIMS],
    *[f"final_t2_{d}" for d in TRACK_DIMS],
    "adjudication_reason",
]

_TRUE_STRINGS = frozenset({"true", "1", "yes"})
_FALSE_STRINGS = frozenset({"false", "0", "no"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


# ---------------------------------------------------------------------------
# Low-level I/O & normalization helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sha256_norm_text(text: str) -> str:
    return hashlib.sha256(_normalize_for_dedup(text).encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    _atomic_write_text(path, text)


def _atomic_write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"Missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(obj)
    if not rows:
        raise ValueError(f"Empty JSONL file: {path}")
    return rows


def _compute_item_ids_sha256(item_ids: list[str]) -> str:
    """Compute item_ids_sha256 using the exact run_plos_one_gpu.py formula."""
    payload = json.dumps(item_ids, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _guard_not_in_plos_data_dir(path: Path, *, context: str) -> None:
    plos_data_dir = DEFAULT_PLOS_DATA_DIR.resolve()
    if path.resolve().is_relative_to(plos_data_dir):
        raise ValueError(
            f"Refusing to write {context} into Stage 1 template dir: {path}"
        )


def _load_eval_items(path: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if not path.is_file():
        raise ValueError(f"Missing eval items file: {path}")
    if path.suffix.lower() == ".jsonl":
        items = _load_jsonl(path)
    else:
        payload = _load_json(path)
        if isinstance(payload, dict) and isinstance(payload.get("items"), list):
            items = payload["items"]
        elif isinstance(payload, list):
            items = payload
        else:
            raise ValueError(
                f"Unsupported eval items structure in {path}; expected list or dict with 'items'."
            )
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Malformed item #{idx} in {path}: expected object")
        item_id = item.get("item_id")
        text = item.get("text")
        if not isinstance(item_id, str) or not item_id or not isinstance(text, str):
            raise ValueError(f"Malformed item in {path}: missing string item_id/text")
        if item_id in by_id:
            raise ValueError(f"Duplicate item_id {item_id!r} in {path}")
        ordered_ids.append(item_id)
        by_id[item_id] = item
    if not ordered_ids:
        raise ValueError(f"Empty eval items in {path}")
    return ordered_ids, by_id


def _load_eval_items_by_id(path: Path) -> dict[str, dict[str, Any]]:
    _, by_id = _load_eval_items(path)
    return by_id


def _load_id_list_payload(path: Path) -> tuple[list[str], dict[str, Any]]:
    payload = _load_json(path)
    raw_list: list[Any]
    meta: dict[str, Any] = {}
    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        meta = payload
        if isinstance(payload.get("item_ids"), list):
            raw_list = payload["item_ids"]
        elif isinstance(payload.get("ids"), list):
            raw_list = payload["ids"]
        elif isinstance(payload.get("items"), list):
            raw_list = payload["items"]
        else:
            raise ValueError(
                f"Unsupported eval_ids JSON structure in {path}; "
                "expected list or dict with 'item_ids'/'ids'/'items'."
            )
    else:
        raise ValueError(f"Unsupported eval_ids JSON structure in {path}; expected list or dict.")

    ordered_ids: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(raw_list, start=1):
        if isinstance(entry, str) and entry:
            item_id = entry
        elif isinstance(entry, dict) and isinstance(entry.get("item_id"), str) and entry["item_id"]:
            item_id = entry["item_id"]
        else:
            raise ValueError(f"Malformed item_id entry #{idx} in {path}: {entry!r}")
        if item_id in seen:
            raise ValueError(f"Duplicate item_id {item_id!r} in {path}")
        seen.add(item_id)
        ordered_ids.append(item_id)
    if not ordered_ids:
        raise ValueError(f"Empty eval_ids in {path}")
    return ordered_ids, meta


def _load_eval_ids(path: Path) -> set[str]:
    ordered_ids, _ = _load_id_list_payload(path)
    return set(ordered_ids)


def parse_strict_bool(raw: Any, *, context: str) -> bool:
    """Parse boolean cell strictly from true/false/1/0/yes/no (case-insensitive)."""
    if isinstance(raw, bool):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"{context}: expected boolean string, got {raw!r}")
    norm = raw.strip().lower()
    if not norm:
        raise ValueError(f"{context}: blank boolean cell is forbidden")
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"{context}: invalid boolean value {raw!r} (allowed: true/false/1/0/yes/no)"
    )


def assert_six_dim_invariant(
    row_bools: dict[str, bool],
    *,
    blind_id: str,
    track: str,
    source: str,
) -> None:
    """Enforce overall_faithful == (not any of the 5 defect dims)."""
    has_defect = any(row_bools[d] for d in DEFECT_DIMS)
    expected = not has_defect
    actual = row_bools["overall_faithful"]
    if actual != expected:
        active_defects = [d for d in DEFECT_DIMS if row_bools[d]]
        raise ValueError(
            f"6-dim invariant violation in {source} for blind_id={blind_id} track={track}: "
            f"overall_faithful={actual}, active_defects={active_defects}"
        )


def _format_bool(val: bool) -> str:
    return "true" if val else "false"


# ---------------------------------------------------------------------------
# Subcommand 1: backfill
# ---------------------------------------------------------------------------


def _require_sha256_hex(val: Any, *, field_name: str, source: Path) -> str:
    if not isinstance(val, str) or not _SHA256_HEX_RE.fullmatch(val.strip()):
        raise ValueError(
            f"Eval manifest invalid {field_name} (expected 64-char hex SHA-256) in {source}: {val!r}"
        )
    return val.strip().lower()


def _extract_manifest_records_sha256_candidates(
    manifest: dict[str, Any], fp: dict[str, Any]
) -> list[tuple[str, Any]]:
    candidates: list[tuple[str, Any]] = []
    for key in ("per_item_records_sha256", "records_jsonl_sha256", "records_sha256"):
        if key in fp and fp[key] is not None:
            candidates.append((key, fp[key]))
        elif key in manifest and manifest[key] is not None:
            candidates.append((key, manifest[key]))
    for container_key in ("output_files", "outputs"):
        container = manifest.get(container_key)
        if not isinstance(container, dict):
            continue
        for entry_key in ("per_item_records.jsonl", "records_jsonl"):
            entry = container.get(entry_key)
            if isinstance(entry, dict) and entry.get("sha256") is not None:
                candidates.append((f"{container_key}.{entry_key}.sha256", entry["sha256"]))
            elif isinstance(entry, str):
                candidates.append((f"{container_key}.{entry_key}", entry))
        if container.get("per_item_records_sha256") is not None:
            candidates.append(
                (f"{container_key}.per_item_records_sha256", container["per_item_records_sha256"])
            )
    return candidates


def _unwrap_eval_manifest(
    manifest: dict[str, Any], *, expected_split: str, source: Path
) -> tuple[dict[str, Any], str]:
    fp = manifest
    run_meta = manifest.get("run_metadata")
    if (
        "item_ids_sha256" not in manifest
        and "dataset_sha256" not in manifest
        and isinstance(run_meta, dict)
        and isinstance(run_meta.get("run_fingerprint"), dict)
    ):
        fp = run_meta["run_fingerprint"]

    if "split" in manifest and manifest.get("split") != expected_split:
        raise ValueError(
            f"Eval manifest split mismatch in {source}: "
            f"got {manifest.get('split')!r}, expected {expected_split!r}"
        )
    if (
        isinstance(run_meta, dict)
        and "split" in run_meta
        and run_meta.get("split") != expected_split
    ):
        raise ValueError(
            f"Eval manifest run_metadata.split mismatch in {source}: "
            f"got {run_meta.get('split')!r}, expected {expected_split!r}"
        )
    split_val = fp.get("split")
    if split_val is None and isinstance(run_meta, dict):
        split_val = run_meta.get("split")
    if split_val != expected_split:
        raise ValueError(
            f"Eval manifest split mismatch in {source}: "
            f"got {split_val!r}, expected {expected_split!r}"
        )
    return fp, split_val


def _validate_human_ids_against_sets(
    human_ids_json_path: Path,
    *,
    human_ids: list[str],
    human_meta: dict[str, Any],
    expected_parent_split: str,
    eval_id_set: set[str] | None,
    blind_item_ids: set[str] | None,
) -> dict[str, Any]:
    parent_split = human_meta.get("parent_split")
    if parent_split is not None and parent_split != expected_parent_split:
        raise ValueError(
            f"human_ids_json parent_split mismatch in {human_ids_json_path}: "
            f"got {parent_split!r}, expected {expected_parent_split!r}"
        )
    human_id_set = set(human_ids)
    if eval_id_set is not None:
        missing_in_eval = sorted(human_id_set - eval_id_set)
        if missing_in_eval:
            raise ValueError(
                f"human_ids_json ({human_ids_json_path}) contains {len(missing_in_eval)} "
                f"item_id(s) absent from {expected_parent_split}: {missing_in_eval[:5]}"
            )
    if blind_item_ids is not None and blind_item_ids != human_id_set:
        missing_from_human = sorted(blind_item_ids - human_id_set)
        extra_in_human = sorted(human_id_set - blind_item_ids)
        raise ValueError(
            f"blind_key item_ids do not match human_ids_json ({human_ids_json_path}): "
            f"missing_from_human={missing_from_human[:5]}, extra_in_human={extra_in_human[:5]}"
        )
    return {
        "human_ids_json_path": str(human_ids_json_path),
        "human_ids_json_sha256": _sha256_file(human_ids_json_path),
        "human_ids_count": len(human_ids),
    }


def _check_subset(
    subset_ids: set[str] | None,
    superset_ids: set[str],
    *,
    subset_label: str,
    superset_label: str,
    superset_path: Path,
) -> None:
    if subset_ids is None:
        return
    missing = sorted(subset_ids - superset_ids)
    if missing:
        raise ValueError(
            f"{subset_label} contains {len(missing)} item_id(s) absent from "
            f"{superset_label} ({superset_path}): {missing[:5]}"
        )


def _validate_eval_inputs_without_manifest(
    *,
    expected_split: str,
    eval_json_path: Path | None,
    eval_ids_json_path: Path | None,
    human_ids_json_path: Path | None,
    record_item_ids: set[str] | None,
    blind_item_ids: set[str] | None,
) -> None:
    eval_ordered_ids: list[str] | None = None
    eval_id_set: set[str] | None = None
    if eval_json_path is not None:
        eval_ordered_ids, eval_items = _load_eval_items(eval_json_path)
        eval_id_set = set(eval_items.keys())
        _check_subset(
            record_item_ids,
            eval_id_set,
            subset_label="records_jsonl",
            superset_label="eval_json",
            superset_path=eval_json_path,
        )
        _check_subset(
            blind_item_ids,
            eval_id_set,
            subset_label="blind_key",
            superset_label="eval_json",
            superset_path=eval_json_path,
        )

    if eval_ids_json_path is not None:
        ids_list, ids_meta = _load_id_list_payload(eval_ids_json_path)
        is_human_subset_payload = (
            isinstance(ids_meta.get("split"), str)
            and ids_meta.get("split") != expected_split
            and ids_meta.get("parent_split") == expected_split
        )
        if is_human_subset_payload:
            _validate_human_ids_against_sets(
                eval_ids_json_path,
                human_ids=ids_list,
                human_meta=ids_meta,
                expected_parent_split=expected_split,
                eval_id_set=eval_id_set,
                blind_item_ids=blind_item_ids,
            )
        else:
            ids_set = set(ids_list)
            if eval_ordered_ids is not None and ids_list != eval_ordered_ids:
                raise ValueError(
                    f"eval_ids_json ({eval_ids_json_path}) item_id list does not match eval_json ({eval_json_path})"
                )
            _check_subset(
                record_item_ids,
                ids_set,
                subset_label="records_jsonl",
                superset_label="eval_ids_json",
                superset_path=eval_ids_json_path,
            )
            _check_subset(
                blind_item_ids,
                ids_set,
                subset_label="blind_key",
                superset_label="eval_ids_json",
                superset_path=eval_ids_json_path,
            )
            if eval_id_set is None:
                eval_id_set = ids_set

    if human_ids_json_path is not None:
        human_ids, human_meta = _load_id_list_payload(human_ids_json_path)
        _validate_human_ids_against_sets(
            human_ids_json_path,
            human_ids=human_ids,
            human_meta=human_meta,
            expected_parent_split=expected_split,
            eval_id_set=eval_id_set,
            blind_item_ids=blind_item_ids,
        )


def _validate_eval_manifest(
    eval_manifest_path: Path,
    *,
    expected_split: str = "eval_250",
    eval_json_path: Path | None = None,
    eval_ids_json_path: Path | None = None,
    human_ids_json_path: Path | None = None,
    records_jsonl_path: Path | None = None,
    record_item_ids: set[str] | None = None,
    blind_item_ids: set[str] | None = None,
) -> dict[str, Any]:
    manifest = _load_json(eval_manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"Eval manifest must be a JSON object: {eval_manifest_path}")
    fp, split_val = _unwrap_eval_manifest(
        manifest, expected_split=expected_split, source=eval_manifest_path
    )

    item_ids_sha = _require_sha256_hex(
        fp.get("item_ids_sha256"), field_name="item_ids_sha256", source=eval_manifest_path
    )
    dataset_sha = _require_sha256_hex(
        fp.get("dataset_sha256"), field_name="dataset_sha256", source=eval_manifest_path
    )
    run_meta = manifest.get("run_metadata")
    if isinstance(run_meta, dict) and run_meta.get("input_fingerprint") is not None:
        in_fp = _require_sha256_hex(
            run_meta.get("input_fingerprint"),
            field_name="run_metadata.input_fingerprint",
            source=eval_manifest_path,
        )
        if in_fp != item_ids_sha:
            raise ValueError(
                f"Eval manifest run_metadata.input_fingerprint mismatch in {eval_manifest_path}: "
                f"{in_fp} != item_ids_sha256={item_ids_sha}"
            )

    verified_records_sha: str | None = None
    for field_label, raw_rec_sha in _extract_manifest_records_sha256_candidates(manifest, fp):
        expected_rec_sha = _require_sha256_hex(
            raw_rec_sha, field_name=field_label, source=eval_manifest_path
        )
        if records_jsonl_path is not None:
            actual_rec_sha = _sha256_file(records_jsonl_path)
            if actual_rec_sha != expected_rec_sha:
                raise ValueError(
                    f"records_jsonl SHA-256 mismatch against {field_label} in {eval_manifest_path}: "
                    f"actual={actual_rec_sha}, manifest={expected_rec_sha}"
                )
            verified_records_sha = actual_rec_sha

    out: dict[str, Any] = {
        "path": str(eval_manifest_path),
        "sha256": _sha256_file(eval_manifest_path),
        "split": split_val,
        "item_ids_sha256": item_ids_sha,
        "dataset_sha256": dataset_sha,
    }
    if verified_records_sha is not None:
        out["records_jsonl_sha256"] = verified_records_sha

    eval_ordered_ids: list[str] | None = None
    eval_id_set: set[str] | None = None
    if eval_json_path is not None:
        actual_dataset_sha = _sha256_file(eval_json_path)
        if actual_dataset_sha != dataset_sha:
            raise ValueError(
                f"eval_json SHA-256 mismatch for {eval_json_path}: "
                f"actual={actual_dataset_sha}, manifest dataset_sha256={dataset_sha}"
            )
        eval_ordered_ids, eval_items = _load_eval_items(eval_json_path)
        actual_eval_item_ids_sha = _compute_item_ids_sha256(eval_ordered_ids)
        if actual_eval_item_ids_sha != item_ids_sha:
            raise ValueError(
                f"eval_json item_ids SHA-256 mismatch for {eval_json_path}: "
                f"actual={actual_eval_item_ids_sha}, manifest item_ids_sha256={item_ids_sha}"
            )
        eval_id_set = set(eval_items.keys())
        _check_subset(
            record_item_ids,
            eval_id_set,
            subset_label="records_jsonl",
            superset_label="eval_json",
            superset_path=eval_json_path,
        )
        _check_subset(
            blind_item_ids,
            eval_id_set,
            subset_label="blind_key",
            superset_label="eval_json",
            superset_path=eval_json_path,
        )
        out["eval_json_path"] = str(eval_json_path)
        out["eval_json_sha256"] = actual_dataset_sha
        out["eval_json_item_ids_sha256"] = actual_eval_item_ids_sha

    if eval_ids_json_path is not None:
        ids_list, ids_meta = _load_id_list_payload(eval_ids_json_path)
        is_human_subset_payload = (
            isinstance(ids_meta.get("split"), str)
            and ids_meta.get("split") != expected_split
            and ids_meta.get("parent_split") == expected_split
        )
        if is_human_subset_payload:
            if eval_json_path is None:
                raise ValueError(
                    f"eval_ids_json ({eval_ids_json_path}) has split={ids_meta.get('split')!r} "
                    f"(parent_split={expected_split!r}); pass it via --human-ids-json together "
                    f"with --eval-json for full {expected_split!r} verification."
                )
            human_info = _validate_human_ids_against_sets(
                eval_ids_json_path,
                human_ids=ids_list,
                human_meta=ids_meta,
                expected_parent_split=expected_split,
                eval_id_set=eval_id_set,
                blind_item_ids=blind_item_ids,
            )
            out.update(human_info)
        else:
            actual_ids_sha = _compute_item_ids_sha256(ids_list)
            if actual_ids_sha != item_ids_sha:
                raise ValueError(
                    f"eval_ids_json item_ids SHA-256 mismatch for {eval_ids_json_path}: "
                    f"actual={actual_ids_sha}, manifest item_ids_sha256={item_ids_sha}"
                )
            ids_set = set(ids_list)
            if eval_ordered_ids is not None and ids_list != eval_ordered_ids:
                raise ValueError(
                    f"eval_ids_json ({eval_ids_json_path}) item_id list does not match eval_json ({eval_json_path})"
                )
            _check_subset(
                record_item_ids,
                ids_set,
                subset_label="records_jsonl",
                superset_label="eval_ids_json",
                superset_path=eval_ids_json_path,
            )
            _check_subset(
                blind_item_ids,
                ids_set,
                subset_label="blind_key",
                superset_label="eval_ids_json",
                superset_path=eval_ids_json_path,
            )
            if eval_id_set is None:
                eval_id_set = ids_set
            out["eval_ids_json_path"] = str(eval_ids_json_path)
            out["eval_ids_json_sha256"] = _sha256_file(eval_ids_json_path)
            out["eval_ids_item_ids_sha256"] = actual_ids_sha

    if human_ids_json_path is not None:
        human_ids, human_meta = _load_id_list_payload(human_ids_json_path)
        human_info = _validate_human_ids_against_sets(
            human_ids_json_path,
            human_ids=human_ids,
            human_meta=human_meta,
            expected_parent_split=expected_split,
            eval_id_set=eval_id_set,
            blind_item_ids=blind_item_ids,
        )
        out.update(human_info)

    return out


def _read_template_csv(path: Path, *, expected_order: list[str]) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Missing template CSV: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Template CSV has no header: {path}")
        lowered = {c.lower() for c in reader.fieldnames}
        leaked = lowered & FORBIDDEN_BLIND_COLUMNS
        if leaked:
            raise ValueError(f"Template CSV contains forbidden columns {sorted(leaked)}: {path}")
        if reader.fieldnames != BLIND_CSV_COLUMNS:
            raise ValueError(
                f"Template CSV columns mismatch in {path}: "
                f"got {reader.fieldnames}, expected {BLIND_CSV_COLUMNS}"
            )
        rows = list(reader)

    order_in_csv = [r["blind_id"] for r in rows]
    if len(order_in_csv) != len(set(order_in_csv)):
        raise ValueError(f"Duplicate blind_id in template CSV: {path}")
    if order_in_csv != expected_order:
        raise ValueError(
            f"Row order in {path} does not match blind_key order "
            f"(len={len(order_in_csv)} vs expected {len(expected_order)})"
        )

    by_id: dict[str, dict[str, str]] = {}
    for r in rows:
        for col in BLIND_CSV_COLUMNS[3:]:
            if r[col] != "":
                raise ValueError(
                    f"Template CSV {path} blind_id={r['blind_id']} has non-empty {col!r}"
                )
        by_id[r["blind_id"]] = r
    return by_id


def run_backfill(
    *,
    records_jsonl: Path,
    blind_key_path: Path,
    annotator1_csv: Path,
    annotator2_csv: Path,
    out_dir: Path,
    eval_manifest_path: Path | None = None,
    eval_json_path: Path | None = None,
    eval_ids_json_path: Path | None = None,
    human_ids_json_path: Path | None = None,
    expected_split: str = "eval_250",
    expected_sentences: int = 100,
) -> dict[str, Any]:
    """Backfill candidate_ast_json into independent blinded annotator CSVs."""
    _guard_not_in_plos_data_dir(out_dir, context="backfill outputs")
    if expected_sentences < 1:
        raise ValueError(f"expected_sentences must be >= 1, got {expected_sentences}")

    blind_key = _load_json(blind_key_path)
    if not isinstance(blind_key, dict) or not isinstance(blind_key.get("mapping"), dict):
        raise ValueError(f"Invalid blind_key format in {blind_key_path}")

    mapping: dict[str, dict[str, Any]] = blind_key["mapping"]
    expected_slots = expected_sentences * 2
    if len(mapping) != expected_slots:
        raise ValueError(
            f"Expected {expected_slots} blind slots ({expected_sentences}x2), got {len(mapping)}"
        )

    ann1_order = blind_key.get("annotator1_order")
    ann2_order = blind_key.get("annotator2_order")
    if not isinstance(ann1_order, list) or not isinstance(ann2_order, list):
        raise ValueError("blind_key missing annotator1_order / annotator2_order lists")
    if len(ann1_order) != expected_slots or set(ann1_order) != set(mapping.keys()):
        raise ValueError("annotator1_order is not a bijection over blind_key mapping")
    if len(ann2_order) != expected_slots or set(ann2_order) != set(mapping.keys()):
        raise ValueError("annotator2_order is not a bijection over blind_key mapping")

    resolved_mapping: dict[str, dict[str, Any]] = {}
    pair_counts: Counter[tuple[str, str]] = Counter()
    model_counts: Counter[str] = Counter()
    unique_items: set[str] = set()

    for blind_id, entry in mapping.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid mapping entry for {blind_id}")
        item_id = entry.get("item_id")
        dataset = entry.get("dataset")
        text_sha256 = entry.get("text_sha256")
        slot = entry.get("blind_model_slot")
        if not all(isinstance(v, str) and v for v in (item_id, dataset, text_sha256, slot)):
            raise ValueError(f"Incomplete blind_key entry for {blind_id}")
        if slot not in SLOT_TO_MODEL:
            raise ValueError(f"Invalid blind_model_slot {slot!r} for {blind_id}")
        model = SLOT_TO_MODEL[slot]
        pair_counts[(item_id, model)] += 1
        model_counts[model] += 1
        unique_items.add(item_id)
        resolved_mapping[blind_id] = {
            "item_id": item_id,
            "dataset": dataset,
            "text_sha256": text_sha256,
            "blind_model_slot": slot,
            "model": model,
        }

    if len(unique_items) != expected_sentences:
        raise ValueError(
            f"Expected {expected_sentences} unique item_id sentences, got {len(unique_items)}"
        )
    if len(pair_counts) != expected_slots or set(pair_counts.values()) != {1}:
        raise ValueError("blind_key does not form an exact bijection over (item_id, model)")
    for model_name in SLOT_TO_MODEL.values():
        if model_counts[model_name] != expected_sentences:
            raise ValueError(
                f"Expected {expected_sentences} slots for {model_name}, got {model_counts[model_name]}"
            )

    ann1_tpl = _read_template_csv(annotator1_csv, expected_order=ann1_order)
    ann2_tpl = _read_template_csv(annotator2_csv, expected_order=ann2_order)

    for blind_id, meta in resolved_mapping.items():
        s1 = ann1_tpl[blind_id]["source_sentence"]
        s2 = ann2_tpl[blind_id]["source_sentence"]
        if s1 != s2:
            raise ValueError(f"source_sentence mismatch between templates for {blind_id}")
        if _sha256_norm_text(s1) != meta["text_sha256"]:
            raise ValueError(f"text_sha256 mismatch for {blind_id}")

    records = _load_jsonl(records_jsonl)
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, rec in enumerate(records, start=1):
        item_id = rec.get("item_id")
        model = rec.get("model")
        if not isinstance(item_id, str) or not isinstance(model, str):
            raise ValueError(f"{records_jsonl} row {idx}: missing item_id or model")
        key = (item_id, model)
        if key in records_by_key:
            raise ValueError(f"{records_jsonl} row {idx}: duplicate key {key}")
        records_by_key[key] = rec

    candidate_by_blind: dict[str, str] = {}
    parse_fail_count = 0
    parse_fail_by_model: Counter[str] = Counter()

    for blind_id, meta in resolved_mapping.items():
        key = (meta["item_id"], meta["model"])
        if key not in records_by_key:
            raise ValueError(f"Missing record in {records_jsonl} for {key} (blind_id={blind_id})")
        rec = records_by_key[key]
        if "dataset" in rec and rec["dataset"] != meta["dataset"]:
            raise ValueError(
                f"Dataset mismatch for {key}: rec={rec['dataset']!r} vs blind_key={meta['dataset']!r}"
            )
        parsed_ans = rec.get("parsed_answer")
        if parsed_ans is not None:
            candidate_json = json.dumps(parsed_ans, ensure_ascii=False, sort_keys=True)
            meta["parsed_ok"] = True
        else:
            parse_fail_count += 1
            parse_fail_by_model[meta["model"]] += 1
            meta["parsed_ok"] = False
            candidate_json = json.dumps(
                {
                    "parse_status": "FAIL_EXTRACT_PARSE",
                    "raw_output": rec.get("raw_output", ""),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        candidate_by_blind[blind_id] = candidate_json

    record_item_ids = {k[0] for k in records_by_key.keys()}
    if eval_manifest_path is not None:
        eval_manifest_meta = _validate_eval_manifest(
            eval_manifest_path,
            expected_split=expected_split,
            eval_json_path=eval_json_path,
            eval_ids_json_path=eval_ids_json_path,
            human_ids_json_path=human_ids_json_path,
            records_jsonl_path=records_jsonl,
            record_item_ids=record_item_ids,
            blind_item_ids=unique_items,
        )
    else:
        eval_manifest_meta = None
        _validate_eval_inputs_without_manifest(
            expected_split=expected_split,
            eval_json_path=eval_json_path,
            eval_ids_json_path=eval_ids_json_path,
            human_ids_json_path=human_ids_json_path,
            record_item_ids=record_item_ids,
            blind_item_ids=unique_items,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv1 = out_dir / "human_100_blind_annotator1.csv"
    out_csv2 = out_dir / "human_100_blind_annotator2.csv"
    out_key_resolved = out_dir / "human_100_blind_key_resolved.json"
    out_manifest = out_dir / "backfill_manifest.json"

    for out_csv, order, tpl in (
        (out_csv1, ann1_order, ann1_tpl),
        (out_csv2, ann2_order, ann2_tpl),
    ):
        rows_to_write: list[dict[str, str]] = []
        for blind_id in order:
            row = {
                "blind_id": blind_id,
                "source_sentence": tpl[blind_id]["source_sentence"],
                "candidate_ast_json": candidate_by_blind[blind_id],
            }
            for col in BLIND_CSV_COLUMNS[3:]:
                row[col] = ""
            assert list(row.keys()) == BLIND_CSV_COLUMNS
            rows_to_write.append(row)
        _atomic_write_csv(out_csv, BLIND_CSV_COLUMNS, rows_to_write)

    resolved_payload = {
        "seed": blind_key.get("seed"),
        "n_sentences": expected_sentences,
        "n_blind_slots": expected_slots,
        "slot_to_model": SLOT_TO_MODEL,
        "annotator1_order": ann1_order,
        "annotator2_order": ann2_order,
        "mapping": resolved_mapping,
    }
    _atomic_write_json(out_key_resolved, resolved_payload)

    manifest_payload: dict[str, Any] = {
        "n_sentences": expected_sentences,
        "n_blind_slots": expected_slots,
        "model_slot_counts": dict(sorted(model_counts.items())),
        "parse_fail_count": parse_fail_count,
        "parse_fail_by_model": {
            m: parse_fail_by_model[m] for m in sorted(SLOT_TO_MODEL.values())
        },
        "input_sha256": {
            "records_jsonl": _sha256_file(records_jsonl),
            "blind_key": _sha256_file(blind_key_path),
            "annotator1_template_csv": _sha256_file(annotator1_csv),
            "annotator2_template_csv": _sha256_file(annotator2_csv),
        },
        "eval_manifest": eval_manifest_meta,
        "output_files": {
            out_csv1.name: {"sha256": _sha256_file(out_csv1), "rows": len(ann1_order)},
            out_csv2.name: {"sha256": _sha256_file(out_csv2), "rows": len(ann2_order)},
            out_key_resolved.name: {"sha256": _sha256_file(out_key_resolved)},
        },
    }
    _atomic_write_json(out_manifest, manifest_payload)
    return {
        "status": "OK",
        "out_dir": str(out_dir),
        "n_sentences": expected_sentences,
        "n_blind_slots": expected_slots,
        "parse_fail_count": parse_fail_count,
        "output_files": manifest_payload["output_files"],
    }


# ---------------------------------------------------------------------------
# Subcommand 2: validate-iaa
# ---------------------------------------------------------------------------


def _load_validated_annotator_rows(
    csv_path: Path, *, annotator_label: str
) -> dict[str, dict[str, Any]]:
    if not csv_path.is_file():
        raise ValueError(f"Missing annotator CSV ({annotator_label}): {csv_path}")
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Annotator CSV has no header ({annotator_label}): {csv_path}")
        lowered = {c.lower() for c in reader.fieldnames}
        leaked = lowered & FORBIDDEN_BLIND_COLUMNS
        if leaked:
            raise ValueError(
                f"Annotator CSV ({annotator_label}) contains forbidden columns {sorted(leaked)}"
            )
        if reader.fieldnames != BLIND_CSV_COLUMNS:
            raise ValueError(
                f"Annotator CSV ({annotator_label}) columns mismatch: "
                f"got {reader.fieldnames}, expected {BLIND_CSV_COLUMNS}"
            )
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"Annotator CSV ({annotator_label}) is empty: {csv_path}")

    parsed_by_id: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(raw_rows, start=1):
        blind_id = (row.get("blind_id") or "").strip()
        if not blind_id:
            raise ValueError(f"{annotator_label} row {row_idx}: blank blind_id")
        if blind_id in parsed_by_id:
            raise ValueError(f"{annotator_label}: duplicate blind_id {blind_id!r}")

        t1 = {
            d: parse_strict_bool(
                row.get(f"t1_{d}", ""),
                context=f"{annotator_label} blind_id={blind_id} col=t1_{d}",
            )
            for d in TRACK_DIMS
        }
        t2 = {
            d: parse_strict_bool(
                row.get(f"t2_{d}", ""),
                context=f"{annotator_label} blind_id={blind_id} col=t2_{d}",
            )
            for d in TRACK_DIMS
        }
        assert_six_dim_invariant(t1, blind_id=blind_id, track="t1", source=annotator_label)
        assert_six_dim_invariant(t2, blind_id=blind_id, track="t2", source=annotator_label)

        parsed_by_id[blind_id] = {
            "blind_id": blind_id,
            "source_sentence": row.get("source_sentence", ""),
            "candidate_ast_json": row.get("candidate_ast_json", ""),
            "t1": t1,
            "t2": t2,
            "annotator_notes": row.get("annotator_notes", ""),
        }
    return parsed_by_id


def compute_binary_iaa(a1_vals: list[bool], a2_vals: list[bool]) -> dict[str, Any]:
    """Compute 2x2 counts, raw agreement, Cohen's kappa, and Gwet's AC1."""
    if len(a1_vals) != len(a2_vals) or not a1_vals:
        raise ValueError("IAA inputs must be non-empty and equal length")
    n = len(a1_vals)
    n11 = sum(1 for x, y in zip(a1_vals, a2_vals) if x and y)
    n10 = sum(1 for x, y in zip(a1_vals, a2_vals) if x and not y)
    n01 = sum(1 for x, y in zip(a1_vals, a2_vals) if not x and y)
    n00 = sum(1 for x, y in zip(a1_vals, a2_vals) if not x and not y)

    p_a = (n11 + n00) / n

    # Cohen's kappa
    p1_yes = (n11 + n10) / n
    p2_yes = (n11 + n01) / n
    p1_no = (n01 + n00) / n
    p2_no = (n10 + n00) / n
    p_e_kappa = p1_yes * p2_yes + p1_no * p2_no
    denom_kappa = 1.0 - p_e_kappa
    if abs(denom_kappa) <= 1e-12:
        kappa: float | None = None
        kappa_boundary: str | None = "zero_denominator_p_e_eq_1"
    else:
        kappa = (p_a - p_e_kappa) / denom_kappa
        kappa_boundary = None

    # Gwet's AC1 (binary exact formula: p_e = 2 * p_bar * (1 - p_bar))
    p_bar = (p1_yes + p2_yes) / 2.0
    p_e_ac1 = 2.0 * p_bar * (1.0 - p_bar)
    denom_ac1 = 1.0 - p_e_ac1
    if abs(denom_ac1) <= 1e-12:
        ac1: float | None = None
        ac1_boundary: str | None = "zero_denominator_p_e_eq_1"
    else:
        ac1 = (p_a - p_e_ac1) / denom_ac1
        ac1_boundary = None

    return {
        "n": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "raw_agreement": round(p_a, 6),
        "p_e_kappa": round(p_e_kappa, 6),
        "kappa": round(kappa, 6) if kappa is not None else None,
        "kappa_boundary": kappa_boundary,
        "p_e_ac1": round(p_e_ac1, 6),
        "ac1": round(ac1, 6) if ac1 is not None else None,
        "ac1_boundary": ac1_boundary,
    }


def _find_disagreement_ids(
    a1_rows: dict[str, dict[str, Any]],
    a2_rows: dict[str, dict[str, Any]],
) -> list[str]:
    if set(a1_rows.keys()) != set(a2_rows.keys()):
        missing_in_2 = sorted(set(a1_rows.keys()) - set(a2_rows.keys()))
        missing_in_1 = sorted(set(a2_rows.keys()) - set(a1_rows.keys()))
        raise ValueError(
            f"blind_id mismatch between annotator1 and annotator2: "
            f"missing_in_2={missing_in_2[:5]}, missing_in_1={missing_in_1[:5]}"
        )
    disagreements: list[str] = []
    for blind_id in sorted(a1_rows.keys()):
        r1 = a1_rows[blind_id]
        r2 = a2_rows[blind_id]
        if r1["source_sentence"] != r2["source_sentence"]:
            raise ValueError(f"source_sentence mismatch between annotators for {blind_id}")
        if r1["candidate_ast_json"] != r2["candidate_ast_json"]:
            raise ValueError(f"candidate_ast_json mismatch between annotators for {blind_id}")
        differs = any(
            r1[track][dim] != r2[track][dim]
            for track in ("t1", "t2")
            for dim in TRACK_DIMS
        )
        if differs:
            disagreements.append(blind_id)
    return disagreements


def run_validate_iaa(
    *,
    annotator1_csv: Path,
    annotator2_csv: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Validate dual-annotator CSVs, compute Track 1 & 2 IAA, export blind disagreements."""
    _guard_not_in_plos_data_dir(out_dir, context="validate-iaa outputs")
    a1_rows = _load_validated_annotator_rows(annotator1_csv, annotator_label="annotator1")
    a2_rows = _load_validated_annotator_rows(annotator2_csv, annotator_label="annotator2")
    disagreement_ids = _find_disagreement_ids(a1_rows, a2_rows)

    ordered_ids = sorted(a1_rows.keys())
    tracks_summary: dict[str, dict[str, Any]] = {}
    for track in ("t1", "t2"):
        dim_metrics: dict[str, Any] = {}
        for dim in TRACK_DIMS:
            v1 = [a1_rows[bid][track][dim] for bid in ordered_ids]
            v2 = [a2_rows[bid][track][dim] for bid in ordered_ids]
            dim_metrics[dim] = compute_binary_iaa(v1, v2)
        tracks_summary[track] = dim_metrics

    disagreement_rows: list[dict[str, str]] = []
    for bid in disagreement_ids:
        r1 = a1_rows[bid]
        r2 = a2_rows[bid]
        row: dict[str, str] = {
            "blind_id": bid,
            "source_sentence": r1["source_sentence"],
            "candidate_ast_json": r1["candidate_ast_json"],
        }
        for d in TRACK_DIMS:
            row[f"a1_t1_{d}"] = _format_bool(r1["t1"][d])
        for d in TRACK_DIMS:
            row[f"a2_t1_{d}"] = _format_bool(r2["t1"][d])
        for d in TRACK_DIMS:
            row[f"a1_t2_{d}"] = _format_bool(r1["t2"][d])
        for d in TRACK_DIMS:
            row[f"a2_t2_{d}"] = _format_bool(r2["t2"][d])
        for d in TRACK_DIMS:
            row[f"final_t1_{d}"] = ""
        for d in TRACK_DIMS:
            row[f"final_t2_{d}"] = ""
        row["adjudication_reason"] = ""
        assert list(row.keys()) == DISAGREEMENT_CSV_COLUMNS
        disagreement_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    disagreements_path = out_dir / "disagreements_blind.csv"
    iaa_summary_path = out_dir / "iaa_summary.json"
    _atomic_write_csv(disagreements_path, DISAGREEMENT_CSV_COLUMNS, disagreement_rows)

    iaa_payload = {
        "n_items": len(ordered_ids),
        "n_disagreements": len(disagreement_ids),
        "disagreement_rate": round(len(disagreement_ids) / len(ordered_ids), 6),
        "disagreement_blind_ids": disagreement_ids,
        "tracks": tracks_summary,
        "input_sha256": {
            "annotator1_csv": _sha256_file(annotator1_csv),
            "annotator2_csv": _sha256_file(annotator2_csv),
        },
        "disagreements_blind_csv": str(disagreements_path),
    }
    _atomic_write_json(iaa_summary_path, iaa_payload)
    return {
        "status": "OK",
        "n_items": len(ordered_ids),
        "n_disagreements": len(disagreement_ids),
        "iaa_summary_json": str(iaa_summary_path),
        "disagreements_blind_csv": str(disagreements_path),
        "tracks": tracks_summary,
    }


# ---------------------------------------------------------------------------
# Subcommand 3: merge-gold
# ---------------------------------------------------------------------------


def run_merge_gold(
    *,
    annotator1_csv: Path,
    annotator2_csv: Path,
    adjudicated_csv: Path,
    blind_key_resolved_path: Path,
    out_gold_jsonl: Path,
) -> dict[str, Any]:
    """Verify adjudicated disagreements, unblind via blind_key_resolved, and write Gold JSONL."""
    _guard_not_in_plos_data_dir(out_gold_jsonl, context="merge-gold output")
    a1_rows = _load_validated_annotator_rows(annotator1_csv, annotator_label="annotator1")
    a2_rows = _load_validated_annotator_rows(annotator2_csv, annotator_label="annotator2")
    disagreement_ids = set(_find_disagreement_ids(a1_rows, a2_rows))

    if not adjudicated_csv.is_file():
        raise ValueError(f"Missing adjudicated CSV: {adjudicated_csv}")
    with adjudicated_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Adjudicated CSV has no header: {adjudicated_csv}")
        required_cols = {"blind_id", *[f"final_t1_{d}" for d in TRACK_DIMS], *[f"final_t2_{d}" for d in TRACK_DIMS], "adjudication_reason"}
        missing_cols = sorted(required_cols - set(reader.fieldnames))
        if missing_cols:
            raise ValueError(f"Adjudicated CSV missing columns {missing_cols}: {adjudicated_csv}")
        lowered = {c.lower() for c in reader.fieldnames}
        leaked = lowered & FORBIDDEN_BLIND_COLUMNS
        if leaked:
            raise ValueError(f"Adjudicated CSV contains forbidden columns {sorted(leaked)}")
        adj_raw_rows = list(reader)

    adjudicated_by_id: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(adj_raw_rows, start=1):
        bid = (row.get("blind_id") or "").strip()
        if not bid:
            raise ValueError(f"Adjudicated CSV row {row_idx}: blank blind_id")
        if bid in adjudicated_by_id:
            raise ValueError(f"Adjudicated CSV: duplicate blind_id {bid!r}")
        if bid not in a1_rows:
            raise ValueError(f"Adjudicated CSV: unknown blind_id {bid!r}")
        if "source_sentence" in row and row["source_sentence"] != a1_rows[bid]["source_sentence"]:
            raise ValueError(f"Adjudicated CSV source_sentence mismatch for {bid}")
        if "candidate_ast_json" in row and row["candidate_ast_json"] != a1_rows[bid]["candidate_ast_json"]:
            raise ValueError(f"Adjudicated CSV candidate_ast_json mismatch for {bid}")

        final_t1 = {
            d: parse_strict_bool(
                row.get(f"final_t1_{d}", ""),
                context=f"adjudicated blind_id={bid} col=final_t1_{d}",
            )
            for d in TRACK_DIMS
        }
        final_t2 = {
            d: parse_strict_bool(
                row.get(f"final_t2_{d}", ""),
                context=f"adjudicated blind_id={bid} col=final_t2_{d}",
            )
            for d in TRACK_DIMS
        }
        assert_six_dim_invariant(final_t1, blind_id=bid, track="t1", source="adjudicated_csv")
        assert_six_dim_invariant(final_t2, blind_id=bid, track="t2", source="adjudicated_csv")

        reason = (row.get("adjudication_reason") or "").strip()
        if not reason:
            raise ValueError(
                f"Adjudicated CSV blind_id={bid}: non-empty adjudication_reason is required"
            )
        adjudicated_by_id[bid] = {
            "t1": final_t1,
            "t2": final_t2,
            "adjudication_reason": reason,
        }

    missing_adj = sorted(disagreement_ids - set(adjudicated_by_id.keys()))
    if missing_adj:
        raise ValueError(
            f"Missing adjudicated rows for disagreement blind_ids: {missing_adj[:10]}"
        )

    resolved_key = _load_json(blind_key_resolved_path)
    if not isinstance(resolved_key, dict) or not isinstance(resolved_key.get("mapping"), dict):
        raise ValueError(f"Invalid blind_key_resolved JSON: {blind_key_resolved_path}")
    key_mapping: dict[str, dict[str, Any]] = resolved_key["mapping"]
    if set(key_mapping.keys()) != set(a1_rows.keys()):
        raise ValueError("blind_key_resolved mapping keys do not match annotator CSV blind_ids")

    gold_rows: list[dict[str, Any]] = []
    for bid in sorted(a1_rows.keys()):
        meta = key_mapping[bid]
        item_id = meta.get("item_id")
        dataset = meta.get("dataset")
        model = meta.get("model")
        if not all(isinstance(v, str) and v for v in (item_id, dataset, model)):
            raise ValueError(f"Incomplete resolved key metadata for {bid}")
        if bid in adjudicated_by_id:
            adj = adjudicated_by_id[bid]
            t1_final = adj["t1"]
            t2_final = adj["t2"]
            adjudicated = True
            reason = adj["adjudication_reason"]
        else:
            t1_final = dict(a1_rows[bid]["t1"])
            t2_final = dict(a1_rows[bid]["t2"])
            adjudicated = False
            reason = ""
        gold_rows.append(
            {
                "item_id": item_id,
                "dataset": dataset,
                "model": model,
                "blind_id": bid,
                "t1": t1_final,
                "t2": t2_final,
                "adjudicated": adjudicated,
                "adjudication_reason": reason,
                "annotator1_t1": dict(a1_rows[bid]["t1"]),
                "annotator2_t1": dict(a2_rows[bid]["t1"]),
                "annotator1_t2": dict(a1_rows[bid]["t2"]),
                "annotator2_t2": dict(a2_rows[bid]["t2"]),
            }
        )

    gold_rows.sort(key=lambda r: (r["item_id"], r["model"]))
    _atomic_write_jsonl(out_gold_jsonl, gold_rows)
    return {
        "status": "OK",
        "out_gold_jsonl": str(out_gold_jsonl),
        "n_gold_records": len(gold_rows),
        "n_adjudicated": sum(1 for r in gold_rows if r["adjudicated"]),
        "n_unanimous": sum(1 for r in gold_rows if not r["adjudicated"]),
        "t1_faithful_count": sum(1 for r in gold_rows if r["t1"]["overall_faithful"]),
        "t2_faithful_count": sum(1 for r in gold_rows if r["t2"]["overall_faithful"]),
    }


# ---------------------------------------------------------------------------
# Subcommand 4: eval-stats
# ---------------------------------------------------------------------------


def _arm_decision_binary(rec: dict[str, Any], arm: str) -> str:
    if arm == "v2":
        return GPU_RUNNER.extract_binary_decision(rec["verifier_v2"])
    if arm == "v1":
        return GPU_RUNNER.extract_binary_decision(rec["verifier_v1"])
    if arm == "majority_vote":
        return GPU_RUNNER.compute_majority_vote(
            rec["schema_only"], rec["self_check"], rec["cross_judge"]
        )
    return GPU_RUNNER.extract_binary_decision(rec[arm])


def _extract_judge_defects(verdict_str: str) -> set[str]:
    s = verdict_str.strip()
    if s == "ACCEPT" or s.startswith("ACCEPT "):
        return set()
    if any(err in s for err in ("FAIL-JSON-PARSE", "FAIL-THINK-UNCLOSED", "FAIL-JUDGE-SCHEMA", "FAIL-JSON-EMPTY", "FAIL-JSON-NOT-OBJECT", "SKIPPED_")):
        return set()
    inner = s
    if "(" in s and ")" in s:
        start = s.find("(")
        end = s.rfind(")")
        if end > start:
            inner = s[start + 1 : end]
    low = inner.lower()
    found: set[str] = set()
    if "omission" in low:
        found.add("omission")
    if "collapse" in low:
        found.add("collapse")
    if "role-swap" in low or "role_swap" in low or "role swap" in low:
        found.add("role_swap")
    if "extra-atom" in low or "extra_atom" in low or "extra atom" in low:
        found.add("extra_atom")
    if "ambiguous" in low:
        found.add("ambiguous")
    return found


def _recompute_full_failures_by_key(
    records: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], dict[str, tuple[str, ...]]]:
    inv_cache: dict[str, Any] = {}
    out: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {}
    for rec in records:
        parsed_ans = rec.get("parsed_answer")
        if parsed_ans is None:
            continue
        nodes, _, _ = GPU_RUNNER.validate_and_build_ast(parsed_ans)
        if nodes is None:
            continue
        item_id = rec["item_id"]
        if item_id not in items_by_id:
            raise ValueError(
                f"eval_json is missing item_id {item_id!r} required for full failure recomputation"
            )
        if item_id not in inv_cache:
            inv_cache[item_id] = compile_inventory_v2(items_by_id[item_id]["text"], None)
        inv = inv_cache[item_id]
        v2_res = verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True)
        v1_failures = decide_mapping_v1_failures(inv, None, nodes)
        out[(item_id, rec["model"])] = {
            "v2": tuple(v2_res.failures),
            "v1": tuple(v1_failures),
        }
    return out


def _extract_arm_predicted_defects(
    rec: dict[str, Any],
    arm: str,
    *,
    recomputed_failures: dict[str, tuple[str, ...]] | None = None,
) -> set[str]:
    if arm == "v2":
        if recomputed_failures is not None and "v2" in recomputed_failures:
            code_list = [str(c) for c in recomputed_failures["v2"]]
        else:
            codes = rec.get("verifier_v2_failures")
            code_list = [str(c) for c in codes] if isinstance(codes, list) else [str(rec["verifier_v2"])]
        out: set[str] = set()
        for c in code_list:
            if c == FAIL_OMISSION:
                out.add("omission")
            elif c == FAIL_COLLAPSE:
                out.add("collapse")
            elif c == FAIL_EXTRA:
                out.add("extra_atom")
            elif c == FAIL_AMBIGUOUS:
                out.add("ambiguous")
            elif c == "FAIL-ROLE-SWAP":
                out.add("role_swap")
        return out
    if arm == "v1":
        if recomputed_failures is not None and "v1" in recomputed_failures:
            code_list = [str(c) for c in recomputed_failures["v1"]]
        else:
            codes = rec.get("verifier_v1_failures")
            code_list = [str(c) for c in codes] if isinstance(codes, list) else [str(rec["verifier_v1"])]
        out = set()
        for c in code_list:
            if c == "FAIL-OMISSION":
                out.add("omission")
            elif c == "FAIL-COLLAPSE":
                out.add("collapse")
            elif c in ("FAIL-SPURIOUS-ATOM", "FAIL-EXTRA"):
                out.add("extra_atom")
            elif c == "FAIL-AMBIGUOUS":
                out.add("ambiguous")
        return out
    if arm == "schema_only":
        return set()
    if arm == "self_check":
        return _extract_judge_defects(str(rec["self_check"]))
    if arm == "cross_judge":
        return _extract_judge_defects(str(rec["cross_judge"]))
    if arm == "majority_vote":
        sc = _extract_judge_defects(str(rec["self_check"]))
        cj = _extract_judge_defects(str(rec["cross_judge"]))
        return sc & cj
    raise ValueError(f"Unsupported arm: {arm}")


def _compute_binary_classification_metrics(
    preds: list[bool], golds: list[bool]
) -> dict[str, Any]:
    n = len(golds)
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    acc = (tp + tn) / n if n > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    tnr = tn / (tn + fp) if (tn + fp) > 0 else None
    bal_acc = 0.5 * (tpr + tnr) if (tpr is not None and tnr is not None) else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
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
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accept_rate": round((tp + fp) / n, 6) if n > 0 else 0.0,
    }


def _safe_run_power(
    audit_stats_mod: Any, *, b01: int, b10: int, n: int, alpha: float = 0.05, power: float = 0.80
) -> dict[str, Any]:
    if n <= 0:
        return {"status": "empty_sample", "required_n": None}
    p01 = b01 / n
    p10 = b10 / n
    if abs(p01 - p10) <= 1e-12:
        return {
            "status": "undefined_zero_effect_size",
            "p01": round(p01, 6),
            "p10": round(p10, 6),
            "required_n": None,
        }
    return audit_stats_mod.run_power(p01=p01, p10=p10, alpha=alpha, power=power)


def _na_single_model_arm_metrics(
    na_count: int, *, include_defects: bool
) -> dict[str, Any]:
    if not include_defects:
        return {
            "status": "N/A_SINGLE_MODEL",
            "accuracy": "N/A_SINGLE_MODEL",
            "balanced_accuracy": "N/A_SINGLE_MODEL",
            "accept_rate": "N/A_SINGLE_MODEL",
            "n": 0,
            "na_single_model_count": na_count,
        }
    return {
        "status": "N/A_SINGLE_MODEL",
        "n": 0,
        "na_single_model_count": na_count,
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
        "support_pos": 0,
        "pred_pos": 0,
        "accuracy": "N/A_SINGLE_MODEL",
        "balanced_accuracy": "N/A_SINGLE_MODEL",
        "tpr": "N/A_SINGLE_MODEL",
        "tnr": "N/A_SINGLE_MODEL",
        "precision": "N/A_SINGLE_MODEL",
        "recall": "N/A_SINGLE_MODEL",
        "f1": "N/A_SINGLE_MODEL",
        "accept_rate": "N/A_SINGLE_MODEL",
        "defect_metrics": {
            defect: {
                "status": "N/A_SINGLE_MODEL",
                "n": 0,
                "tp": 0,
                "fp": 0,
                "tn": 0,
                "fn": 0,
                "support_pos": 0,
                "pred_pos": 0,
                "precision": "N/A_SINGLE_MODEL",
                "recall": "N/A_SINGLE_MODEL",
                "f1": "N/A_SINGLE_MODEL",
            }
            for defect in DEFECT_DIMS
        },
    }


def _score_arm_for_cohort(
    records: list[dict[str, Any]],
    gold_by_key: dict[tuple[str, str], dict[str, Any]],
    track: str,
    arm: str,
    recomputed_failures_by_key: dict[tuple[str, str], dict[str, tuple[str, ...]]] | None,
) -> tuple[list[bool | None], dict[str, Any]]:
    decisions = [_arm_decision_binary(r, arm) for r in records]
    valid_indices = [i for i, d in enumerate(decisions) if d != "N/A_SINGLE_MODEL"]
    na_count = len(records) - len(valid_indices)
    preds_or_none: list[bool | None] = [
        None if d == "N/A_SINGLE_MODEL" else (d == "ACCEPT")
        for d in decisions
    ]
    if records and not valid_indices:
        return preds_or_none, _na_single_model_arm_metrics(na_count, include_defects=True)

    valid_records = [records[i] for i in valid_indices]
    valid_preds = [decisions[i] == "ACCEPT" for i in valid_indices]
    valid_golds = [
        bool(gold_by_key[(r["item_id"], r["model"])][track]["overall_faithful"])
        for r in valid_records
    ]
    overall_m = _compute_binary_classification_metrics(valid_preds, valid_golds)
    if na_count > 0:
        overall_m["na_single_model_count"] = na_count
    defect_m: dict[str, Any] = {}
    for defect in DEFECT_DIMS:
        d_golds = [
            bool(gold_by_key[(r["item_id"], r["model"])][track][defect])
            for r in valid_records
        ]
        d_preds = [
            defect
            in _extract_arm_predicted_defects(
                r,
                arm,
                recomputed_failures=(
                    recomputed_failures_by_key.get((r["item_id"], r["model"]))
                    if recomputed_failures_by_key is not None
                    else None
                ),
            )
            for r in valid_records
        ]
        dm = _compute_binary_classification_metrics(d_preds, d_golds)
        defect_m[defect] = {
            k: dm[k]
            for k in ("tp", "fp", "tn", "fn", "support_pos", "pred_pos", "precision", "recall", "f1")
        }
    overall_m["defect_metrics"] = defect_m
    return preds_or_none, overall_m


def _compute_cohort_stats(
    *,
    cohort_name: str,
    records: list[dict[str, Any]],
    gold_by_key: dict[tuple[str, str], dict[str, Any]],
    long_table_t1_path: Path,
    long_table_t2_path: Path,
    audit_stats_mod: Any,
    recomputed_failures_by_key: dict[tuple[str, str], dict[str, tuple[str, ...]]] | None = None,
    defect_f1_source: str = "primary_code_only",
    n_boot: int = 10000,
    seed: int = 202603,
) -> dict[str, Any]:
    gold_t1 = {(r["item_id"], r["model"]): bool(gold_by_key[(r["item_id"], r["model"])]["t1"]["overall_faithful"]) for r in records}
    gold_t2 = {(r["item_id"], r["model"]): bool(gold_by_key[(r["item_id"], r["model"])]["t2"]["overall_faithful"]) for r in records}
    long_t1 = GPU_RUNNER.export_long_table_6arms(records, gold_truth_by_key=gold_t1)
    long_t2 = GPU_RUNNER.export_long_table_6arms(records, gold_truth_by_key=gold_t2)
    _atomic_write_jsonl(long_table_t1_path, long_t1)
    _atomic_write_jsonl(long_table_t2_path, long_t2)

    n_items = len({r["item_id"] for r in records})
    n_records = len(records)
    tracks_out: dict[str, Any] = {}
    baselines = ("self_check", "cross_judge", "majority_vote", "schema_only", "v1")

    for track, lt_path, long_rows in (
        ("t1", long_table_t1_path, long_t1),
        ("t2", long_table_t2_path, long_t2),
    ):
        golds_faithful = [bool(gold_by_key[(r["item_id"], r["model"])][track]["overall_faithful"]) for r in records]
        arm_metrics: dict[str, Any] = {}
        arm_preds_by_name: dict[str, list[bool | None]] = {}
        for arm in ARMS:
            preds_or_none, overall_m = _score_arm_for_cohort(
                records, gold_by_key, track, arm, recomputed_failures_by_key
            )
            arm_preds_by_name[arm] = preds_or_none
            arm_metrics[arm] = overall_m

        all_strict_bool = all(isinstance(row.get("correct"), bool) for row in long_rows)
        applicable_baselines = [
            b
            for b in baselines
            if any(
                vp is not None and bp is not None
                for vp, bp in zip(arm_preds_by_name["v2"], arm_preds_by_name[b])
            )
        ]
        n_tests_mc = len(baselines) if all_strict_bool else max(1, len(applicable_baselines))

        boot_vs_baselines: dict[str, Any] = {}
        mcnemar_vs_baselines: dict[str, Any] = {}
        for base in baselines:
            paired_indices = [
                i
                for i, (vp, bp) in enumerate(
                    zip(arm_preds_by_name["v2"], arm_preds_by_name[base])
                )
                if vp is not None and bp is not None
            ]
            if not paired_indices:
                boot_vs_baselines[base] = {
                    "status": "N/A_SINGLE_MODEL",
                    "n_clusters": 0,
                    "n_records": 0,
                }
                mcnemar_vs_baselines[base] = {
                    "status": "N/A_SINGLE_MODEL",
                    "b01": 0,
                    "b10": 0,
                    "n_discordant": 0,
                    "p_value": None,
                    "significant": None,
                    "alpha_adjusted": None,
                    "correction": "bonferroni",
                    "alternative": "two-sided",
                }
                continue

            if all_strict_bool and len(paired_indices) == len(records):
                if n_items >= 2:
                    boot_res, boot_code = audit_stats_mod.run_cluster_bootstrap(
                        input_path=lt_path,
                        treatment="v2",
                        control=base,
                        expected_arms_raw=",".join(ARMS),
                        n_boot=n_boot,
                        seed=seed,
                        alpha=0.05,
                        margin=0.05,
                        require_non_inferior=True,
                    )
                    boot_res["exit_code"] = boot_code
                    boot_vs_baselines[base] = boot_res
                else:
                    boot_vs_baselines[base] = {
                        "status": "INSUFFICIENT_CLUSTERS",
                        "n_clusters": n_items,
                    }
            else:
                paired_keys = {(records[i]["item_id"], records[i]["model"]) for i in paired_indices}
                paired_item_count = len({k[0] for k in paired_keys})
                if paired_item_count >= 2:
                    filtered_rows = [
                        row
                        for row in long_rows
                        if row.get("arm") in ("v2", base)
                        and (row.get("item_id"), row.get("model")) in paired_keys
                        and isinstance(row.get("correct"), bool)
                    ]
                    with tempfile.TemporaryDirectory() as tmp_boot_dir:
                        tmp_lt_path = Path(tmp_boot_dir) / f"paired_{track}_{base}.jsonl"
                        _atomic_write_jsonl(tmp_lt_path, filtered_rows)
                        boot_res, boot_code = audit_stats_mod.run_cluster_bootstrap(
                            input_path=tmp_lt_path,
                            treatment="v2",
                            control=base,
                            expected_arms_raw=f"v2,{base}",
                            n_boot=n_boot,
                            seed=seed,
                            alpha=0.05,
                            margin=0.05,
                            require_non_inferior=True,
                        )
                    boot_res["exit_code"] = boot_code
                    boot_vs_baselines[base] = boot_res
                else:
                    boot_vs_baselines[base] = {
                        "status": "INSUFFICIENT_CLUSTERS",
                        "n_clusters": paired_item_count,
                    }

            b01 = 0
            b10 = 0
            for idx in paired_indices:
                g_ok = golds_faithful[idx]
                v_ok = arm_preds_by_name["v2"][idx] == g_ok
                b_ok = arm_preds_by_name[base][idx] == g_ok
                if (not b_ok) and v_ok:
                    b01 += 1
                elif b_ok and (not v_ok):
                    b10 += 1
            mcnemar_res = audit_stats_mod.run_mcnemar(
                b01=b01,
                b10=b10,
                input_path=None,
                alpha_raw="0.05",
                n_tests=n_tests_mc,
                correction="bonferroni",
                alternative="two-sided",
            )
            mcnemar_vs_baselines[base] = mcnemar_res

        v2_vs_sc_mc = mcnemar_vs_baselines["self_check"]
        if v2_vs_sc_mc.get("status") == "N/A_SINGLE_MODEL":
            power_res = {"status": "N/A_SINGLE_MODEL", "required_n": None}
        else:
            paired_sc_n = sum(
                1
                for vp, bp in zip(arm_preds_by_name["v2"], arm_preds_by_name["self_check"])
                if vp is not None and bp is not None
            )
            power_res = _safe_run_power(
                audit_stats_mod,
                b01=v2_vs_sc_mc["b01"],
                b10=v2_vs_sc_mc["b10"],
                n=paired_sc_n,
            )

        # Descriptive per-dataset breakdown (explicitly flagged n_items=20 descriptive_only)
        by_dataset: dict[str, Any] = {}
        for ds in sorted({r["dataset"] for r in records}):
            ds_recs = [r for r in records if r["dataset"] == ds]
            ds_items = len({r["item_id"] for r in ds_recs})
            ds_golds = [bool(gold_by_key[(r["item_id"], r["model"])][track]["overall_faithful"]) for r in ds_recs]
            ds_arms: dict[str, Any] = {}
            for arm in ARMS:
                ds_decisions = [_arm_decision_binary(r, arm) for r in ds_recs]
                ds_valid_idx = [i for i, d in enumerate(ds_decisions) if d != "N/A_SINGLE_MODEL"]
                ds_na_cnt = len(ds_recs) - len(ds_valid_idx)
                if ds_recs and not ds_valid_idx:
                    ds_arms[arm] = _na_single_model_arm_metrics(ds_na_cnt, include_defects=False)
                else:
                    ds_preds = [ds_decisions[i] == "ACCEPT" for i in ds_valid_idx]
                    ds_valid_golds = [ds_golds[i] for i in ds_valid_idx]
                    dm = _compute_binary_classification_metrics(ds_preds, ds_valid_golds)
                    arm_entry: dict[str, Any] = {
                        "accuracy": dm["accuracy"],
                        "balanced_accuracy": dm["balanced_accuracy"],
                        "accept_rate": dm["accept_rate"],
                        "n": dm["n"],
                    }
                    if ds_na_cnt > 0:
                        arm_entry["na_single_model_count"] = ds_na_cnt
                    ds_arms[arm] = arm_entry
            by_dataset[ds] = {
                "n_items": ds_items,
                "n_records": len(ds_recs),
                "descriptive_only": True,
                "scope_note": f"n_items={ds_items} descriptive_only",
                "gold_faithful_rate": round(sum(ds_golds) / len(ds_golds), 6) if ds_golds else 0.0,
                "arms": ds_arms,
            }

        tracks_out[track] = {
            "defect_f1_source": defect_f1_source,
            "gold_faithful_count": sum(golds_faithful),
            "gold_faithful_rate": round(sum(golds_faithful) / n_records, 6) if n_records else 0.0,
            "gold_defect_counts": {
                d: sum(1 for r in records if gold_by_key[(r["item_id"], r["model"])][track][d])
                for d in DEFECT_DIMS
            },
            "arms": arm_metrics,
            "v2_vs_baselines_cluster_bootstrap": boot_vs_baselines,
            "v2_vs_baselines_mcnemar_bonferroni": mcnemar_vs_baselines,
            "power_v2_vs_self_check": power_res,
            "by_dataset": by_dataset,
        }

    return {
        "cohort": cohort_name,
        "n_items": n_items,
        "n_records": n_records,
        "tracks": tracks_out,
    }


def _summarize_parse_status(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, dict[str, int]] = {}
    for model in sorted({r["model"] for r in records}):
        m_recs = [r for r in records if r["model"] == model]
        json_fail = sum(1 for r in m_recs if r.get("parsed_answer") is None)
        schema_fail = sum(
            1
            for r in m_recs
            if r.get("parsed_answer") is not None and r.get("verifier_v2") == "FAIL-SCHEMA-AST"
        )
        total_fail = json_fail + schema_fail
        by_model[model] = {
            "n": len(m_recs),
            "json_parse_fail_count": json_fail,
            "schema_ast_fail_count": schema_fail,
            "total_parse_fail_count": total_fail,
            "parse_fail_rate": round(total_fail / len(m_recs), 6) if m_recs else 0.0,
        }
    total_fail_all = sum(v["total_parse_fail_count"] for v in by_model.values())
    return {
        "total_records": len(records),
        "total_parse_fail_count": total_fail_all,
        "parse_fail_rate": round(total_fail_all / len(records), 6) if records else 0.0,
        "by_model": by_model,
    }


def _is_parsed_ast_ok(rec: dict[str, Any]) -> bool:
    return rec.get("parsed_answer") is not None and rec.get("verifier_v2") != "FAIL-SCHEMA-AST"


def _compute_eval250_sensitivity(
    *,
    eval_records: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    def _cohort_rates(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        n_items = len({r["item_id"] for r in sub})
        accept_counts: dict[str, int | str] = {}
        accept_rates: dict[str, float | str] = {}
        for arm in ARMS:
            decisions = [_arm_decision_binary(r, arm) for r in sub]
            valid = [d for d in decisions if d != "N/A_SINGLE_MODEL"]
            if n > 0 and not valid:
                accept_counts[arm] = "N/A_SINGLE_MODEL"
                accept_rates[arm] = "N/A_SINGLE_MODEL"
            elif valid:
                acc_cnt = sum(1 for d in valid if d == "ACCEPT")
                accept_counts[arm] = acc_cnt
                accept_rates[arm] = round(acc_cnt / len(valid), 6)
            else:
                accept_counts[arm] = 0
                accept_rates[arm] = 0.0
        return {
            "n_items": n_items,
            "n_records": n,
            "arm_accept_counts": accept_counts,
            "arm_accept_rates": accept_rates,
            "parse_summary": _summarize_parse_status(sub),
        }

    parsed_sub = [r for r in eval_records if _is_parsed_ast_ok(r)]
    out: dict[str, Any] = {
        "all": _cohort_rates(eval_records),
        "parsed_only": _cohort_rates(parsed_sub),
    }

    if items_by_id is not None:
        missing_eval_ids = sorted(
            {str(r.get("item_id")) for r in eval_records if r.get("item_id") not in items_by_id}
        )
        if missing_eval_ids:
            raise ValueError(
                f"eval_json is missing {len(missing_eval_ids)} item_id(s) present in eval_records: "
                f"{missing_eval_ids[:5]}"
            )
        non_empty_ids = {
            item_id
            for item_id, item in items_by_id.items()
            if len(compile_inventory_v2(item["text"], None)) > 0
        }
        non_empty_sub = [r for r in eval_records if r["item_id"] in non_empty_ids]
        empty_sub = [r for r in eval_records if r["item_id"] not in non_empty_ids]
        out["non_empty_inv_v2"] = {
            **_cohort_rates(non_empty_sub),
            "empty_inv_v2_record_count": len(empty_sub),
            "empty_inv_v2_item_count": len({r["item_id"] for r in empty_sub}),
        }

        # Light 3 ambiguity breakdown ([NB-S3F-1])
        v1_ambig_recs = [r for r in eval_records if r["verifier_v1"] == FAIL_AMBIGUOUS]
        v2_ambig_recs = [r for r in eval_records if r["verifier_v2"] == FAIL_AMBIGUOUS]
        shifted = [
            r
            for r in eval_records
            if r["verifier_v1"] == FAIL_AMBIGUOUS and r["verifier_v2"] != FAIL_AMBIGUOUS
        ]
        priority_reordered = 0
        reclassified_collapse = 0
        true_eliminated = 0
        true_eliminated_decisions: Counter[str] = Counter()

        for r in shifted:
            item = items_by_id[r["item_id"]]
            inv_v2 = compile_inventory_v2(item["text"], None)
            nodes, _, _ = GPU_RUNNER.validate_and_build_ast(r.get("parsed_answer"))
            if nodes is None:
                continue
            res = verify_mapping_v2(inv_v2, None, nodes, strict_closed_vocab=True)
            if FAIL_AMBIGUOUS in res.failures:
                priority_reordered += 1
            elif res.decision == FAIL_COLLAPSE:
                reclassified_collapse += 1
            else:
                true_eliminated += 1
                true_eliminated_decisions[res.decision] += 1

        both_accept = sum(
            1
            for r in eval_records
            if _arm_decision_binary(r, "v2") == "ACCEPT"
            and _arm_decision_binary(r, "v1") == "ACCEPT"
        )
        both_reject = sum(
            1
            for r in eval_records
            if _arm_decision_binary(r, "v2") != "ACCEPT"
            and _arm_decision_binary(r, "v1") != "ACCEPT"
        )
        v2_rej_v1_acc = sum(
            1
            for r in eval_records
            if _arm_decision_binary(r, "v2") != "ACCEPT"
            and _arm_decision_binary(r, "v1") == "ACCEPT"
        )
        v2_acc_v1_rej = sum(
            1
            for r in eval_records
            if _arm_decision_binary(r, "v2") == "ACCEPT"
            and _arm_decision_binary(r, "v1") != "ACCEPT"
        )
        n_eval = len(eval_records) or 1
        out["light_3_ambiguity_breakdown"] = {
            "v1_ambiguous_count": len(v1_ambig_recs),
            "v1_ambiguous_rate": round(len(v1_ambig_recs) / n_eval, 6),
            "v2_ambiguous_count": len(v2_ambig_recs),
            "v2_ambiguous_rate": round(len(v2_ambig_recs) / n_eval, 6),
            "v1_ambiguous_not_v2_ambiguous_count": len(shifted),
            "priority_reordered_still_has_fail_ambiguous": priority_reordered,
            "reclassified_to_collapse": reclassified_collapse,
            "true_ambiguity_eliminated": true_eliminated,
            "true_ambiguity_eliminated_decisions": dict(sorted(true_eliminated_decisions.items())),
            "v2_vs_v1_contingency": {
                "both_accept": both_accept,
                "both_reject": both_reject,
                "v2_reject_v1_accept": v2_rej_v1_acc,
                "v2_accept_v1_reject": v2_acc_v1_rej,
            },
        }
    else:
        out["non_empty_inv_v2"] = {"status": "skipped_no_eval_json"}
        out["light_3_ambiguity_breakdown"] = {"status": "skipped_no_eval_json"}
    return out


def run_eval_stats(
    *,
    gold_jsonl: Path,
    records_jsonl: Path,
    out_dir: Path,
    eval_json: Path | None = None,
    eval_records_jsonl: Path | None = None,
    audit_stats_path: Path = DEFAULT_AUDIT_STATS_PATH,
    n_boot: int = 10000,
    seed: int = 202603,
) -> dict[str, Any]:
    """Compute Stage 4 statistical evaluations, sensitivity cohorts, and metrics_locked.json."""
    _guard_not_in_plos_data_dir(out_dir, context="eval-stats outputs")
    audit_stats_mod = _load_module("audit_stats_stage4", audit_stats_path)

    gold_rows = _load_jsonl(gold_jsonl)
    gold_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, gr in enumerate(gold_rows, start=1):
        item_id = gr.get("item_id")
        model = gr.get("model")
        if not isinstance(item_id, str) or not isinstance(model, str):
            raise ValueError(f"{gold_jsonl} row {idx}: missing item_id or model")
        key = (item_id, model)
        if key in gold_by_key:
            raise ValueError(f"{gold_jsonl} row {idx}: duplicate key {key}")
        for track in ("t1", "t2"):
            t_obj = gr.get(track)
            if not isinstance(t_obj, dict):
                raise ValueError(f"{gold_jsonl} row {idx}: missing track {track}")
            t_bools = {
                d: parse_strict_bool(t_obj.get(d), context=f"{gold_jsonl} {key} {track}.{d}")
                for d in TRACK_DIMS
            }
            assert_six_dim_invariant(t_bools, blind_id=str(gr.get("blind_id", key)), track=track, source="gold_jsonl")
        gold_by_key[key] = gr

    all_records = _load_jsonl(records_jsonl)
    rec_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, rec in enumerate(all_records, start=1):
        key = (rec.get("item_id"), rec.get("model"))
        if not isinstance(key[0], str) or not isinstance(key[1], str):
            raise ValueError(f"{records_jsonl} row {idx}: missing item_id or model")
        if key in rec_by_key:
            raise ValueError(f"{records_jsonl} row {idx}: duplicate key {key}")
        rec_by_key[key] = rec

    matched_records: list[dict[str, Any]] = []
    for key in sorted(gold_by_key.keys()):
        if key not in rec_by_key:
            raise ValueError(f"Missing record in {records_jsonl} for gold key {key}")
        matched_records.append(rec_by_key[key])

    items_by_id = _load_eval_items_by_id(eval_json) if eval_json is not None else None
    if items_by_id is not None:
        missing_text_ids = sorted(
            {r["item_id"] for r in matched_records if r["item_id"] not in items_by_id}
        )
        if missing_text_ids:
            raise ValueError(
                f"{eval_json} is missing item_ids from gold_jsonl: {missing_text_ids[:5]}"
            )
    recomputed_by_key = (
        _recompute_full_failures_by_key(matched_records, items_by_id)
        if items_by_id is not None
        else None
    )
    defect_f1_source = (
        "full_failures_recomputed" if items_by_id is not None else "primary_code_only"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    lt_t1_path = out_dir / "long_table_human100_t1.jsonl"
    lt_t2_path = out_dir / "long_table_human100_t2.jsonl"

    all_stats = _compute_cohort_stats(
        cohort_name="all",
        records=matched_records,
        gold_by_key=gold_by_key,
        long_table_t1_path=lt_t1_path,
        long_table_t2_path=lt_t2_path,
        audit_stats_mod=audit_stats_mod,
        recomputed_failures_by_key=recomputed_by_key,
        defect_f1_source=defect_f1_source,
        n_boot=n_boot,
        seed=seed,
    )

    # Sensitivity cohort 1: [NB-S3R4-3] parsed_only
    parsed_records = [r for r in matched_records if _is_parsed_ast_ok(r)]
    sens_dir = out_dir / "_sensitivity_long_tables"
    parsed_stats = _compute_cohort_stats(
        cohort_name="parsed_only",
        records=parsed_records,
        gold_by_key=gold_by_key,
        long_table_t1_path=sens_dir / "long_table_human100_parsed_only_t1.jsonl",
        long_table_t2_path=sens_dir / "long_table_human100_parsed_only_t2.jsonl",
        audit_stats_mod=audit_stats_mod,
        recomputed_failures_by_key=recomputed_by_key,
        defect_f1_source=defect_f1_source,
        n_boot=n_boot,
        seed=seed,
    )
    parsed_stats["excluded_parse_fail_count"] = len(matched_records) - len(parsed_records)
    parsed_stats["parse_summary_all"] = _summarize_parse_status(matched_records)

    # Sensitivity cohort 2: [NB-S3R3-4] non_empty_inv_v2
    if items_by_id is not None:
        empty_inv_ids = {
            item_id
            for item_id in {r["item_id"] for r in matched_records}
            if len(compile_inventory_v2(items_by_id[item_id]["text"], None)) == 0
        }
        non_empty_records = [r for r in matched_records if r["item_id"] not in empty_inv_ids]
        non_empty_stats = _compute_cohort_stats(
            cohort_name="non_empty_inv_v2",
            records=non_empty_records,
            gold_by_key=gold_by_key,
            long_table_t1_path=sens_dir / "long_table_human100_non_empty_inv_v2_t1.jsonl",
            long_table_t2_path=sens_dir / "long_table_human100_non_empty_inv_v2_t2.jsonl",
            audit_stats_mod=audit_stats_mod,
            recomputed_failures_by_key=recomputed_by_key,
            defect_f1_source=defect_f1_source,
            n_boot=n_boot,
            seed=seed,
        )
        non_empty_stats["status"] = "computed"
        non_empty_stats["empty_inv_v2_item_count"] = len(empty_inv_ids)
        non_empty_stats["empty_inv_v2_record_count"] = len(matched_records) - len(non_empty_records)
    else:
        non_empty_stats = {"status": "skipped_no_eval_json"}

    eval250_sensitivity: dict[str, Any] | None = None
    if eval_records_jsonl is not None:
        eval_recs = _load_jsonl(eval_records_jsonl)
        eval250_sensitivity = _compute_eval250_sensitivity(
            eval_records=eval_recs, items_by_id=items_by_id
        )

    primary_boot = all_stats["tracks"]["t1"]["v2_vs_baselines_cluster_bootstrap"]["self_check"]
    primary_endpoint = {
        "track": "t1",
        "metric": "overall_faithful_accuracy",
        "treatment": "v2",
        "control": "self_check",
        "n_clusters": all_stats["n_items"],
        "n_records": all_stats["n_records"],
        "n_boot": n_boot,
        "seed": seed,
        "alpha": 0.05,
        "non_inferiority_margin": 0.05,
        "cluster_bootstrap": primary_boot,
        "power_observed": all_stats["tracks"]["t1"]["power_v2_vs_self_check"],
    }

    metrics_locked: dict[str, Any] = {
        "defect_f1_source": defect_f1_source,
        "metadata": {
            "defect_f1_source": defect_f1_source,
            "n_gold_records": len(matched_records),
            "n_gold_items": all_stats["n_items"],
            "models": sorted({r["model"] for r in matched_records}),
            "datasets": sorted({r["dataset"] for r in matched_records}),
            "n_adjudicated": sum(1 for r in gold_rows if r.get("adjudicated")),
            "gold_jsonl_sha256": _sha256_file(gold_jsonl),
            "records_jsonl_sha256": _sha256_file(records_jsonl),
            "audit_stats_path": str(audit_stats_path),
            "long_table_human100_t1": str(lt_t1_path),
            "long_table_human100_t2": str(lt_t2_path),
        },
        "primary_endpoint": primary_endpoint,
        "tracks": all_stats["tracks"],
        "sensitivity_cohorts_human100": {
            "all": {
                "n_items": all_stats["n_items"],
                "n_records": all_stats["n_records"],
                "t1_arm_accuracy": {
                    arm: all_stats["tracks"]["t1"]["arms"][arm]["accuracy"] for arm in ARMS
                },
                "t2_arm_accuracy": {
                    arm: all_stats["tracks"]["t2"]["arms"][arm]["accuracy"] for arm in ARMS
                },
                "t1_v2_vs_self_check_bootstrap": all_stats["tracks"]["t1"][
                    "v2_vs_baselines_cluster_bootstrap"
                ]["self_check"],
            },
            "parsed_only": {
                "n_items": parsed_stats["n_items"],
                "n_records": parsed_stats["n_records"],
                "excluded_parse_fail_count": parsed_stats["excluded_parse_fail_count"],
                "parse_summary_all": parsed_stats["parse_summary_all"],
                "t1_arm_accuracy": {
                    arm: parsed_stats["tracks"]["t1"]["arms"][arm]["accuracy"] for arm in ARMS
                },
                "t2_arm_accuracy": {
                    arm: parsed_stats["tracks"]["t2"]["arms"][arm]["accuracy"] for arm in ARMS
                },
                "t1_v2_vs_self_check_bootstrap": parsed_stats["tracks"]["t1"][
                    "v2_vs_baselines_cluster_bootstrap"
                ]["self_check"],
            },
            "non_empty_inv_v2": (
                {
                    "status": "computed",
                    "n_items": non_empty_stats["n_items"],
                    "n_records": non_empty_stats["n_records"],
                    "empty_inv_v2_item_count": non_empty_stats["empty_inv_v2_item_count"],
                    "empty_inv_v2_record_count": non_empty_stats["empty_inv_v2_record_count"],
                    "t1_arm_accuracy": {
                        arm: non_empty_stats["tracks"]["t1"]["arms"][arm]["accuracy"]
                        for arm in ARMS
                    },
                    "t2_arm_accuracy": {
                        arm: non_empty_stats["tracks"]["t2"]["arms"][arm]["accuracy"]
                        for arm in ARMS
                    },
                    "t1_v2_vs_self_check_bootstrap": non_empty_stats["tracks"]["t1"][
                        "v2_vs_baselines_cluster_bootstrap"
                    ]["self_check"],
                }
                if non_empty_stats.get("status") == "computed"
                else non_empty_stats
            ),
        },
        "eval_250_sensitivity": eval250_sensitivity,
    }

    metrics_path = out_dir / "metrics_locked.json"
    _atomic_write_json(metrics_path, metrics_locked)
    return {
        "status": "OK",
        "metrics_locked_json": str(metrics_path),
        "long_table_human100_t1": str(lt_t1_path),
        "long_table_human100_t2": str(lt_t2_path),
        "primary_endpoint": primary_endpoint,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 4 human_100 dual-blind preparation, IAA, merge, and stats."
    )
    parser.add_argument(
        "--json", action="store_true", dest="json_global", help="Emit JSON output."
    )
    parser.add_argument(
        "--audit-stats-path",
        type=Path,
        default=None,
        dest="audit_stats_path_global",
        help="Optional override path to audit_stats.py.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # backfill
    p_bf = subparsers.add_parser(
        "backfill", help="Backfill candidate_ast_json into blinded annotator CSVs."
    )
    p_bf.add_argument("--json", action="store_true", dest="json_sub")
    p_bf.add_argument("--records-jsonl", type=Path, required=True)
    p_bf.add_argument("--blind-key", type=Path, required=True)
    p_bf.add_argument("--annotator1-csv", type=Path, required=True)
    p_bf.add_argument("--annotator2-csv", type=Path, required=True)
    p_bf.add_argument("--out-dir", type=Path, default=DEFAULT_BACKFILL_OUT_DIR)
    p_bf.add_argument("--eval-manifest", type=Path, default=None)
    p_bf.add_argument("--eval-json", type=Path, default=None)
    p_bf.add_argument("--eval-ids-json", type=Path, default=None)
    p_bf.add_argument("--human-ids-json", type=Path, default=None)
    p_bf.add_argument("--expected-split", type=str, default="eval_250")
    p_bf.add_argument("--expected-sentences", type=int, default=100)

    # validate-iaa
    p_iaa = subparsers.add_parser(
        "validate-iaa", help="Validate annotator CSVs, compute IAA, export disagreements."
    )
    p_iaa.add_argument("--json", action="store_true", dest="json_sub")
    p_iaa.add_argument("--annotator1-csv", type=Path, required=True)
    p_iaa.add_argument("--annotator2-csv", type=Path, required=True)
    p_iaa.add_argument("--out-dir", type=Path, required=True)

    # merge-gold
    p_mg = subparsers.add_parser(
        "merge-gold", help="Merge adjudicated disagreements and unblind Gold JSONL."
    )
    p_mg.add_argument("--json", action="store_true", dest="json_sub")
    p_mg.add_argument("--annotator1-csv", type=Path, required=True)
    p_mg.add_argument("--annotator2-csv", type=Path, required=True)
    p_mg.add_argument("--adjudicated-csv", type=Path, required=True)
    p_mg.add_argument("--blind-key-resolved", type=Path, required=True)
    p_mg.add_argument("--out-gold-jsonl", type=Path, required=True)

    # eval-stats
    p_es = subparsers.add_parser(
        "eval-stats", help="Run Stage 4 statistical evaluations and lock metrics_locked.json."
    )
    p_es.add_argument("--json", action="store_true", dest="json_sub")
    p_es.add_argument("--gold-jsonl", type=Path, required=True)
    p_es.add_argument("--records-jsonl", type=Path, required=True)
    p_es.add_argument("--out-dir", type=Path, required=True)
    p_es.add_argument("--eval-json", type=Path, default=None)
    p_es.add_argument("--eval-records-jsonl", type=Path, default=None)
    p_es.add_argument(
        "--audit-stats-path",
        type=Path,
        default=None,
        dest="audit_stats_path_sub",
    )
    p_es.add_argument("--n-boot", type=int, default=10000)
    p_es.add_argument("--seed", type=int, default=202603)

    return parser


def _emit(payload: dict[str, Any], *, use_json: bool) -> None:
    if use_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(", ".join(f"{k}={v}" for k, v in payload.items()))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    use_json = bool(args.json_global or getattr(args, "json_sub", False))

    try:
        if args.subcommand == "backfill":
            res = run_backfill(
                records_jsonl=args.records_jsonl,
                blind_key_path=args.blind_key,
                annotator1_csv=args.annotator1_csv,
                annotator2_csv=args.annotator2_csv,
                out_dir=args.out_dir,
                eval_manifest_path=args.eval_manifest,
                eval_json_path=args.eval_json,
                eval_ids_json_path=args.eval_ids_json,
                human_ids_json_path=args.human_ids_json,
                expected_split=args.expected_split,
                expected_sentences=args.expected_sentences,
            )
            _emit(res, use_json=use_json)
            return 0

        if args.subcommand == "validate-iaa":
            res = run_validate_iaa(
                annotator1_csv=args.annotator1_csv,
                annotator2_csv=args.annotator2_csv,
                out_dir=args.out_dir,
            )
            _emit(res, use_json=use_json)
            return 0

        if args.subcommand == "merge-gold":
            res = run_merge_gold(
                annotator1_csv=args.annotator1_csv,
                annotator2_csv=args.annotator2_csv,
                adjudicated_csv=args.adjudicated_csv,
                blind_key_resolved_path=args.blind_key_resolved,
                out_gold_jsonl=args.out_gold_jsonl,
            )
            _emit(res, use_json=use_json)
            return 0

        if args.subcommand == "eval-stats":
            audit_path = (
                args.audit_stats_path_sub
                or args.audit_stats_path_global
                or DEFAULT_AUDIT_STATS_PATH
            )
            res = run_eval_stats(
                gold_jsonl=args.gold_jsonl,
                records_jsonl=args.records_jsonl,
                out_dir=args.out_dir,
                eval_json=args.eval_json,
                eval_records_jsonl=args.eval_records_jsonl,
                audit_stats_path=audit_path,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            _emit(res, use_json=use_json)
            return 0

        raise ValueError(f"Unknown subcommand: {args.subcommand}")
    except (ValueError, OSError, FileNotFoundError) as exc:
        if use_json:
            print(json.dumps({"error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
