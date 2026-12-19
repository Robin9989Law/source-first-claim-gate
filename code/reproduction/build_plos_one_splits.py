"""Deterministic clean single-sentence dataset builder for PLOS ONE Route A.

Reads the 5 locked raw dataset files, verifies byte sizes and SHA-256 digests,
applies PTB symbol normalization, protective sentence splitting, and strict
single-sentence filtering under the 13 active single-sentence atoms
(SIGMA_ATOMS - {"ASSOCIATED_WITH", "SAME_PRED"}), and writes strictly disjoint
splits: dev_15 (5x3), smoke_20 (5x4), eval_250 (5x50), stratified human_100
(5x20 subset of eval_250), blinded dual-annotator CSV templates, blind key, and
splits_manifest.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
import zipfile

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
R17_PATH = REPO_ROOT / "code" / "implementation" / "r17_source_analyze_e16.py"
RAW_DIR = HERE / "data" / "raw"
DEFAULT_OUT_DIR = HERE / "data" / "plos_one"

PRE_REGISTERED_SEED = 202603
MIN_SENT_LEN = 30
MAX_SENT_LEN = 360
MIN_BOUNDARIES = 2
MAX_BOUNDARIES = 8

N_DEV_PER_DATASET = 3
N_SMOKE_PER_DATASET = 4
N_EVAL_PER_DATASET = 50
N_HUMAN_PER_DATASET = 20

RAW_MANIFEST = {
    "BioRED": {
        "filename": "biored.zip",
        "bytes": 2191684,
        "sha256": "c3032230bd89d22a0923d0df6ae943bc8ea37fba7e42dafa7a8dec21bac02d47",
    },
    "SciERC": {
        "filename": "scierc.jsonl",
        "bytes": 720664,
        "sha256": "04970819bd215fce8c60b3a64fccca15388b49eab2010bdc5f6d322b463568c3",
    },
    "HealthFC": {
        "filename": "healthfc.csv",
        "bytes": 1463876,
        "sha256": "6b832bd2a73af47f7a8d9dcd3c307defa962cff3746c26b33866170a406721c8",
    },
    "NLI4CT-P": {
        "filename": "nli4ct.parquet",
        "bytes": 4125042,
        "sha256": "bb70afde7f16709a465c0b6567d9ec3bbc0765a5f59ae42d644a47d3c42e83e1",
    },
    "CliniFact": {
        "filename": "clinicfact.csv",
        "bytes": 1262625,
        "sha256": "d935566ee0b025b5fe793cb57c56228e1a6939440713312d3d5a3e0acdb4671e",
    },
}

INACTIVE_SINGLE_SENTENCE_ATOMS = frozenset({"ASSOCIATED_WITH", "SAME_PRED"})

ABBREV_PATTERNS = (
    r"e\.g\.",
    r"i\.e\.",
    r"et\s+al\.",
    r"Fig\.",
    r"Figs\.",
    r"vs\.",
    r"No\.",
    r"Nos\.",
    r"Dr\.",
    r"Prof\.",
    r"St\.",
    r"Inc\.",
    r"Ltd\.",
    r"p\.o\.",
    r"i\.v\.",
    r"i\.c\.v\.",
    r"s\.c\.",
    r"i\.p\.",
    r"approx\.",
    r"cf\.",
    r"ca\.",
    r"sp\.",
    r"spp\.",
    r"var\.",
    r"subsp\.",
    r"vol\.",
    r"Vol\.",
    r"eq\.",
    r"Eq\.",
    r"Ref\.",
    r"Refs\.",
    r"Sec\.",
)

PTB_RESIDUE_TOKENS = ("-LRB-", "-RRB-", "-LSB-", "-RSB-", "-LCB-", "-RCB-")

BLIND_CSV_COLUMNS = [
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


def _load_r17():
    spec = importlib.util.spec_from_file_location("r17_source_analyze_e16", R17_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load r17 module from {R17_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["r17_source_analyze_e16"] = mod
    spec.loader.exec_module(mod)
    return mod


R17 = _load_r17()
SIGMA_ATOMS = R17.SIGMA_ATOMS
EVENT_ATOMS = R17.EVENT_ATOMS
ACTIVE_SINGLE_SENTENCE_ATOMS = SIGMA_ATOMS - INACTIVE_SINGLE_SENTENCE_ATOMS
compile_inventory = R17.compile_inventory


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_files(raw_dir: Path = RAW_DIR) -> dict[str, dict]:
    verified: dict[str, dict] = {}
    for dataset, meta in RAW_MANIFEST.items():
        path = raw_dir / meta["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file for {dataset}: {path}")
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != meta["bytes"] or digest != meta["sha256"]:
            raise RuntimeError(
                f"Raw checksum mismatch for {dataset} ({path}): "
                f"got size={size}, sha256={digest}; expected size={meta['bytes']}, sha256={meta['sha256']}"
            )
        verified[dataset] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "bytes": size,
            "sha256": digest,
        }
    return verified


def normalize_ptb(text: str) -> str:
    s = text.replace("\r\n", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    replacements = {
        "-LRB-": "(",
        "-RRB-": ")",
        "-LSB-": "[",
        "-RSB-": "]",
        "-LCB-": "{",
        "-RCB-": "}",
        "``": '"',
        "''": '"',
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    s = re.sub(r"\s+([,.;:?!%)\]\}])", r"\1", s)
    s = re.sub(r"([(\[\{])\s+", r"\1", s)
    s = re.sub(r"\s+(['’](?:s|t|re|ve|ll|d|m)\b)", r"\1", s, flags=re.I)
    s = re.sub(r"\s+n't\b", "n't", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def protect_and_split(text: str) -> list[str]:
    s = normalize_ptb(text)
    if not s:
        return []
    holders: dict[str, str] = {}

    def _hold(match: re.Match[str]) -> str:
        token = f"__HOLD_{len(holders)}__"
        holders[token] = match.group(0)
        return token

    masked = re.sub(r"\d+\.\d+", _hold, s)
    for pattern in ABBREV_PATTERNS:
        masked = re.sub(pattern, _hold, masked, flags=re.I)
    masked = re.sub(r"\b[A-Z]\.(?=\s+[A-Z])", _hold, masked)

    parts = re.split(r"(?<=[.!?])\s+(?=[\"\(\[]?[A-Z0-9])", masked)
    out: list[str] = []
    for part in parts:
        for token, val in holders.items():
            part = part.replace(token, val)
        part = part.strip()
        if part:
            out.append(part)
    return out


def has_balanced_brackets(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return False
    return not stack


def is_clean_single_sentence(text: str) -> bool:
    if not (MIN_SENT_LEN <= len(text) <= MAX_SENT_LEN):
        return False
    if not re.match(r"^[A-Z]", text):
        return False
    if text[-1] not in ".?!":
        return False
    if len(text) >= 2 and text[-2] == ".":
        return False
    if re.search(r"\.\d+\.$", text):
        return False
    if not has_balanced_brackets(text):
        return False
    if len(protect_and_split(text)) != 1:
        return False
    if any(ord(ch) < 32 for ch in text):
        return False
    if "¬¨" in text or "\ufffd" in text:
        return False
    if any(tok in text for tok in PTB_RESIDUE_TOKENS):
        return False
    return True


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_raw_candidates(raw_dir: Path = RAW_DIR) -> dict[str, list[tuple[str, str, str]]]:
    """Return {dataset: [(source_record_id, raw_snippet, cleaned_sentence), ...]}."""
    out: dict[str, list[tuple[str, str, str]]] = {}

    biored_rows: list[tuple[str, str, str]] = []
    with zipfile.ZipFile(raw_dir / RAW_MANIFEST["BioRED"]["filename"]) as zf:
        raw_txt = zf.read("BioRED/Train.PubTator").decode("utf-8")
        for line in raw_txt.splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3 and parts[1] in ("t", "a"):
                raw_field = parts[2]
                for s_idx, sent in enumerate(protect_and_split(raw_field)):
                    biored_rows.append((f"{parts[0]}:{parts[1]}:{s_idx}", raw_field, sent))
    out["BioRED"] = biored_rows

    scierc_rows: list[tuple[str, str, str]] = []
    scierc_path = raw_dir / RAW_MANIFEST["SciERC"]["filename"]
    for line in scierc_path.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        doc_key = str(doc["doc_key"])
        for s_idx, tokens in enumerate(doc["sentences"]):
            raw_sent = " ".join(tokens)
            scierc_rows.append((f"{doc_key}:{s_idx}", raw_sent, normalize_ptb(raw_sent)))
    out["SciERC"] = scierc_rows

    healthfc_rows: list[tuple[str, str, str]] = []
    with (raw_dir / RAW_MANIFEST["HealthFC"]["filename"]).open(encoding="utf-8-sig", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_expl = row.get("en_explanation") or ""
            if raw_expl:
                for s_idx, sent in enumerate(protect_and_split(raw_expl)):
                    healthfc_rows.append((f"healthfc_{idx}:{s_idx}", raw_expl, sent))
    out["HealthFC"] = healthfc_rows

    nli_rows: list[tuple[str, str, str]] = []
    table = pq.read_table(raw_dir / RAW_MANIFEST["NLI4CT-P"]["filename"]).to_pylist()
    for idx, row in enumerate(table):
        stmt = row.get("Statement") or ""
        if stmt:
            nli_rows.append((f"nli4ct_{idx}", stmt, normalize_ptb(stmt)))
    out["NLI4CT-P"] = nli_rows

    clinic_rows: list[tuple[str, str, str]] = []
    with (raw_dir / RAW_MANIFEST["CliniFact"]["filename"]).open(encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            abstract = row.get("article_abstract") or ""
            if abstract:
                for s_idx, sent in enumerate(protect_and_split(abstract)):
                    clinic_rows.append((f"clinicfact_{idx}:{s_idx}", abstract, sent))
    out["CliniFact"] = clinic_rows

    return out


def _serialize_inventory(inventory: tuple) -> list[dict]:
    return [
        {
            "boundary_id": b.boundary_id,
            "atom": b.atom,
            "cls": b.cls,
            "span": [b.span[0], b.span[1]],
            "text": b.text,
        }
        for b in inventory
    ]


def build_eligible_pools(
    raw_candidates: dict[str, list[tuple[str, str, str]]],
    *,
    seed: int = PRE_REGISTERED_SEED,
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    pools: dict[str, list[dict]] = {}
    pool_stats: dict[str, dict] = {}
    global_seen_norm_texts: set[str] = set()

    for dataset, rows in raw_candidates.items():
        local_seen_norm_texts: set[str] = set()
        n_clean_dedup = 0
        n_event_hit = 0
        n_gt8_dropped = 0
        n_lt2_dropped = 0
        n_inactive_dropped = 0
        eligible: list[dict] = []

        for source_record_id, raw_snippet, cleaned_sent in rows:
            if not is_clean_single_sentence(cleaned_sent):
                continue
            norm_text = normalize_for_dedup(cleaned_sent)
            if norm_text in local_seen_norm_texts or norm_text in global_seen_norm_texts:
                continue
            local_seen_norm_texts.add(norm_text)
            global_seen_norm_texts.add(norm_text)
            n_clean_dedup += 1

            inventory = compile_inventory(cleaned_sent, None)
            atoms = [b.atom for b in inventory]
            if any(atom in INACTIVE_SINGLE_SENTENCE_ATOMS or atom not in ACTIVE_SINGLE_SENTENCE_ATOMS for atom in atoms):
                n_inactive_dropped += 1
                continue
            if not any(atom in EVENT_ATOMS for atom in atoms):
                continue
            n_event_hit += 1
            if len(inventory) > MAX_BOUNDARIES:
                n_gt8_dropped += 1
                continue
            if len(inventory) < MIN_BOUNDARIES:
                n_lt2_dropped += 1
                continue

            atom_counts = Counter(atoms)
            repeat_atoms = sorted(atom for atom, cnt in atom_counts.items() if cnt >= 2)
            text_sha256 = sha256_bytes(norm_text.encode("utf-8"))
            order_hash = sha256_bytes(f"{seed}:{dataset}:{source_record_id}:{norm_text}".encode("utf-8"))
            item_id = f"{dataset}/{text_sha256[:12]}"

            eligible.append(
                {
                    "item_id": item_id,
                    "dataset": dataset,
                    "task": dataset,
                    "source_record_id": source_record_id,
                    "text": cleaned_sent,
                    "text_sha256": text_sha256,
                    "raw_text_sha256": sha256_bytes(raw_snippet.encode("utf-8")),
                    "order_hash": order_hash,
                    "n_boundaries": len(inventory),
                    "atoms": atoms,
                    "has_repeat_atom": bool(repeat_atoms),
                    "repeat_atoms": repeat_atoms,
                    "inventory": _serialize_inventory(inventory),
                }
            )

        eligible.sort(key=lambda rec: rec["order_hash"])
        pools[dataset] = eligible
        pool_stats[dataset] = {
            "raw_candidate_sentences": len(rows),
            "clean_single_sentences_dedup": n_clean_dedup,
            "event_hit_sentences": n_event_hit,
            "gt8_boundaries_dropped": n_gt8_dropped,
            "lt2_boundaries_dropped": n_lt2_dropped,
            "inactive_atom_dropped": n_inactive_dropped,
            "eligible_pool_total": len(eligible),
            "eligible_repeat_atom_count": sum(1 for rec in eligible if rec["has_repeat_atom"]),
        }

    return pools, pool_stats


def _summarize_split(records: list[dict]) -> dict:
    by_dataset: dict[str, dict] = {}
    for dataset in RAW_MANIFEST:
        sub = [r for r in records if r["dataset"] == dataset]
        by_dataset[dataset] = {
            "total": len(sub),
            "repeat_atom_count": sum(1 for r in sub if r["has_repeat_atom"]),
        }
    return {
        "total": len(records),
        "repeat_atom_count": sum(1 for r in records if r["has_repeat_atom"]),
        "by_dataset": by_dataset,
    }


def _select_human_100(eval_records: list[dict], *, seed: int) -> list[dict]:
    selected: list[dict] = []
    for dataset in RAW_MANIFEST:
        ds_items = [r for r in eval_records if r["dataset"] == dataset]
        if len(ds_items) != N_EVAL_PER_DATASET:
            raise RuntimeError(f"Expected {N_EVAL_PER_DATASET} eval items for {dataset}, got {len(ds_items)}")

        rep_items = [r for r in ds_items if r["has_repeat_atom"]]
        nonrep_items = [r for r in ds_items if not r["has_repeat_atom"]]

        rep_items.sort(key=lambda r: sha256_bytes(f"{seed}:human_100:{r['item_id']}".encode("utf-8")))
        nonrep_items.sort(key=lambda r: sha256_bytes(f"{seed}:human_100:{r['item_id']}".encode("utf-8")))

        n_rep = len(rep_items)
        if n_rep > 0:
            k_rep = min(n_rep, max(1, round(N_HUMAN_PER_DATASET * n_rep / N_EVAL_PER_DATASET)))
        else:
            k_rep = 0
        k_nonrep = N_HUMAN_PER_DATASET - k_rep
        if len(nonrep_items) < k_nonrep:
            raise RuntimeError(f"Insufficient non-repeat items for {dataset}: {len(nonrep_items)} < {k_nonrep}")

        chosen = rep_items[:k_rep] + nonrep_items[:k_nonrep]
        chosen.sort(key=lambda r: sha256_bytes(f"{seed}:human_100_order:{r['item_id']}".encode("utf-8")))
        selected.extend(chosen)

    return selected


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_blind_sheets(
    human_records: list[dict],
    *,
    seed: int,
    out_dir: Path,
) -> tuple[list[dict], list[dict]]:
    rng_slots = random.Random(seed)
    blind_entries: list[dict] = []

    for rec in human_records:
        # Randomize which blind slot (0 vs 1) maps to model_a vs model_b per item
        # so an annotator cannot infer model identity across paired items.
        slot_order = ["model_slot_a", "model_slot_b"]
        rng_slots.shuffle(slot_order)
        for slot_label in slot_order:
            blind_entries.append(
                {
                    "item_id": rec["item_id"],
                    "dataset": rec["dataset"],
                    "text_sha256": rec["text_sha256"],
                    "source_sentence": rec["text"],
                    "blind_model_slot": slot_label,
                }
            )

    # Shuffle the 200 blind entries deterministically before assigning blind_id H001..H200
    rng_id = random.Random(seed + 101)
    rng_id.shuffle(blind_entries)
    for idx, entry in enumerate(blind_entries, start=1):
        entry["blind_id"] = f"H{idx:03d}"

    # Independent randomized presentation orders for Annotator 1 and Annotator 2
    ann1_rows = list(blind_entries)
    ann2_rows = list(blind_entries)
    random.Random(seed + 201).shuffle(ann1_rows)
    random.Random(seed + 301).shuffle(ann2_rows)

    for csv_name, rows in (
        ("human_100_annotator1.csv", ann1_rows),
        ("human_100_annotator2.csv", ann2_rows),
    ):
        csv_path = out_dir / csv_name
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=BLIND_CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "blind_id": row["blind_id"],
                        "source_sentence": row["source_sentence"],
                        "candidate_ast_json": "",
                        "t1_omission": "",
                        "t1_collapse": "",
                        "t1_role_swap": "",
                        "t1_extra_atom": "",
                        "t1_ambiguous": "",
                        "t1_overall_faithful": "",
                        "t2_omission": "",
                        "t2_collapse": "",
                        "t2_role_swap": "",
                        "t2_extra_atom": "",
                        "t2_ambiguous": "",
                        "t2_overall_faithful": "",
                        "annotator_notes": "",
                    }
                )

    blind_key_payload = {
        "seed": seed,
        "n_sentences": len(human_records),
        "n_blind_slots": len(blind_entries),
        "note": "Keep isolated from annotators until Stage 4 dual-blind adjudication completes.",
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
    _write_json(out_dir / "human_100_blind_key.json", blind_key_payload)
    return ann1_rows, ann2_rows


def build_splits(
    *,
    raw_dir: Path = RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = PRE_REGISTERED_SEED,
) -> dict:
    verified_raw = verify_raw_files(raw_dir)
    raw_candidates = load_raw_candidates(raw_dir)
    pools, pool_stats = build_eligible_pools(raw_candidates, seed=seed)

    need_per_dataset = N_DEV_PER_DATASET + N_SMOKE_PER_DATASET + N_EVAL_PER_DATASET
    dev_records: list[dict] = []
    smoke_records: list[dict] = []
    eval_records: list[dict] = []

    for dataset in RAW_MANIFEST:
        pool = pools[dataset]
        if len(pool) < need_per_dataset:
            raise RuntimeError(
                f"{dataset}: eligible pool {len(pool)} < required {need_per_dataset} "
                f"(dev={N_DEV_PER_DATASET}, smoke={N_SMOKE_PER_DATASET}, eval={N_EVAL_PER_DATASET})"
            )
        for rec in pool[:N_DEV_PER_DATASET]:
            dev_records.append({**rec, "split": "dev_15"})
        for rec in pool[N_DEV_PER_DATASET : N_DEV_PER_DATASET + N_SMOKE_PER_DATASET]:
            smoke_records.append({**rec, "split": "smoke_20"})
        for rec in pool[N_DEV_PER_DATASET + N_SMOKE_PER_DATASET : need_per_dataset]:
            eval_records.append({**rec, "split": "eval_250"})

    human_records = _select_human_100(eval_records, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in (
        ("dev_15", dev_records),
        ("smoke_20", smoke_records),
        ("eval_250", eval_records),
    ):
        payload = {
            "split": split_name,
            "seed": seed,
            "active_atoms": sorted(ACTIVE_SINGLE_SENTENCE_ATOMS),
            "inactive_atoms": sorted(INACTIVE_SINGLE_SENTENCE_ATOMS),
            "n_items": len(records),
            "summary": _summarize_split(records),
            "items": records,
        }
        _write_json(out_dir / f"{split_name}.json", payload)
        _write_jsonl(out_dir / f"{split_name}.jsonl", records)

    human_ids_payload = {
        "split": "human_100",
        "parent_split": "eval_250",
        "seed": seed,
        "n_items": len(human_records),
        "summary": _summarize_split(human_records),
        "items": [
            {
                "item_id": r["item_id"],
                "dataset": r["dataset"],
                "has_repeat_atom": r["has_repeat_atom"],
                "repeat_atoms": r["repeat_atoms"],
                "n_boundaries": r["n_boundaries"],
                "text_sha256": r["text_sha256"],
            }
            for r in human_records
        ],
    }
    _write_json(out_dir / "human_100_ids.json", human_ids_payload)

    _build_blind_sheets(human_records, seed=seed, out_dir=out_dir)

    tracked_filenames = [
        "dev_15.json",
        "dev_15.jsonl",
        "smoke_20.json",
        "smoke_20.jsonl",
        "eval_250.json",
        "eval_250.jsonl",
        "human_100_ids.json",
        "human_100_annotator1.csv",
        "human_100_annotator2.csv",
        "human_100_blind_key.json",
    ]
    output_files_meta = {}
    for fname in tracked_filenames:
        fpath = out_dir / fname
        output_files_meta[fname] = {
            "bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }

    manifest = {
        "seed": seed,
        "filter_spec": {
            "min_len": MIN_SENT_LEN,
            "max_len": MAX_SENT_LEN,
            "min_boundaries": MIN_BOUNDARIES,
            "max_boundaries": MAX_BOUNDARIES,
            "min_event_atoms": 1,
            "dedup": "global_normalized_lowercase_whitespace",
            "active_atoms": sorted(ACTIVE_SINGLE_SENTENCE_ATOMS),
            "inactive_atoms": sorted(INACTIVE_SINGLE_SENTENCE_ATOMS),
        },
        "raw_files": verified_raw,
        "pool_stats": pool_stats,
        "splits": {
            "dev_15": _summarize_split(dev_records),
            "smoke_20": _summarize_split(smoke_records),
            "eval_250": _summarize_split(eval_records),
            "human_100": _summarize_split(human_records),
        },
        "output_files": output_files_meta,
    }
    manifest_path = out_dir / "splits_manifest.json"
    _write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PLOS ONE Route A clean single-sentence splits.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=PRE_REGISTERED_SEED)
    args = parser.parse_args()

    manifest = build_splits(raw_dir=args.raw_dir, out_dir=args.out_dir, seed=args.seed)
    summary = {
        "seed": manifest["seed"],
        "splits": manifest["splits"],
        "output_sha256": {k: v["sha256"] for k, v in manifest["output_files"].items()},
        "splits_manifest.json": manifest["manifest_sha256"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
