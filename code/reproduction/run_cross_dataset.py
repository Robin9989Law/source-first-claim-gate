"""Run a 5-dataset x 5-baseline controlled mapping-safety experiment.

The experiment samples real source sentences from public datasets and applies
four deterministic AST perturbations with known mapping labels. It is not the
native task F1 of any source dataset or external extractor.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
OUT = HERE / "cross_dataset_results.json"
SAMPLES = HERE / "data" / "five_dataset_samples.json"
N_PER_DATASET = 50
MAX_BOUNDARIES = 8

spec = importlib.util.spec_from_file_location("r17", ROOT / "implementation" / "r17_source_analyze_e16.py")
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["r17"] = mod
spec.loader.exec_module(mod)

Node = mod.Node
compile_inventory = mod.compile_inventory
decide_mapping = mod.decide_mapping
inclusion_minimal_supports = mod.inclusion_minimal_supports
close_atoms = mod.close_atoms
SIGMA_ATOMS = mod.SIGMA_ATOMS
EVENT_ATOMS = mod.EVENT_ATOMS
FACTUALITY_ATOMS = mod.FACTUALITY_ATOMS
ARGUMENT_ATOMS = mod.ARGUMENT_ATOMS

SOURCES = {
    "BioRED": ("https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/BIORED.zip", "biored.zip"),
    "SciERC": ("https://huggingface.co/datasets/zj88zj/SCIERC/resolve/main/train.json", "scierc.jsonl"),
    "HealthFC": ("https://raw.githubusercontent.com/jvladika/HealthFC/main/Datensatz.csv", "healthfc.csv"),
    "NLI4CT-P": ("https://huggingface.co/datasets/tasksource/nli4ct/resolve/main/data/train-00000-of-00001-ae1f2817db063806.parquet", "nli4ct.parquet"),
    "CliniFact": ("https://raw.githubusercontent.com/ds4dh/CliniFact/main/data/processed/primary_outcome_publication_dataset/test_set.csv", "clinicfact.csv"),
}
SENTENCE = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")


def local(name: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    url, filename = SOURCES[name]
    path = RAW / filename
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def split(text: str) -> list[str]:
    return [item.strip() for item in SENTENCE.split(text.replace("\n", " ")) if 30 <= len(item.strip()) <= 360]


def load_biored() -> list[str]:
    with zipfile.ZipFile(local("BioRED")) as archive:
        raw = archive.read("BioRED/Train.PubTator").decode("utf-8")
    return [sentence for line in raw.splitlines() if len(line.split("|", 2)) == 3
            for sentence in split(line.split("|", 2)[2])]


def load_scierc() -> list[str]:
    return [" ".join(sentence) for line in local("SciERC").read_text().splitlines()
            for sentence in json.loads(line)["sentences"]]


def load_healthfc() -> list[str]:
    with local("HealthFC").open(encoding="utf-8-sig", newline="") as handle:
        return [row["en_explanation"] for row in csv.DictReader(handle) if row.get("en_explanation")]


def load_nli4ct() -> list[str]:
    import pyarrow.parquet as pq
    return [row["Statement"] for row in pq.read_table(local("NLI4CT-P")).to_pylist() if row.get("Statement")]


def load_clinifact() -> list[str]:
    with local("CliniFact").open(encoding="utf-8", newline="") as handle:
        return [row["article_abstract"] for row in csv.DictReader(handle) if row.get("article_abstract")]


LOADERS = {
    "BioRED": load_biored,
    "SciERC": load_scierc,
    "HealthFC": load_healthfc,
    "NLI4CT-P": load_nli4ct,
    "CliniFact": load_clinifact,
}


def select(dataset: str, texts: list[str]) -> tuple[list[str], dict]:
    ordered = sorted(set(texts), key=lambda text: hashlib.sha256((dataset + "\0" + text).encode()).hexdigest())
    result, lengths = [], []
    for text in ordered:
        inventory = compile_inventory(text, None)
        lengths.append(len(inventory))
        if any(item.atom in EVENT_ATOMS for item in inventory):
            if len(inventory) <= MAX_BOUNDARIES:
                result.append(text)
        if len(result) == N_PER_DATASET:
            return result, {
                "eligible_seen": len(lengths),
                "min_boundaries": min(lengths),
                "max_boundaries": max(lengths),
                "mean_boundaries": round(sum(lengths) / len(lengths), 3),
                "max_allowed_boundaries": MAX_BOUNDARIES,
            }
    raise RuntimeError(f"{dataset}: only {len(result)} eligible samples")


def inv_atoms(inventory):
    return {item.atom for item in inventory}


def faithful(inventory):
    return tuple(Node(f"n_{item.boundary_id}", frozenset({item.atom}), (), True) for item in inventory)


def omission(inventory):
    event = next((item.atom for item in inventory if item.atom in EVENT_ATOMS), "TREATS")
    return (Node("event", frozenset({event}), (), True), Node("fact", frozenset({"FACT"}), (), True))


def collapse(inventory):
    return (Node("all", frozenset(inv_atoms(inventory)), (), True),)


def extra(inventory):
    nodes = list(faithful(inventory))
    nodes.append(Node("extra", frozenset({"NEG" if "NEG" not in inv_atoms(inventory) else "ASSOCIATED_WITH"}), (), True))
    return tuple(nodes)


CONSTRUCTIONS = {"faithful": (faithful, "ACCEPT"), "omission": (omission, "REJECT"),
                 "collapse": (collapse, "REJECT"), "extra_atom": (extra, "REJECT")}


def field(source, inventory, nodes):
    needed, seen = {item.cls for item in inventory}, set()
    for node in nodes:
        if node.atoms & EVENT_ATOMS: seen.update({"event", "argument"})
        if node.atoms & FACTUALITY_ATOMS: seen.add("factuality")
        if node.atoms & ARGUMENT_ATOMS: seen.add("argument")
        if "NEG" in node.atoms: seen.add("polarity")
        if "CONDITIONAL" in node.atoms: seen.add("condition")
    return "ACCEPT" if needed <= seen else "REJECT"


def cue(source, inventory, nodes):
    lower = source.lower()
    event = any(term in lower for term in ("treat", "inhibit", "increase", "decrease", "cause", "affect", "stimulat", "associate"))
    required = {item.cls for item in inventory}
    observed = {"event", "argument"} if event else set()
    if "factuality" in required: observed.add("factuality")
    if any(term in lower for term in (" not ", " no ", "without")): observed.add("polarity")
    if any(term in lower for term in (" if ", "dependent", "unless")): observed.add("condition")
    return "ACCEPT" if required <= observed else "REJECT"


def overlap(source, inventory, nodes):
    tokens = set(WORD.findall(source.lower()))
    return "ACCEPT" if all(set(WORD.findall((item.text or source[item.span[0]:item.span[1]]).lower())) & tokens
                              and any(item.atom in node.atoms for node in nodes)
                              for item in inventory) else "REJECT"


def exact(source, inventory, nodes):
    return "ACCEPT" if close_atoms(nodes) & SIGMA_ATOMS == inv_atoms(inventory) else "REJECT"


def support(source, inventory, nodes):
    return "ACCEPT" if all(len(inclusion_minimal_supports(nodes, item.atom)) == 1 for item in inventory) else "REJECT"


METHODS = {
    "Ours": lambda source, inventory, nodes: "ACCEPT" if decide_mapping(inventory, None, nodes) == "ACCEPT" else "REJECT",
    "Std-field": field, "Std-cue": cue, "Std-overlap": overlap,
    "Strong-exact": exact, "Strong-support": support,
}


def aggregate(rows):
    faithful_rows = [row for row in rows if row["truth"] == "ACCEPT"]
    corrupt_rows = [row for row in rows if row["truth"] == "REJECT"]
    result = {"n": len(rows), "accuracy": round(sum(row["correct"] for row in rows) / len(rows), 4)}
    result["faithful_accept"] = round(sum(row["prediction"] == "ACCEPT" for row in faithful_rows) / len(faithful_rows), 4)
    result["corruption_reject"] = round(sum(row["prediction"] == "REJECT" for row in corrupt_rows) / len(corrupt_rows), 4)
    for key in ("omission", "collapse", "extra_atom"):
        subset = [row for row in rows if row["construction"] == key]
        result[f"{key}_reject"] = round(sum(row["prediction"] == "REJECT" for row in subset) / len(subset), 4)
    return result


def main():
    selected = {name: select(name, LOADERS[name]()) for name in SOURCES}
    samples = {name: value[0] for name, value in selected.items()}
    selection = {name: value[1] for name, value in selected.items()}
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES.write_text(json.dumps({"n_per_dataset": N_PER_DATASET, "samples": samples}, indent=2) + "\n")
    rows, elapsed, calls = [], Counter(), Counter()
    for dataset, texts in samples.items():
        for index, source in enumerate(texts):
            inventory = compile_inventory(source, None)
            for construction, (builder, truth) in CONSTRUCTIONS.items():
                nodes = builder(inventory)
                for method, fn in METHODS.items():
                    started = time.perf_counter_ns()
                    prediction = fn(source, inventory, nodes)
                    elapsed[method] += time.perf_counter_ns() - started
                    calls[method] += 1
                    rows.append({"dataset": dataset, "sample": index, "construction": construction, "truth": truth,
                                 "method": method, "prediction": prediction, "correct": prediction == truth,
                                 "n_boundaries": len(inventory), "n_nodes": len(nodes)})
    summary = {dataset: {method: aggregate([row for row in rows if row["dataset"] == dataset and row["method"] == method])
                         for method in METHODS} for dataset in SOURCES}
    overall = {method: aggregate([row for row in rows if row["method"] == method]) for method in METHODS}
    payload = {
        "protocol": {"datasets": list(SOURCES), "n_datasets": 5, "n_per_dataset": N_PER_DATASET,
                     "n_sentences": 250, "n_candidates": 1000,
                     "max_boundaries": MAX_BOUNDARIES,
                     "standard_baselines": ["Std-field", "Std-cue", "Std-overlap"],
                     "strong_baselines": ["Strong-exact", "Strong-support"],
                     "note": "Controlled AST perturbation experiment, not the native-task F1 of a dataset or external extractor."},
        "source_urls": {key: value[0] for key, value in SOURCES.items()},
        "selection": selection,
        "summary": summary, "overall": overall,
        "mean_runtime_us": {method: round(elapsed[method] / calls[method] / 1000, 3) for method in METHODS},
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {SAMPLES}")
    print(f"wrote {OUT}")
    for method, values in overall.items():
        print(method, values)


if __name__ == "__main__":
    main()
