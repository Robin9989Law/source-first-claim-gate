"""Consistency checks for the 5-dataset x 5-baseline experiment."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "cross_dataset_results.json").read_text())

protocol = data["protocol"]
assert protocol["n_datasets"] == 5
assert protocol["n_per_dataset"] == 50
assert protocol["n_sentences"] == 250
assert protocol["n_candidates"] == 1000
assert protocol["standard_baselines"] == ["Std-field", "Std-cue", "Std-overlap"]
assert protocol["strong_baselines"] == ["Strong-exact", "Strong-support"]
assert len(data["rows"]) == 6000
assert set(data["summary"]) == set(protocol["datasets"])

methods = {"Ours", *protocol["standard_baselines"], *protocol["strong_baselines"]}
for dataset, results in data["summary"].items():
    assert set(results) == methods, dataset
    for score in results.values():
        assert score["n"] == 200
        assert 0.0 <= score["accuracy"] <= 1.0

assert data["overall"]["Ours"]["collapse_reject"] == 1.0
assert data["overall"]["Ours"]["extra_atom_reject"] == 1.0
assert data["overall"]["Ours"]["accuracy"] > data["overall"]["Strong-exact"]["accuracy"]
assert data["overall"]["Ours"]["accuracy"] > max(
    data["overall"][name]["accuracy"] for name in protocol["standard_baselines"]
)
print("cross-dataset checks: PASS")
