# Source-First Claim Gate

Reproducibility code, deterministic compiler/verifier implementations, unit tests, and locked non-text evaluation summaries for:

> **A Source-First Mapping Gate for Scientific Atomic Claims**  
> Li Luo, Zichang Wang, Jiancheng Huang, Junyu Xiong (Guangzhou Xinhua University)  
> Corresponding author: `robinlaw@xhsysu.edu.cn`

---

## Copyright & Data Redistribution Notice

**No third-party copyrighted corpus texts, source sentences, or PDFs are redistributed in this repository.**  
Specifically, this repository excludes all raw files from BioRED, SciERC, HealthFC, NLI4CT-P, and CliniFact, all generated sentence splits (`dev_15`, `smoke_20`, `eval_250`, `five_dataset_samples.json`), all model raw-text outputs containing source sentences, and all third-party PDFs. Only original code, cryptographic manifests/IDs (`splits_manifest.json`, `human_100_ids.json`, `human_100_blind_key.json`), and aggregated metric summaries (`metrics_locked.json`, `sensitivity_cond_s4_3.json`, `iaa_summary.json`) are included.

---

## Repository Layout

- `code/implementation/` — Deterministic source-first inventory compilers (`plos_one_compiler_v2.py`, `r17_source_analyze*.py`) and mapping-gate verifiers (`plos_one_v2.py`, `r17_mapping_stop*.py`).
- `code/checks/` — Unit and regression test suites (`test_plos_one_v2.py`, `test_plos_one_gpu.py`, `test_plos_one_splits.py`, `test_stage4_human_eval.py`, `test_stage4_sensitivity_and_cm.py`, `check_r17_*.py`).
- `code/reproduction/` — Dataset split builder (`build_plos_one_splits.py`), fault constructors (`fault_constructors_v2.py`), cross-dataset perturbation benchmark (`run_cross_dataset.py`, `check_cross_dataset.py`, `plot_cross_dataset.py`, `cross_dataset_results.json`), LLM/GPU runner (`run_plos_one_gpu.py`), and Stage 4 evaluation & sensitivity scripts (`stage4_human_eval.py`, `stage4_sensitivity_and_cm.py`), plus non-text split/ID manifests under `data/plos_one/`.
- `outputs/stage4_human_100/` — Locked non-text adjudication protocol (`stage4_adjudication_protocol.md`), Round 3 IAA summary (`iaa_results_round3/iaa_summary.json`), and locked Stage 4 statistical summaries (`eval_stats_results/metrics_locked.json`, `eval_stats_results/sensitivity_cond_s4_3.json`).
- `requirements-local.txt` — Exact pinned local CPU dependencies (data prep, verification, plotting, `pytest`).
- `requirements-colab.txt` — Exact pinned GPU dependencies (Colab L4 / A100, bf16, CUDA 12.4).

---

## Environment Setup

### Local CPU (Verification, Plotting, Unit Tests)

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-local.txt
```

### GPU Inference (Colab L4 / A100)

```bash
python3 -m pip install -r requirements-colab.txt
```

Pinned dependency versions in `requirements-local.txt` and `requirements-colab.txt` include `spacy==3.8.21`, `en-core-web-sm==3.8.0`, `numpy==2.4.4`, `pandas==3.1.2`, `pyarrow==25.0.1`, `pytest==9.2.0`, `scipy==1.18.1`, `matplotlib==3.10.9`, and (for GPU) `torch==2.6.0`, `transformers==4.51.3`, `accelerate==1.6.0`, `datasets==3.6.0`, `huggingface-hub==0.36.2`, `safetensors==0.8.0`, `tokenizers==0.21.4`.

---

## External Dataset Download & Split Reconstruction

To regenerate the local sentence splits (`dev_15`, `smoke_20`, `eval_250`) and run the corpus-dependent checks, download the five public source files externally into `code/reproduction/data/raw/` (filenames and SHA-256 checksums are verified by `build_plos_one_splits.py` and `data/plos_one/splits_manifest.json`):

| Dataset | Local Filename (`data/raw/`) | External Source URL |
|---|---|---|
| BioRED | `biored.zip` | `https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/BIORED.zip` |
| SciERC | `scierc.jsonl` | `https://huggingface.co/datasets/zj88zj/SCIERC/resolve/main/train.json` |
| HealthFC | `healthfc.csv` | `https://raw.githubusercontent.com/jvladika/HealthFC/main/Datensatz.csv` |
| NLI4CT-P | `nli4ct.parquet` | `https://huggingface.co/datasets/tasksource/nli4ct/resolve/main/data/train-00000-of-00001-ae1f2817db063806.parquet` |
| CliniFact | `clinicfact.csv` | `https://raw.githubusercontent.com/ds4dh/CliniFact/main/data/processed/primary_outcome_publication_dataset/test_set.csv` |

Then rebuild the deterministic splits (`seed=202603`):

```bash
python3 code/reproduction/build_plos_one_splits.py
```

And optionally run the controlled AST perturbation benchmark:

```bash
python3 code/reproduction/run_cross_dataset.py
python3 code/reproduction/check_cross_dataset.py
python3 code/reproduction/plot_cross_dataset.py
```

---

## Running Code & Tests

Run the unit test suite from the repository root (tests that require locally downloaded datasets or the optional `audit_stats.py` statistical helper skip cleanly when those external files are absent):

```bash
PYTHONPATH=code pytest -v code/checks/test_*.py
```

Run the standalone Stage 0/1 compiler & cross-dataset verification checks:

```bash
cd code
for m in checks/check_r17_*.py; do
  python3 -m "${m%.py}"
done
python3 reproduction/check_cross_dataset.py
```

---

## Path Normalization Note

Directory and recorded internal path references (`code/implementation/`, `code/checks/`, `code/reproduction/`, `round2_annotated`, and `round3_annotated`) were normalized from non-ASCII internal folder names to English for this public release. All dataset IDs, numeric evaluation metrics, and SHA-256 checksums remain unchanged.

**Data Integrity Note:** Only line 21 (`metadata.audit_stats_path`) of `outputs/stage4_human_100/eval_stats_results/metrics_locked.json` was redacted from a local machine path to `"<LOCAL_PLUGIN_PATH>/audit_stats.py"` with zero numeric or structural changes (original frozen SHA-256: `0fcfb56b3e8441f31dd24830666c5575295b8cb0a7a597a77f14b12664bf3fc3`; public copy SHA-256: `1a0fb7b3d31b66628de02b7cf0d02cdf44fc8dd6fcc32736958fa9b1653251c1`).

---

## License

Released under the [MIT License](LICENSE). Third-party datasets referenced for external download remain subject to their respective upstream licenses and terms of use.
