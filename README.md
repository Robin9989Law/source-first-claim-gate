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
- `code/reproduction/` — Dataset split builder (`build_plos_one_splits.py`), fault constructors (`fault_constructors_v2.py`), cross-dataset perturbation benchmark (`run_cross_dataset.py`, `check_cross_dataset.py`, `plot_cross_dataset.py`, `cross_dataset_results.json`), LLM/GPU runner (`run_plos_one_gpu.py`), Stage 4a evaluation/sensitivity/4-way re-annotation scripts (`stage4_human_eval.py`, `stage4_sensitivity_and_cm.py`, `stage4a_reannotation_4way.py`), and Stage 4b Qwen3.8-27B 63-item PPV evaluation script (`stage4b_qwen38_accept63_eval.py`), plus non-text split/ID manifests under `data/plos_one/`.
- `outputs/stage4_human_100/` — Locked non-text adjudication protocol (`stage4_adjudication_protocol.md`), Round 3 IAA summary (`iaa_results_round3/iaa_summary.json`), locked Stage 4 statistical summaries (`eval_stats_results/metrics_locked.json`, `eval_stats_results/sensitivity_cond_s4_3.json`), and post-lock exploratory 4-annotator re-annotation summary (`reannotation_n1_n2/reannotation_4way_summary.json`).
- `outputs/stage4b_qwen38_accept63/` — Non-text blind key metadata (`qwen38_accept63_blind_key_resolved.json`) and aggregated 63-item PPV audit summary (`eval_stats_results/stage4b_summary.json`). Raw returns, adjudication sheets, student distribution bundles, and `stage4b_merged_63items.jsonl` are excluded.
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

### Stage 4a 4-Way Re-Annotation & Stage 4b 27B PPV Sync (SHA-256 Manifest)

To keep the public release strictly ASCII/English and free of copyrighted text or personal information, brief Chinese annotation/adjudication notes were translated verbatim to English (marked `[translated from Chinese note]`) and one internal directory path was normalized (`code/reproduction/...`). All numeric metrics, boolean flags, IDs, and key structures are unchanged.

| Public Path | Sanitization | Original Frozen SHA-256 | Public Copy SHA-256 |
|---|---|---|---|
| `code/reproduction/stage4a_reannotation_4way.py` | Copied verbatim (unchanged) | `0265726b7e4c242cee4c1bfe19dba3cc6780207648dea1d8ad8dcf06742e578d` | `0265726b7e4c242cee4c1bfe19dba3cc6780207648dea1d8ad8dcf06742e578d` |
| `code/reproduction/stage4b_qwen38_accept63_eval.py` | 1 note quote translated to English; section ref normalized to `Section 1` | `efe6b9d41edb3504fc707d06a682ae4e83803ff29923ac703aa775f027703fd0` | `ae15a40de2504381d76d1146d080b99d55ae286722753af5158dbfbbc1b54ffb` |
| `outputs/stage4_human_100/reannotation_n1_n2/reannotation_4way_summary.json` | 1 annotator note translated to English (`H082`) | `ee33b67be5cd3187a1c4e5fe82c694946a6c0985303cdd8a5d47972cf65a8728` | `b56bc827dbeffec5eced6bcc6d963e0a0beaea67fc812c78931767c4a536d214` |
| `outputs/stage4b_qwen38_accept63/eval_stats_results/stage4b_summary.json` | 5 note/rationale strings translated to English; section ref normalized to `Section 1` | `32eae0d3db7d3a03548ae9da5ace03032a5aad5b790862a9fe9e6222d51eef21` | `3a4121cb422630bff07224dc63350a587460dd1ddcfc099540f85bb42b9af988` |
| `outputs/stage4b_qwen38_accept63/qwen38_accept63_blind_key_resolved.json` | `source_eval_250_jsonl` path normalized to `code/reproduction/...` | `56b023b6cee5c2f7b2f8386b47e92e7253f0c37fe078b30c96001a1602593e36` | `fc1cb344e9e0778b039af537836cccf07e6ea878abb095cbdec7ed3b5384d41f` |

*Note:* The evaluation scripts retain original frozen `EXPECTED_SHA256` checks so local runs against unredacted private source bundles verify exact bit-level provenance.

---

## License

Released under the [MIT License](LICENSE). Third-party datasets referenced for external download remain subject to their respective upstream licenses and terms of use.
