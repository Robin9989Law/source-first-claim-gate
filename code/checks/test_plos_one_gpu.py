"""Deterministic 0-compute tests for Stage 1 Unit 3 (run_plos_one_gpu.py)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "code" / "reproduction" / "run_plos_one_gpu.py"
PLOS_DATA_DIR = REPO_ROOT / "code" / "reproduction" / "data" / "plos_one"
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


def _has_local_splits() -> bool:
    return all(
        (PLOS_DATA_DIR / name).is_file()
        for name in ("dev_15.json", "smoke_20.json", "eval_250.json")
    )


requires_local_splits = pytest.mark.skipif(
    not _has_local_splits(),
    reason="Requires externally downloaded corpus splits (run build_plos_one_splits.py)",
)


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_plos_one_gpu", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_plos_one_gpu"] = mod
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner()

from implementation.plos_one_v2 import (  # noqa: E402
    ACCEPT,
    ACTIVE_SINGLE_SENTENCE_ATOMS,
    FAIL_EXTRA,
    FAIL_UNKNOWN_OOV,
    compile_inventory,
    compile_inventory_v2,
    verify_mapping_v2,
)


# ---------------------------------------------------------------------------
# 1. Depth-Tracked <think> Stripper & Strict JSON Parser (No Silent Fallback)
# ---------------------------------------------------------------------------


def test_think_stripper_single_nested_and_unclosed() -> None:
    single = '<think>reasoning step</think>\n{"nodes": []}'
    assert runner.strip_think_blocks(single) == '{"nodes": []}'

    nested = (
        "<think>outer start <think>inner detail</think> "
        "outer end <think>second inner</think></think> "
        '{"nodes": [{"node_id": "n1", "atoms": ["TREATS"]}]}'
    )
    stripped = runner.strip_think_blocks(nested)
    parsed, err, _ = runner.parse_strict_json_object(nested)
    assert err is None
    assert parsed == {"nodes": [{"node_id": "n1", "atoms": ["TREATS"]}]}
    assert stripped.startswith("{")

        # Unclosed <think> (single, nested, fullwidth, bold-wrapped) -> FAIL-THINK-UNCLOSED
    for bad in (
        '<think>unfinished {"nodes": []}',
        '<think>outer <think>inner</think> still open {"nodes": []}',
        '{"nodes": []}</think>',
        '\uff1cthink\uff1eunclosed {"nodes": []}',
        '{"nodes": []}\uff1c/think\uff1e',
        '**\uff1cthink\uff1e**unclosed {"nodes": []}',
        '**<think>**unclosed {"nodes": []}',
    ):
        with pytest.raises(runner.ThinkTagError) as exc_info:
            runner.strip_think_blocks(bad)
        assert exc_info.value.code == "FAIL-THINK-UNCLOSED"
        parsed_bad, err_bad, _ = runner.parse_strict_json_object(bad)
        assert parsed_bad is None
        assert err_bad == "FAIL-THINK-UNCLOSED"


def test_think_stripper_fullwidth_and_bold_wrapped_valid_json() -> None:
    bold_wrapped = '**<think>**ok**</think>**{"nodes": []}'
    assert runner.strip_think_blocks(bold_wrapped) == '{"nodes": []}'
    parsed_b, err_b, _ = runner.parse_strict_json_object(bold_wrapped)
    assert err_b is None
    assert parsed_b == {"nodes": []}

    fullwidth_wrapped = '\uff1cthink\uff1estep 1 \uff1cthink\uff1enested\uff1c\uff0fthink\uff1e done\uff1c/think\uff1e\n{"nodes": []}'
    assert runner.strip_think_blocks(fullwidth_wrapped) == '{"nodes": []}'
    parsed_f, err_f, _ = runner.parse_strict_json_object(fullwidth_wrapped)
    assert err_f is None
    assert parsed_f == {"nodes": []}

    bold_fullwidth = '**\uff1cthink\uff1e**ok**\uff1c\uff0fthink\uff1e**{"nodes": [{"node_id": "n1", "atoms": ["TREATS"]}]}'
    parsed_bf, err_bf, _ = runner.parse_strict_json_object(bold_fullwidth)
    assert err_bf is None
    assert parsed_bf == {"nodes": [{"node_id": "n1", "atoms": ["TREATS"]}]}


def test_strict_json_rejects_markdown_fences_and_fullwidth_json() -> None:
    markdown_wrapped = '```json\n{"nodes": [{"node_id": "n1", "atoms": ["TREATS"]}]}\n```'
    parsed_md, err_md, _ = runner.parse_strict_json_object(markdown_wrapped)
    assert parsed_md is None
    assert err_md == "FAIL-JSON-PARSE"

    fullwidth = '\uff5b"nodes"\uff1a [{"node_id": "n1", "atoms": ["TREATS"]}]\uff5d'
    parsed_fw, err_fw, _ = runner.parse_strict_json_object(fullwidth)
    assert parsed_fw is None
    assert err_fw == "FAIL-JSON-PARSE"


# ---------------------------------------------------------------------------
# 2. VRAM Budget Guard ([NB-2]) & Dry-Run Scan on smoke_20 and eval_250
# ---------------------------------------------------------------------------


def test_vram_budget_allows_l4_a100_and_blocks_t4() -> None:
    for model_name in runner.DEFAULT_MODELS:
        l4 = runner.check_vram_budget(model_name, 24.0)
        assert l4["within_budget"] is True
        assert l4["estimated_vram_gb"] <= 21.12
        a100 = runner.check_vram_budget(model_name, 40.0)
        assert a100["within_budget"] is True
        with pytest.raises(RuntimeError, match="HOLD"):
            runner.check_vram_budget(model_name, 16.0)


@requires_local_splits
@pytest.mark.parametrize("split,expected_n", [("smoke_20", 20), ("eval_250", 250)])
def test_dry_run_scan_only_smoke20_and_eval250(
    split: str, expected_n: int, tmp_path: Path
) -> None:
    report = runner.run_dry_run_scan(split, output_dir=tmp_path)
    assert report["split"] == split
    assert report["n_items"] == expected_n
    assert report["n_few_shot_exemplars"] == len(runner.DEV_EXEMPLAR_IDS)
    assert report["id_overlap_with_dev15_exemplars"] == 0
    assert report["text_overlap_with_dev15_exemplars"] == 0
    assert report["inactive_atoms_in_inventories"] == 0
    assert report["inactive_atoms_in_fewshot_asts"] == 0
    assert report["all_within_max_seq_len"] is True
    assert report["extraction_prompt_tokens_est_max"] <= runner.MAX_SEQ_LEN
    assert report["judge_prompt_tokens_est_max"] <= runner.MAX_SEQ_LEN
    assert (tmp_path / f"dry_run_scan_{split}.json").is_file()


# ---------------------------------------------------------------------------
# 3. Information Equivalence, Judge Parsing, & Majority Vote
# ---------------------------------------------------------------------------


@requires_local_splits
def test_information_equivalence_and_judge_prompt_parity() -> None:
    exemplars = runner.load_dev15_few_shots()
    assert len(exemplars) == len(runner.DEV_EXEMPLAR_IDS)

    ext_msgs = runner.build_extraction_messages("Aspirin treats fever.", exemplars)
    ext_sys = ext_msgs[0]["content"]
    sample_ast = {"nodes": [{"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True}]}
    judge_msgs_self = runner.build_judge_messages("Aspirin treats fever.", sample_ast, exemplars)
    judge_msgs_cross = runner.build_judge_messages("Aspirin treats fever.", sample_ast, exemplars)

    # Self-Check and Cross-Model Judge receive identical prompt structure
    assert judge_msgs_self == judge_msgs_cross
    judge_sys = judge_msgs_self[0]["content"]

    # All 13 active atoms appear in both extraction and judge system prompts
    for atom in sorted(ACTIVE_SINGLE_SENTENCE_ATOMS):
        assert atom in ext_sys
        assert atom in judge_sys

    for defect in ("Omission", "Collapse", "Extra-Atom", "Role-Swap", "Ambiguous"):
        assert defect in judge_sys


def test_judge_parser_and_majority_vote_truth_table() -> None:
    ok_raw = '<think>check <think>nested</think></think>{"decision": "REJECT", "defects": ["Collapse"], "reason": "merged"}'
    parsed = runner.parse_judge_output(ok_raw)
    assert parsed["parse_ok"] is True
    assert parsed["decision"] == "REJECT"
    assert parsed["formatted"] == "REJECT (Collapse)"

    unclosed_raw = '<think>cut off {"decision": "ACCEPT"}'
    parsed_bad = runner.parse_judge_output(unclosed_raw)
    assert parsed_bad["parse_ok"] is False
    assert parsed_bad["parse_error"] == "FAIL-THINK-UNCLOSED"
    assert parsed_bad["formatted"] == "REJECT (FAIL-THINK-UNCLOSED)"

    # Exhaustive 8-case 2/3 majority vote truth table over {schema_only, self_check, cross_judge}
    cases = [
        ("ACCEPT", "ACCEPT", "ACCEPT", "ACCEPT", "ACCEPT"),
        ("ACCEPT", "ACCEPT", "REJECT (Omission)", "ACCEPT", "REJECT"),
        ("ACCEPT", "REJECT (Collapse)", "ACCEPT", "ACCEPT", "REJECT"),
        ("REJECT", "ACCEPT", "ACCEPT", "ACCEPT", "ACCEPT"),
        ("ACCEPT", "REJECT (Omission)", "REJECT (Omission)", "REJECT", "REJECT"),
        ("REJECT", "ACCEPT", "REJECT (Extra-Atom)", "REJECT", "REJECT"),
        ("REJECT", "REJECT (Collapse)", "ACCEPT", "REJECT", "REJECT"),
        ("REJECT", "REJECT (Collapse)", "REJECT (Omission)", "REJECT", "REJECT"),
    ]
    for s_only, s_chk, c_jdg, exp_maj, exp_2of2 in cases:
        assert runner.compute_majority_vote(s_only, s_chk, c_jdg) == exp_maj
        assert runner.compute_both_accept_2of2(s_chk, c_jdg) == exp_2of2


# ---------------------------------------------------------------------------
# 4. End-to-End --cpu-mock-smoke, --resume Idempotency, & audit_stats.py
# ---------------------------------------------------------------------------


@requires_local_splits
def test_cpu_mock_smoke_resume_and_cluster_bootstrap(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_mock_run"
    res1 = runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        resume=False,
        cpu_mock=True,
    )
    assert res1["per_item_count"] == 40
    assert res1["long_table_count"] == 240

    per_item_path = out_dir / "per_item_records.jsonl"
    long_table_path = out_dir / "long_table_6arms.jsonl"
    summary_path = out_dir / "summary_diagnostics.json"

    per_item_bytes_1 = per_item_path.read_bytes()
    long_table_bytes_1 = long_table_path.read_bytes()
    summary_bytes_1 = summary_path.read_bytes()

    # Validate 16-field contract on every row of per_item_records.jsonl & long_table_6arms.jsonl
    per_rows = [json.loads(line) for line in per_item_bytes_1.decode("utf-8").splitlines()]
    assert len(per_rows) == 40
    for row in per_rows:
        assert tuple(row.keys())[:16] == runner.RECORD_KEYS_16
        assert "verifier_v2_r17_legacy" in row
        assert row["correct"] is None
        assert row["task"] == row["dataset"]

    long_rows = [json.loads(line) for line in long_table_bytes_1.decode("utf-8").splitlines()]
    assert len(long_rows) == 240
    assert {r["arm"] for r in long_rows} == set(runner.ARMS)
    for row in long_rows:
        assert tuple(row.keys()) == runner.RECORD_KEYS_16

    # Validate summary_diagnostics.json Light 1..4 and N/A training fields
    summary = json.loads(summary_bytes_1.decode("utf-8"))
    assert summary["training_diagnostics"]["grad_norm_ratio"] == "N/A"
    assert summary["training_diagnostics"]["representation_cosine_collapse"] == "N/A"
    assert summary["training_diagnostics"]["soft_prefix_attention_share"] == "N/A"
    assert summary["light_1_json_parse_failure"]["extraction_parse_failure_rate"] == 0.0
    assert summary["light_2_truncation"]["any_stage_truncation_rate"] == 0.0
    assert summary["light_3_verifier_and_oov"]["v2_ambiguous_rate"] == 0.0
    assert summary["light_3_verifier_and_oov"]["v1_ambiguous_rate"] >= summary["light_3_verifier_and_oov"]["v2_ambiguous_rate"]
    stress = summary["light_4_non_holdout_diagnostics"]["controlled_contract_stress_tests"]
    assert set(stress.keys()) == {
        "faithful",
        "omission",
        "collapse",
        "extra_atom",
        "omit_plus_extra",
        "collapse_plus_extra",
        "omit_plus_collapse",
    }
    assert stress["omission"]["v2_rate"] == 1.0
    assert stress["collapse"]["v2_rate"] == 1.0
    assert stress["extra_atom"]["v2_rate"] == 1.0

    # Idempotency check 1: --resume on completed run must be byte-for-byte identical
    runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        resume=True,
        cpu_mock=True,
    )
    assert per_item_path.read_bytes() == per_item_bytes_1
    assert long_table_path.read_bytes() == long_table_bytes_1
    assert summary_path.read_bytes() == summary_bytes_1

    # Idempotency check 2: Simulate mid-run crash with truncated files + corrupt partial trailing line
    for ckpt_name in ("raw_extractions.jsonl", "raw_self_checks.jsonl", "raw_cross_judges.jsonl"):
        p = out_dir / ckpt_name
        lines = p.read_text(encoding="utf-8").splitlines()
        half = "\n".join(lines[: len(lines) // 2]) + '\n{"item_id": "PARTIAL_CRASH'
        p.write_text(half, encoding="utf-8")

    runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        resume=True,
        cpu_mock=True,
    )
    assert per_item_path.read_bytes() == per_item_bytes_1
    assert long_table_path.read_bytes() == long_table_bytes_1

    # Score mock 6-arm long table against deterministic contract truth and pass audit_stats.py cluster-bootstrap
    smoke_by_id = {it["item_id"]: it for it in runner.load_split_items("smoke_20")}
    gold_truth_by_key: dict[tuple[str, str], bool] = {}
    for row in per_rows:
        inv = compile_inventory_v2(smoke_by_id[row["item_id"]]["text"], None)
        nodes, _, _ = runner.validate_and_build_ast(row["parsed_answer"])
        is_faithful = (
            nodes is not None
            and verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True).decision == ACCEPT
        )
        gold_truth_by_key[(row["item_id"], row["model"])] = is_faithful

    scored_long_rows = runner.export_long_table_6arms(
        per_rows, gold_truth_by_key=gold_truth_by_key
    )
    scored_path = out_dir / "long_table_6arms_scored.jsonl"
    runner._atomic_write_jsonl(scored_path, scored_long_rows)

    if AUDIT_STATS_PATH.is_file():
        proc = subprocess.run(
            [
                sys.executable,
                str(AUDIT_STATS_PATH),
                "cluster-bootstrap",
                "--input",
                str(scored_path),
                "--treatment",
                "v2",
                "--control",
                "self_check",
                "--expected-arms",
                "v2,v1,schema_only,self_check,cross_judge,majority_vote",
                "--n-boot",
                "1000",
                "--seed",
                "202603",
                "--alpha",
                "0.05",
                "--non-inferiority-margin",
                "0.05",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"audit_stats failed: {proc.stderr}\n{proc.stdout}"
        boot_payload = json.loads(proc.stdout)
        assert boot_payload["status"] == "OK"
        assert boot_payload["n_clusters"] == 20
        assert boot_payload["observed_diff"] >= 0.0


# ---------------------------------------------------------------------------
# 5. Stage 1 Review Regression Tests (S1-P0-2, S1-P1-1, S1-P1-2, NB-S1-3/4)
# ---------------------------------------------------------------------------


def test_s1_p0_2_oov_atom_rejected_by_both_schema_only_and_v2() -> None:
    inv = compile_inventory("Aspirin treats headache.", None)
    candidate_json = {
        "nodes": [
            {"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True},
            {"node_id": "n3", "atoms": ["HAS_THEME"], "rules": [], "scientific": True},
            {"node_id": "n4", "atoms": ["FACT"], "rules": [], "scientific": True},
            {"node_id": "n5", "atoms": ["CORRELATES_WITH"], "rules": [], "scientific": True},
        ]
    }
    nodes, schema_dec, diag = runner.validate_and_build_ast(candidate_json)
    assert schema_dec == "REJECT"
    assert diag["unknown_oov_atoms"] == ["CORRELATES_WITH"]
    assert nodes is not None

    v2_res = verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True)
    assert v2_res.decision == FAIL_EXTRA
    assert FAIL_UNKNOWN_OOV in v2_res.detailed_codes


@requires_local_splits
def test_s1_p1_1_resume_fingerprint_mismatch_raises_runtime_error(tmp_path: Path) -> None:
    out_dir = tmp_path / "fp_test"
    runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        smoke_n=2,
        resume=False,
        cpu_mock=True,
    )
    fp_path = out_dir / "run_fingerprint.json"
    assert fp_path.is_file()
    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    assert fp["split"] == "smoke_20"
    assert fp["smoke_n"] == 2
    assert fp["mode"] == "cpu_mock"
    assert fp["models"] == list(runner.DEFAULT_MODELS)
    assert fp["seed"] == runner.SEED
    assert len(fp["item_ids_sha256"]) == 64
    assert len(fp["prompt_sha256"]) == 64
    assert len(fp["git_sha"]) >= 7

    # 1. smoke_n=2 -> resume smoke_n=3 must raise RuntimeError
    with pytest.raises(RuntimeError, match="run_fingerprint.json mismatch"):
        runner.run_pipeline(
            split="smoke_20",
            models=list(runner.DEFAULT_MODELS),
            output_dir=out_dir,
            smoke_n=3,
            resume=True,
            cpu_mock=True,
        )

    # 2. split mismatch -> RuntimeError
    with pytest.raises(RuntimeError, match="run_fingerprint.json mismatch"):
        runner.run_pipeline(
            split="dev_15",
            models=list(runner.DEFAULT_MODELS),
            output_dir=out_dir,
            smoke_n=2,
            resume=True,
            cpu_mock=True,
        )

    # 3. mode mismatch (cpu_mock=True -> cpu_mock=False) -> RuntimeError immediately
    with pytest.raises(RuntimeError, match="run_fingerprint.json mismatch"):
        runner.run_pipeline(
            split="smoke_20",
            models=list(runner.DEFAULT_MODELS),
            output_dir=out_dir,
            smoke_n=2,
            resume=True,
            cpu_mock=False,
        )

    # 4. models mismatch -> RuntimeError
    with pytest.raises(RuntimeError, match="run_fingerprint.json mismatch"):
        runner.run_pipeline(
            split="smoke_20",
            models=["Qwen2.5-7B-Instruct"],
            output_dir=out_dir,
            smoke_n=2,
            resume=True,
            cpu_mock=True,
        )

    # 5. git_sha mismatch -> RuntimeError
    tampered = dict(fp)
    tampered["git_sha"] = "0000000000000000000000000000000000000000"
    fp_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="run_fingerprint.json mismatch"):
        runner.run_pipeline(
            split="smoke_20",
            models=list(runner.DEFAULT_MODELS),
            output_dir=out_dir,
            smoke_n=2,
            resume=True,
            cpu_mock=True,
        )

    # 6. missing run_fingerprint.json -> RuntimeError
    fp_path.unlink()
    with pytest.raises(RuntimeError, match="missing"):
        runner.run_pipeline(
            split="smoke_20",
            models=list(runner.DEFAULT_MODELS),
            output_dir=out_dir,
            smoke_n=2,
            resume=True,
            cpu_mock=True,
        )


@requires_local_splits
def test_s1_p1_2_light1_counts_fail_schema_ast_and_skips_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge_calls: list[tuple[str, str]] = []
    orig_generate = runner.CpuMockBackend.generate

    def _spy_generate(self, model_name, messages, *, item_id, stage, candidate_ast=None):
        if stage == "extract":
            # Emit empty-nodes invalid AST JSON {"nodes": []}
            return {
                "raw_output": '{"nodes": []}',
                "tokens": 6,
                "truncated": False,
                "input_truncated": False,
                "latency_ms": 1.0,
            }
        judge_calls.append((stage, item_id))
        return orig_generate(
            self,
            model_name,
            messages,
            item_id=item_id,
            stage=stage,
            candidate_ast=candidate_ast,
        )

    monkeypatch.setattr(runner.CpuMockBackend, "generate", _spy_generate)

    out_dir = tmp_path / "invalid_ast_light1"
    res = runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        smoke_n=2,
        resume=False,
        cpu_mock=True,
    )
    # Judge must NOT be invoked on invalid AST {"nodes": []}
    assert judge_calls == []

    summary = res["summary"]
    light1 = summary["light_1_json_parse_failure"]
    assert light1["extraction_parse_failure_rate"] == 1.0
    assert light1["extraction_parse_success_rate"] == 0.0
    assert light1["schema_ast_failure_count"] == 4
    assert light1["json_parse_failure_count"] == 0

    per_rows = [
        json.loads(line)
        for line in (out_dir / "per_item_records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["verifier_v2"] == "FAIL-SCHEMA-AST" for r in per_rows)
    assert all(r["self_check"] == "REJECT (SKIPPED_SCHEMA_AST_FAIL)" for r in per_rows)
    assert all(r["cross_judge"] == "REJECT (SKIPPED_SCHEMA_AST_FAIL)" for r in per_rows)


def test_nb_s1_3_input_prompt_truncation_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import types

    class _FakeTensor:
        def __init__(self, length: int, values: list[int] | None = None) -> None:
            self._vals = values if values is not None else [1] * length
            self.shape = (1, len(self._vals))

        def __getitem__(self, key):
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], slice):
                return _FakeTensor(0, self._vals[key[1]])
            if key == 0:
                return _Fake1DTensor(self._vals)
            raise KeyError(key)

        def to(self, device):
            return self

    class _Fake1DTensor:
        def __init__(self, vals: list[int]) -> None:
            self._vals = vals
            self.shape = (len(vals),)

        def __getitem__(self, key):
            if isinstance(key, slice):
                return _Fake1DTensor(self._vals[key])
            return self._vals[key]

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeEncoded(dict):
        def to(self, device):
            return self

    class _FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "x " * 3000

        def __call__(self, text, return_tensors="pt", truncation=False):
            assert truncation is False
            return _FakeEncoded({"input_ids": _FakeTensor(runner.MAX_SEQ_LEN + 50)})

        def decode(self, ids, skip_special_tokens=True):
            return '{"nodes": []}'

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            in_len = kwargs["input_ids"].shape[1]
            assert in_len == runner.MAX_SEQ_LEN
            return _FakeTensor(in_len + 4)

    backend = runner.HfGpuBackend(seed=runner.SEED)
    backend._loaded_name = "Qwen2.5-7B-Instruct"
    backend._tokenizer = _FakeTokenizer()
    backend._model = _FakeModel()
    backend._eos_ids = [1, 2]

    out = backend.generate(
        "Qwen2.5-7B-Instruct",
        [{"role": "user", "content": "hi"}],
        item_id="test/1",
        stage="extract",
    )
    assert out["input_truncated"] is True
    assert out["truncated"] is True
    assert out["input_tokens"] == runner.MAX_SEQ_LEN + 50


@requires_local_splits
def test_nb_s1_4_gold_access_redline_trap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exemplars = runner.load_dev15_few_shots()
    ex_ids = {ex["item_id"] for ex in exemplars}
    eval_items = runner.load_split_items("eval_250")
    assert ex_ids.isdisjoint({it["item_id"] for it in eval_items})

    # Mutate item["inventory"] to a gold sentinel; verify prompts & mock runner never access it
    sentinel = "__GOLD_INVENTORY_LEAK_SENTINEL__"
    base_items = runner.load_split_items("smoke_20")[:2]
    poisoned_items = [{**it, "inventory": [{"atom": sentinel, "text": sentinel}]} for it in base_items]

    orig_load_split = runner.load_split_items
    monkeypatch.setattr(
        runner,
        "load_split_items",
        lambda split: poisoned_items if split == "smoke_20" else orig_load_split(split),
    )

    seen_prompts: list[str] = []
    orig_generate = runner.CpuMockBackend.generate

    def _spy_gen(self, model_name, messages, *, item_id, stage, candidate_ast=None):
        seen_prompts.append(json.dumps(messages, ensure_ascii=True))
        return orig_generate(
            self,
            model_name,
            messages,
            item_id=item_id,
            stage=stage,
            candidate_ast=candidate_ast,
        )

    monkeypatch.setattr(runner.CpuMockBackend, "generate", _spy_gen)

    # Inference pipeline must never leak gold inventory into prompts and must leave correct=None
    res = runner.run_pipeline(
        split="smoke_20",
        models=["Qwen2.5-7B-Instruct"],
        output_dir=tmp_path / "gold_trap",
        smoke_n=2,
        resume=False,
        cpu_mock=True,
    )
    assert res["per_item_count"] == 2
    assert len(seen_prompts) == 4  # 2 extract + 2 self_check
    assert all(sentinel not in p for p in seen_prompts)
    for name in ("per_item_records.jsonl", "long_table_6arms.jsonl"):
        rows = [
            json.loads(line)
            for line in (tmp_path / "gold_trap" / name).read_text(encoding="utf-8").splitlines()
        ]
        assert all(r["correct"] is None for r in rows)


# ---------------------------------------------------------------------------
# 6. Stage 2 Option A1 Remediation Tests (S2-P0-1, S2-P0-2, S2-P0-3, S2-P1-1, NB-S2-1)
# ---------------------------------------------------------------------------


def test_s2_p0_1_compile_inventory_v2_lexicon_brackets_passive_and_zero_leakage() -> None:
    # 1. Zero-leakage trap: passing `ast` must never be read
    class _TrapAst:
        def __getattr__(self, name: str):
            raise AssertionError(f"compile_inventory_v2 accessed ast.{name}")

        def __getitem__(self, key):
            raise AssertionError(f"compile_inventory_v2 indexed ast[{key!r}]")

    # 2. Synthetic biomedical lexicon + balanced brackets + passive by-phrase + epistemic/negation guards
    s_passive = (
        "Acute airway inflammation (AAI) is caused by inhaled particulate irritants, "
        "and targeted interventions to prevent epithelial injury have "
        "a central role in reducing such complications."
    )
    inv_passive = compile_inventory_v2(s_passive, ast=_TrapAst())
    assert any(b.atom == "CAUSES" for b in inv_passive)
    assert any(b.atom == "HAS_AGENT" and "inhaled particulate irritants" in b.text for b in inv_passive)
    assert any(b.atom == "HAS_THEME" and b.text == "Acute airway inflammation (AAI)" for b in inv_passive)

    # 3. Hedged / negated clauses NEVER default to FACT, and discourse/stopwords NEVER become args
    hedged_neg_cases = [
        "Structured physical rehabilitation can probably help patients with motor deficits recover gait speed.",
        "It seems plausible that dietary modulation can be supportive for chronic fatigue; however, large rapid gains are unlikely.",
        "No single clinical trial provides evidence of an increase in renal clearance due to shorter rest intervals.",
        "The alleged protective effect of herbal extract (also called root extract) has apparently never been evaluated in randomized trials.",
        "Since there is no consensus biomarker for early fibrosis, the therapeutic effect cannot be reliably quantified.",
    ]
    bad_arg_spans = {"however", "since there", "there", "cannot", "unlikely", "it seems plausible", "we show"}
    for sent in hedged_neg_cases:
        inv = compile_inventory_v2(sent, ast=_TrapAst())
        atoms = {b.atom for b in inv}
        assert atoms <= ACTIVE_SINGLE_SENTENCE_ATOMS
        assert "FACT" not in atoms, f"Hedged/negated sentence defaulted to FACT: {sent}"
        for b in inv:
            assert runner._has_balanced_parens(b.text), f"Unbalanced parens in {b}"
            if b.cls == "argument":
                assert b.text.strip().lower() not in bad_arg_spans, f"Bad arg span {b}"

    # 4. Nested balanced parenthesis preservation on synthetic sentence
    s_nested = "Therapy modulates endogenous markers (amino acid derivatives (glutamine, taurine, and glycine)) in plasma."
    inv_nested = compile_inventory_v2(s_nested, ast=_TrapAst())
    assert all(runner._has_balanced_parens(b.text) for b in inv_nested)

    # 5. Legacy r17 compile_inventory vs v2 contrast on synthetic clause
    s_since = "Since there is no clear biomarker, the protective effect cannot be quantified."
    legacy_bad = compile_inventory(s_since, None)
    assert any(b.atom == "HAS_AGENT" and b.text == "Since there" for b in legacy_bad)


@requires_local_splits
def test_s2_p0_2_calibrated_dev15_few_shots_red_to_green() -> None:
    dev_by_id = {it["item_id"]: it for it in runner.load_split_items("dev_15")}

    # RED: raw r17 inventory stored in dev_15.json for HealthFC/0b548207d483 was poisoned
    raw_bad = dev_by_id["HealthFC/0b548207d483"]["inventory"]
    assert any(b["atom"] == "HAS_AGENT" and b["text"] == "Since there" for b in raw_bad)
    assert any(b["atom"] == "HAS_THEME" and b["text"] == "cannot" for b in raw_bad)

    # GREEN: calibrated exemplars pass schema, v2 against compile_inventory_v2, balanced parens, zero stopwords
    exemplars = runner.load_dev15_few_shots()
    assert len(exemplars) == len(runner.DEV_EXEMPLAR_IDS)
    for ex in exemplars:
        nodes, schema_dec, diag = runner.validate_and_build_ast(ex["ast_obj"])
        assert schema_dec == "ACCEPT"
        assert not diag["has_oov_or_inactive"]
        assert nodes is not None
        inv_v2 = compile_inventory_v2(ex["text"], None)
        v2_res = verify_mapping_v2(inv_v2, None, nodes, strict_closed_vocab=True)
        assert v2_res.decision == ACCEPT
        for n in ex["ast_obj"]["nodes"]:
            assert len(n["atoms"]) == 1
            ev = n.get("evidence", "")
            assert runner._has_balanced_parens(ev)
            assert ev.strip().lower() not in {"since there", "however", "there", "it seems plausible"}
            if any(a in ("HAS_AGENT", "HAS_THEME") for a in n["atoms"]):
                assert ev.strip().lower() != "cannot"


@requires_local_splits
def test_s2_p0_3_judge_prompt_collapse_anti_hallucination_and_contrast() -> None:
    exemplars = runner.load_dev15_few_shots()
    probe_ast = {
        "nodes": [
            {"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True},
        ]
    }
    msgs = runner.build_judge_messages("Aspirin treats fever.", probe_ast, exemplars)
    sys_msg = msgs[0]["content"]
    assert "len(node[\"atoms\"]) >= 2" in sys_msg
    assert "NEVER Collapse" in sys_msg

    # Verify judge messages include: (1) multi-node ACCEPT, (2) Omission-only REJECT (no Collapse), (3) true Collapse REJECT
    assistant_payloads = [json.loads(m["content"]) for m in msgs if m["role"] == "assistant"]
    assert len(assistant_payloads) >= 3
    assert any(p["decision"] == "ACCEPT" and p["defects"] == [] for p in assistant_payloads)
    assert any(p["decision"] == "REJECT" and p["defects"] == ["Omission"] for p in assistant_payloads)
    assert any(p["decision"] == "REJECT" and "Collapse" in p["defects"] for p in assistant_payloads)
    # Check no poisoned evidence span like "Since there" or HAS_THEME="cannot" leaks into Candidate ASTs
    joined = json.dumps(msgs, ensure_ascii=True)
    assert '\\"evidence\\": \\"Since there\\"' not in joined
    assert '\\"atoms\\": [\\"HAS_THEME\\"], \\"rules\\": [], \\"scientific\\": true, \\"evidence\\": \\"cannot\\"' not in joined


@requires_local_splits
def test_s2_p1_1_and_nb_s2_1_provenance_fingerprint_and_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify dtype=torch.bfloat16 replaces deprecated torch_dtype=
    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    assert "torch_dtype=" not in runner_src
    assert "dtype=torch.bfloat16" in runner_src

    # 2. Verify run_fingerprint.json includes dataset_sha256, dev_15_sha256, hf_revisions, and git_sha
    out_dir = tmp_path / "prov_test"
    runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        smoke_n=2,
        resume=False,
        cpu_mock=True,
    )
    fp = json.loads((out_dir / "run_fingerprint.json").read_text(encoding="utf-8"))
    assert len(fp["dataset_sha256"]) == 64
    assert len(fp["dev_15_sha256"]) == 64
    assert fp["hf_revisions"] == {m: "cpu_mock" for m in runner.DEFAULT_MODELS}
    assert fp["git_sha"] != "UNKNOWN"

    # 3. Verify _get_git_sha fallback when .git is absent (PLOS_ONE_GIT_SHA and .git_sha)
    class _FailGitProc:
        returncode = 128
        stdout = ""

    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: _FailGitProc())
    monkeypatch.setenv("PLOS_ONE_GIT_SHA", "abcdef1234567890abcdef1234567890abcdef12")
    assert runner._get_git_sha() == "abcdef1234567890abcdef1234567890abcdef12"

    # Mismatch between --expected-git-sha and .git_sha raises HOLD RuntimeError
    monkeypatch.delenv("PLOS_ONE_GIT_SHA", raising=False)
    fake_git_sha_file = tmp_path / ".git_sha"
    fake_git_sha_file.write_text("1111111222222233333334444444555555566666\n", encoding="utf-8")
    monkeypatch.setattr(runner, "REPO_CALC_ROOT", tmp_path / "calc")
    monkeypatch.setattr(runner, "HERE", tmp_path)
    assert runner._get_git_sha() == "1111111222222233333334444444555555566666"
    with pytest.raises(RuntimeError, match="git_sha mismatch"):
        runner._get_git_sha(expected_git_sha="9999999")

    # 4. Negative _get_git_sha MUST raise RuntimeError when .git, env, arg, and .git_sha are all absent
    fake_git_sha_file.unlink()
    with pytest.raises(RuntimeError, match="Cannot resolve git_sha"):
        runner._get_git_sha()


def test_nb_s2_2_hf_from_pretrained_receives_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner_src = RUNNER_PATH.read_text(encoding="utf-8")
    assert "revision=revision" in runner_src
    # Verify preflight_hf_gated_access requires and returns exact HF commit sha (not "verified")
    class _FakeInfo:
        sha = "deadbeef1234567890abcdef1234567890abcdef"

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def model_info(self, hf_id, token=None):
            return _FakeInfo()

    import types
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    revs = runner.preflight_hf_gated_access(["Qwen2.5-7B-Instruct"])
    assert revs == {"Qwen2.5-7B-Instruct": "deadbeef1234567890abcdef1234567890abcdef"}


def test_s2_p0_1_spacy_compiler_no_overfit_wordlists_and_18_unseen_generalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from implementation import plos_one_compiler_v2 as c2

    # 1. Verify memorized smoke_20 prefix hacks & ADJ_WORDS wordlist were completely deleted
    compiler_src = (
        REPO_ROOT / "code" / "implementation" / "plos_one_compiler_v2.py"
    ).read_text(encoding="utf-8")
    assert "ADJ_WORDS" not in compiler_src
    for banned_prefix in ("pretreated with ", "underwent ", "translated into ", "no single scientific"):
        assert banned_prefix not in compiler_src

    # 2. Verify missing spaCy model fails loudly instead of silent degradation
    orig_nlp = c2._NLP_SINGLETON
    try:
        c2._NLP_SINGLETON = None
        import spacy
        monkeypatch.setattr(spacy, "load", lambda *a, **kw: (_ for _ in ()).throw(OSError("missing")))
        with pytest.raises(RuntimeError, match="Failed to load spaCy model"):
            c2._get_nlp()
    finally:
        c2._NLP_SINGLETON = orig_nlp

    # 3. 18 independent unseen biomedical/scientific sentences (covering 6 review patterns + diverse syntax)
    unseen_cases = [
        # (1) Negative-implicative 'failed to'
        (
            "Aspirin failed to attenuate chronic inflammation in mice.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "NEG"},
            {"FACT"},
            {"Aspirin"},
        ),
        # (2) Unlisted verb 'exacerbates' + subordinate 'while' clause (no cross-clause swallowing)
        (
            "Severe hypoxia exacerbates neuronal damage while hypothermia reduces infarct volume.",
            {"STIMULATES", "INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Severe hypoxia", "hypothermia"},
        ),
        # (3) Sentence-initial past participle modifier 'Elevated'
        (
            "Elevated blood pressure increases the risk of ischemic stroke.",
            {"STIMULATES", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Elevated blood pressure"},
        ),
        # (4) Gerund modifier subject 'Increasing consumption...'
        (
            "Increasing consumption of dietary fiber reduces serum cholesterol levels.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Increasing consumption of dietary fiber"},
        ),
        # (5) Verbless conditional 'If ... unless ...' must not return empty []
        (
            "If untreated, severe sepsis is fatal unless antibiotics are administered promptly.",
            {"CONDITIONAL"},
            {"FACT"},
            set(),
        ),
        # (6) Mixed-polarity subordinate clause does NOT wipe out main clause FACT and preserves referential 'it'
        (
            "Metformin lowers fasting glucose, although it may not prevent cardiovascular events.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT", "NEG", "POSSIBLE"},
            set(),
            {"Metformin", "it"},
        ),
        # (7) Passive voice with by-agent and fronted locative PP
        (
            "In xenograft models, tumor growth is inhibited by rapamycin.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"rapamycin", "tumor growth"},
        ),
        # (8) Contrastive negated NP 'but not X' does not negate predicate
        (
            "Cisplatin, but not carboplatin, induced acute nephrotoxicity.",
            {"CAUSES", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Cisplatin", "acute nephrotoxicity"},
        ),
        # (9) Conditional 'unless' + reduced passive + matrix causal verb
        (
            "Unless treated promptly, bacterial meningitis causes permanent neurological deficits.",
            {"TREATS", "CAUSES", "CONDITIONAL"},
            {"FACT"},
            {"bacterial meningitis"},
        ),
        # (10) Counterfactual past modal 'would have VBN'
        (
            "Had the cohort received antiviral therapy earlier, hospital mortality would have decreased.",
            {"INHIBITS", "COUNTERFACT"},
            {"FACT"},
            set(),
        ),
        # (11) Negative quantifier subject 'Neither ... nor ...'
        (
            "Neither dexamethasone nor prednisone prevented post-operative fibrosis.",
            {"INHIBITS", "NEG"},
            {"FACT"},
            set(),
        ),
        # (12) Clausal gerund subject 'Blocking VEGF...'
        (
            "Blocking VEGF signaling suppresses pathological angiogenesis in the retina.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Blocking VEGF signaling"},
        ),
        # (13) Reporting frame + deontic/epistemic 'should' (no 'Clinical guidelines' as agent)
        (
            "Clinical guidelines indicate that statins should lower LDL cholesterol in high-risk adults.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "PROBABLE"},
            {"FACT"},
            {"statins"},
        ),
        # (14) Nominalization 'effect of X on Y' with first-person meta frame excluded
        (
            "We evaluated the effect of ambient particulate matter on pulmonary function.",
            {"AFFECTS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"ambient particulate matter", "pulmonary function"},
        ),
        # (15) Phrasal causal verb 'lead to' + modal 'may'
        (
            "Chronic hyperglycemia may lead to microvascular complications.",
            {"CAUSES", "HAS_AGENT", "HAS_THEME", "POSSIBLE"},
            {"FACT"},
            {"Chronic hyperglycemia", "microvascular complications"},
        ),
        # (16) Phrasal 'protect against' + instrumental 'by V-ing'
        (
            "Vitamin D protects against bone loss by suppressing parathyroid hormone secretion.",
            {"INHIBITS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Vitamin D", "bone loss"},
        ),
        # (17) Relative clause subject propagation
        (
            "Agents that inhibit COX-2 alleviate inflammatory pain.",
            {"INHIBITS", "TREATS", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"Agents", "inflammatory pain"},
        ),
        # (18) Balanced nested parentheses in unseen sentence
        (
            "Doxorubicin (an anthracycline (topoisomerase II) inhibitor) causes cardiotoxicity in elderly patients.",
            {"CAUSES", "HAS_AGENT", "HAS_THEME", "FACT"},
            {"NEG"},
            {"cardiotoxicity in elderly patients"},
        ),
    ]

    assert len(unseen_cases) >= 15
    for sent, req_atoms, forbid_atoms, req_texts in unseen_cases:
        inv = compile_inventory_v2(sent, None)
        assert len(inv) >= 1, f"Empty inventory for: {sent}"
        atoms = {b.atom for b in inv}
        assert atoms <= ACTIVE_SINGLE_SENTENCE_ATOMS, f"Inactive/OOV atom in {inv}"
        assert req_atoms <= atoms, f"Missing {req_atoms - atoms} in {inv} for: {sent}"
        assert not (forbid_atoms & atoms), f"Forbidden {forbid_atoms & atoms} in {inv} for: {sent}"
        texts = {b.text for b in inv}
        for rt in req_texts:
            assert rt in texts, f"Missing span {rt!r} in {texts} for: {sent}"
        for b in inv:
            assert runner._has_balanced_parens(b.text), f"Unbalanced parens in {b}"


# ---------------------------------------------------------------------------
# 7. Stage 3 Round 3 Remediation Tests (S3-P0-1, S3-P1-1, S3-P1-2, NB-S3-1)
# ---------------------------------------------------------------------------


@requires_local_splits
def test_s3_p0_1_prompt_ontology_parity_and_dev15_coverage() -> None:
    exemplars = runner.load_dev15_few_shots()
    dev_ids = {it["item_id"] for it in runner.load_split_items("dev_15")}
    smoke_items = runner.load_split_items("smoke_20")
    smoke_ids = {it["item_id"] for it in smoke_items}
    smoke_texts = {runner._norm_text(it["text"]) for it in smoke_items}

    assert {ex["item_id"] for ex in exemplars} <= dev_ids
    assert {ex["item_id"] for ex in exemplars}.isdisjoint(smoke_ids)
    assert {runner._norm_text(ex["text"]) for ex in exemplars}.isdisjoint(smoke_texts)

    # All 10 active atoms observable in dev_15 are covered by dev_15 exemplars
    ex_atoms = {
        atom
        for ex in exemplars
        for node in ex["ast_obj"]["nodes"]
        for atom in node["atoms"]
    }
    expected_dev15_atoms = {
        "TREATS",
        "CAUSES",
        "INHIBITS",
        "STIMULATES",
        "AFFECTS",
        "HAS_AGENT",
        "HAS_THEME",
        "FACT",
        "PROBABLE",
        "NEG",
    }
    assert expected_dev15_atoms <= ex_atoms

    ext_msgs = runner.build_extraction_messages("Aspirin treats headache.", exemplars)
    ext_sys = ext_msgs[0]["content"]
    judge_sys = runner.build_judge_messages("Aspirin treats headache.", {"nodes": []}, exemplars)[0]["content"]

    # All 13 active atoms + default FACT + CONDITIONAL PP boundary appear in both prompts
    for atom in sorted(ACTIVE_SINGLE_SENTENCE_ATOMS):
        assert atom in ext_sys
        assert atom in judge_sys
    assert "DEFAULT FACT" in ext_sys
    assert "CONDITIONAL" in ext_sys and "in higher doses" in ext_sys
    assert "default FACT" in judge_sys

    # "indicate" contradiction resolved: NOT under PROBABLE, IS under POSSIBLE, and compiler maps it to POSSIBLE
    probable_line = next(line for line in runner.ATOM_SPEC_TEXT.splitlines() if "* PROBABLE:" in line)
    possible_line = next(line for line in runner.ATOM_SPEC_TEXT.splitlines() if "* POSSIBLE:" in line)
    assert "indicate" not in probable_line
    assert "indicate" in possible_line
    inv_ind = compile_inventory_v2("Preliminary data indicate that metformin reduces glucose.", None)
    ind_atoms = {b.atom for b in inv_ind}
    assert "POSSIBLE" in ind_atoms
    assert "PROBABLE" not in ind_atoms
    assert "FACT" not in ind_atoms


def test_s3_p1_1_general_syntax_and_dynamic_repeat_atom(tmp_path: Path) -> None:
    # 1. Multi-clause / clinical regimen *therapy -> len > 1
    inv_regimen = compile_inventory_v2(
        "Patients in group A may receive increasing doses of cisplatin chemotherapy for solid tumors.",
        None,
    )
    assert len(inv_regimen) > 1
    reg_atoms = {b.atom for b in inv_regimen}
    assert {"TREATS", "HAS_AGENT", "HAS_THEME", "POSSIBLE"} <= reg_atoms
    assert any(b.atom == "HAS_AGENT" and b.text == "cisplatin" for b in inv_regimen)

    # 2. Nominal modality: "possibility", "probability", "potential"
    inv_poss = compile_inventory_v2(
        "The possibility of severe adverse effects cannot be excluded.",
        None,
    )
    poss_atoms = {b.atom for b in inv_poss}
    assert {"AFFECTS", "NEG", "POSSIBLE"} <= poss_atoms
    assert "FACT" not in poss_atoms

    inv_prob = compile_inventory_v2(
        "There is a high probability that statins reduce cardiovascular risk.",
        None,
    )
    prob_atoms = {b.atom for b in inv_prob}
    assert {"INHIBITS", "HAS_AGENT", "HAS_THEME", "PROBABLE"} <= prob_atoms
    assert "FACT" not in prob_atoms

    inv_pot = compile_inventory_v2(
        "Smoking has the potential to cause lung cancer.",
        None,
    )
    pot_atoms = {b.atom for b in inv_pot}
    assert {"CAUSES", "HAS_AGENT", "HAS_THEME", "POSSIBLE"} <= pot_atoms
    assert "FACT" not in pot_atoms

    # 3. Adjectival / copular prepositional theme attachment ("supportive for X", "indicative of X")
    inv_supp = compile_inventory_v2(
        "Targeted therapies can be supportive for chronic autoimmune disorders.",
        None,
    )
    assert any(b.atom == "TREATS" for b in inv_supp)
    assert any(b.atom == "HAS_THEME" and "chronic autoimmune disorders" in b.text for b in inv_supp)
    assert any(b.atom == "POSSIBLE" for b in inv_supp)

    inv_amod = compile_inventory_v2(
        "A therapy supportive for chronic pain should be considered.",
        None,
    )
    assert any(b.atom == "TREATS" for b in inv_amod)
    assert any(b.atom == "HAS_THEME" and b.text == "chronic pain" for b in inv_amod)
    assert any(b.atom == "PROBABLE" for b in inv_amod)

    inv_indic = compile_inventory_v2(
        "Early treatment is indicative of favorable neurological recovery.",
        None,
    )
    assert any(b.atom == "TREATS" for b in inv_indic)
    assert any(b.atom == "HAS_THEME" and "favorable neurological recovery" in b.text for b in inv_indic)

    # 4. Dynamic has_repeat_atom in build_summary_diagnostics ignores stale static JSON metadata
    items = [
        {
            "item_id": "dyn/repeat_true_despite_stale_false",
            "task": "BioRED",
            "dataset": "BioRED",
            "text": "Drug A prevents infection and reduces fever.",
            "has_repeat_atom": False,  # Stale metadata!
        },
        {
            "item_id": "dyn/repeat_false_despite_stale_true",
            "task": "BioRED",
            "dataset": "BioRED",
            "text": "Aspirin treats headache.",
            "has_repeat_atom": True,  # Stale metadata!
        },
    ]
    records = []
    ext_ckpts = {}
    self_ckpts = {}
    cross_ckpts = {}
    for it in items:
        for m in runner.DEFAULT_MODELS:
            is_rep = it["item_id"] == "dyn/repeat_true_despite_stale_false"
            ast_obj = {
                "nodes": [
                    {"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True}
                ]
            }
            records.append(
                {
                    "item_id": it["item_id"],
                    "task": "BioRED",
                    "dataset": "BioRED",
                    "model": m,
                    "arm": "v2",
                    "raw_output": json.dumps(ast_obj),
                    "parsed_answer": ast_obj,
                    "correct": None,
                    "verifier_v1": "FAIL-AMBIGUOUS" if is_rep else "ACCEPT",
                    "verifier_v2": "FAIL-OMISSION",
                    "verifier_v2_r17_legacy": "FAIL-OMISSION",
                    "schema_only": "ACCEPT",
                    "self_check": "ACCEPT",
                    "cross_judge": "ACCEPT",
                    "truncated": False,
                    "tokens": 20,
                    "latency_ms": 5.0,
                }
            )
            ext_ckpts[(it["item_id"], m)] = {"tokens": 10, "truncated": False, "input_truncated": False}
            self_ckpts[(it["item_id"], m)] = {"tokens": 5, "truncated": False, "input_truncated": False, "parse_ok": True}
            cross_ckpts[(it["item_id"], m)] = {"tokens": 5, "truncated": False, "input_truncated": False, "parse_ok": True}

    summary = runner.build_summary_diagnostics(
        split="smoke_20",
        mode="cpu_mock",
        models=list(runner.DEFAULT_MODELS),
        items=items,
        per_item_records=records,
        ext_ckpts=ext_ckpts,
        self_ckpts=self_ckpts,
        cross_ckpts=cross_ckpts,
        vram_logs={},
        probe_time_ms=1.0,
        input_fingerprint="0" * 64,
        run_fingerprint=None,
    )
    l3 = summary["light_3_verifier_and_oov"]
    assert l3["repeat_atom_n"] == 2
    assert l3["repeat_atom_v1_ambiguous_rate"] == 1.0
    assert l3["repeat_atom_v2_ambiguous_rate"] == 0.0


@requires_local_splits
def test_s3_p1_2_and_nb_s3_1_judge_anti_parroting_and_spacy_fingerprint(tmp_path: Path) -> None:
    exemplars = runner.load_dev15_few_shots()
    msgs = runner.build_judge_messages(
        "Aspirin treats fever.",
        {"nodes": [{"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True}]},
        exemplars,
    )
    canned_phrase = "All active boundaries have separate single-atom scientific=true nodes (len(atoms)==1 each, so no Collapse)."
    joined = json.dumps(msgs, ensure_ascii=True)
    assert canned_phrase not in joined

    import re as _re

    assistant_payloads = [json.loads(m["content"]) for m in msgs if m["role"] == "assistant"]
    for p in assistant_payloads:
        assert _re.search(r"\bn\d+\b", p["reason"]), f"Missing node_id in reason: {p}"

    # Verify false Collapse diagnostic counts 0-multi-atom items whose judge claimed Collapse
    items = [
        {"item_id": "x/1", "task": "BioRED", "dataset": "BioRED", "text": "Aspirin treats headache."}
    ]
    ast_single = {"nodes": [{"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True}]}
    records = [
        {
            "item_id": "x/1",
            "task": "BioRED",
            "dataset": "BioRED",
            "model": "Qwen2.5-7B-Instruct",
            "arm": "v2",
            "raw_output": json.dumps(ast_single),
            "parsed_answer": ast_single,
            "correct": None,
            "verifier_v1": "FAIL-OMISSION",
            "verifier_v2": "FAIL-OMISSION",
            "verifier_v2_r17_legacy": "FAIL-OMISSION",
            "schema_only": "ACCEPT",
            "self_check": "REJECT (Collapse)",
            "cross_judge": "REJECT (Omission)",
            "truncated": False,
            "tokens": 20,
            "latency_ms": 5.0,
        }
    ]
    summary = runner.build_summary_diagnostics(
        split="smoke_20",
        mode="cpu_mock",
        models=["Qwen2.5-7B-Instruct"],
        items=items,
        per_item_records=records,
        ext_ckpts={("x/1", "Qwen2.5-7B-Instruct"): {"tokens": 10, "truncated": False, "input_truncated": False}},
        self_ckpts={("x/1", "Qwen2.5-7B-Instruct"): {"tokens": 5, "truncated": False, "input_truncated": False, "parse_ok": True}},
        cross_ckpts={},
        vram_logs={},
        probe_time_ms=1.0,
        input_fingerprint="0" * 64,
        run_fingerprint=None,
    )
    assert summary["light_4_non_holdout_diagnostics"]["judge_false_collapse_counts"] == {
        "self_check": 1,
        "cross_judge": 0,
    }

    # [NB-S3-1] run_fingerprint.json includes spacy_version and spacy_model_version
    out_dir = tmp_path / "spacy_fp"
    runner.run_pipeline(
        split="smoke_20",
        models=["Qwen2.5-7B-Instruct"],
        output_dir=out_dir,
        smoke_n=1,
        resume=False,
        cpu_mock=True,
    )
    fp = json.loads((out_dir / "run_fingerprint.json").read_text(encoding="utf-8"))
    import spacy

    assert fp["spacy_version"] == spacy.__version__
    assert fp["spacy_model_version"] == "3.8.0"


# ---------------------------------------------------------------------------
# 8. Stage 3 Round 4 Remediation Tests (S3R3-P0-JUDGE, S3R3-P1-1, NB-S3R3-2)
# ---------------------------------------------------------------------------


@requires_local_splits
def test_s3r3_p0_judge_balanced_1_to_1_exemplars_and_per_judge_collapse_diag() -> None:
    exemplars = runner.load_dev15_few_shots()
    dev_by_id = {it["item_id"]: it for it in runner.load_split_items("dev_15")}
    smoke_ids = {it["item_id"] for it in runner.load_split_items("smoke_20")}
    eval_ids = {it["item_id"] for it in runner.load_split_items("eval_250")}

    j_exemplars = runner.build_judge_exemplars(exemplars)
    accepts = [j for j in j_exemplars if j["decision"] == "ACCEPT"]
    rejects = [j for j in j_exemplars if j["decision"] == "REJECT"]
    assert len(accepts) == len(rejects) >= 2
    assert len(accepts) == 3

    # Also verify build_judge_messages emits exact 1:1 assistant turns
    msgs = runner.build_judge_messages("Aspirin treats fever.", {"nodes": []}, exemplars)
    assistant_payloads = [json.loads(m["content"]) for m in msgs if m["role"] == "assistant"]
    assert sum(1 for p in assistant_payloads if p["decision"] == "ACCEPT") == 3
    assert sum(1 for p in assistant_payloads if p["decision"] == "REJECT") == 3

    # Every judge exemplar must come strictly from dev_15, have 0 overlap with smoke/eval,
    # and genuinely pass/fail verify_mapping_v2 as labeled.
    accept_atoms: set[str] = set()
    max_accept_nodes = 0
    for jex in j_exemplars:
        iid = jex["item_id"]
        assert iid in dev_by_id
        assert iid not in smoke_ids
        assert iid not in eval_ids
        assert jex["text"] == dev_by_id[iid]["text"]

        nodes, schema_dec, _ = runner.validate_and_build_ast(jex["candidate_ast"])
        assert schema_dec == "ACCEPT" and nodes is not None
        inv_v2 = compile_inventory_v2(jex["text"], None)
        v2_res = verify_mapping_v2(inv_v2, None, nodes, strict_closed_vocab=True)
        assert v2_res.decision == jex["expected_v2_decision"]
        if jex["decision"] == "ACCEPT":
            assert v2_res.decision == ACCEPT
            max_accept_nodes = max(max_accept_nodes, len(nodes))
            for n in nodes:
                accept_atoms.update(n.atoms)
        else:
            assert v2_res.decision != ACCEPT

    # Positive exemplars cover default FACT, PROBABLE modality, and multi-node positive AST
    assert "FACT" in accept_atoms
    assert "PROBABLE" in accept_atoms
    assert max_accept_nodes >= 5

    # Per-judge collapse diagnostic: detect single-judge 0% accept collapse while ignoring skipped rows
    items = [
        {"item_id": "x/1", "task": "BioRED", "dataset": "BioRED", "text": "Aspirin treats headache."},
        {"item_id": "x/2", "task": "BioRED", "dataset": "BioRED", "text": "Insulin increases glucose uptake."},
    ]
    ast_ok = {"nodes": [{"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True}]}
    records = [
        # Qwen extraction: Qwen self_check=ACCEPT, Llama cross_judge=REJECT (0% Llama!)
        {
            "item_id": "x/1",
            "task": "BioRED",
            "dataset": "BioRED",
            "model": "Qwen2.5-7B-Instruct",
            "arm": "v2",
            "raw_output": json.dumps(ast_ok),
            "parsed_answer": ast_ok,
            "correct": None,
            "verifier_v1": "ACCEPT",
            "verifier_v2": "ACCEPT",
            "verifier_v2_r17_legacy": "ACCEPT",
            "schema_only": "ACCEPT",
            "self_check": "ACCEPT",
            "cross_judge": "REJECT (Extra-Atom)",
            "truncated": False,
            "tokens": 20,
            "latency_ms": 5.0,
        },
        # Llama extraction failed parse -> both judges skipped!
        {
            "item_id": "x/2",
            "task": "BioRED",
            "dataset": "BioRED",
            "model": "Llama-3.1-8B-Instruct",
            "arm": "v2",
            "raw_output": "{bad",
            "parsed_answer": None,
            "correct": None,
            "verifier_v1": "FAIL-JSON-PARSE",
            "verifier_v2": "FAIL-JSON-PARSE",
            "verifier_v2_r17_legacy": "FAIL-JSON-PARSE",
            "schema_only": "REJECT",
            "self_check": "REJECT (SKIPPED_EXTRACTION_PARSE_FAIL)",
            "cross_judge": "REJECT (SKIPPED_EXTRACTION_PARSE_FAIL)",
            "truncated": False,
            "tokens": 10,
            "latency_ms": 5.0,
        },
    ]
    ext_ckpts = {
        ("x/1", "Qwen2.5-7B-Instruct"): {"tokens": 10, "input_tokens": 1800, "truncated": False, "input_truncated": False},
        ("x/2", "Llama-3.1-8B-Instruct"): {"tokens": 10, "input_tokens": 1810, "truncated": False, "input_truncated": False},
    }
    self_ckpts = {
        ("x/1", "Qwen2.5-7B-Instruct"): {"judge_model": "Qwen2.5-7B-Instruct", "tokens": 5, "input_tokens": 2100, "truncated": False, "input_truncated": False, "parse_ok": True, "formatted": "ACCEPT"},
        ("x/2", "Llama-3.1-8B-Instruct"): {"judge_model": "Llama-3.1-8B-Instruct", "tokens": 0, "input_tokens": 0, "truncated": False, "input_truncated": False, "parse_ok": True, "formatted": "REJECT (SKIPPED_EXTRACTION_PARSE_FAIL)"},
    }
    cross_ckpts = {
        ("x/1", "Qwen2.5-7B-Instruct"): {"judge_model": "Llama-3.1-8B-Instruct", "tokens": 5, "input_tokens": 2150, "truncated": False, "input_truncated": False, "parse_ok": True, "formatted": "REJECT (Extra-Atom)"},
        ("x/2", "Llama-3.1-8B-Instruct"): {"judge_model": "Qwen2.5-7B-Instruct", "tokens": 0, "input_tokens": 0, "truncated": False, "input_truncated": False, "parse_ok": True, "formatted": "REJECT (SKIPPED_EXTRACTION_PARSE_FAIL)"},
    }
    summary = runner.build_summary_diagnostics(
        split="smoke_20",
        mode="cpu_mock",
        models=list(runner.DEFAULT_MODELS),
        items=items,
        per_item_records=records,
        ext_ckpts=ext_ckpts,
        self_ckpts=self_ckpts,
        cross_ckpts=cross_ckpts,
        vram_logs={},
        probe_time_ms=1.0,
        input_fingerprint="0" * 64,
        run_fingerprint=None,
    )
    l4 = summary["light_4_non_holdout_diagnostics"]
    by_jm = l4["accept_rate_by_judge_model"]
    assert by_jm["Qwen2.5-7B-Instruct"]["total"] == 2
    assert by_jm["Qwen2.5-7B-Instruct"]["skipped"] == 1
    assert by_jm["Qwen2.5-7B-Instruct"]["non_skipped"] == 1
    assert by_jm["Qwen2.5-7B-Instruct"]["overall_accept_rate"] == 0.5
    assert by_jm["Qwen2.5-7B-Instruct"]["non_skipped_accept_rate"] == 1.0
    assert by_jm["Llama-3.1-8B-Instruct"]["total"] == 2
    assert by_jm["Llama-3.1-8B-Instruct"]["skipped"] == 1
    assert by_jm["Llama-3.1-8B-Instruct"]["non_skipped"] == 1
    assert by_jm["Llama-3.1-8B-Instruct"]["overall_accept_rate"] == 0.0
    assert by_jm["Llama-3.1-8B-Instruct"]["non_skipped_accept_rate"] == 0.0
    assert l4["judge_collapse_warning"] is True
    assert l4["collapsed_judge_models"] == ["Llama-3.1-8B-Instruct"]


@requires_local_splits
def test_s3r3_p1_1_and_nb_s3r3_2_max_seq_len_input_tokens_and_micropattern(tmp_path: Path) -> None:
    assert runner.MAX_SEQ_LEN == 3072
    assert runner.MAX_NEW_TOKENS == 1024

    # [NB-S3R3-2] 'If untreated, X causes Y' must NOT list spurious TREATS
    exemplars = runner.load_dev15_few_shots()
    ext_sys = runner.build_extraction_messages("Aspirin treats headache.", exemplars)[0]["content"]
    assert "'If untreated, X causes Y' -> CAUSES, HAS_AGENT, HAS_THEME, CONDITIONAL" in ext_sys
    assert "'If untreated, X causes Y' -> TREATS" not in ext_sys

    # [S3R3-P1-1] Verify input_tokens persisted to raw_*.jsonl and max_input_tokens in summary_diagnostics.json
    out_dir = tmp_path / "r4_mock"
    res = runner.run_pipeline(
        split="smoke_20",
        models=list(runner.DEFAULT_MODELS),
        output_dir=out_dir,
        smoke_n=4,
        resume=False,
        cpu_mock=True,
    )
    fp = json.loads((out_dir / "run_fingerprint.json").read_text(encoding="utf-8"))
    assert fp["max_seq_len"] == 3072
    assert fp["max_new_tokens"] == 1024

    ext_rows = [json.loads(l) for l in (out_dir / "raw_extractions.jsonl").read_text(encoding="utf-8").splitlines()]
    self_rows = [json.loads(l) for l in (out_dir / "raw_self_checks.jsonl").read_text(encoding="utf-8").splitlines()]
    cross_rows = [json.loads(l) for l in (out_dir / "raw_cross_judges.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("input_tokens" in r and r["input_tokens"] > 0 for r in ext_rows)
    assert all("input_tokens" in r and r["input_tokens"] > 0 for r in self_rows)
    assert all("input_tokens" in r and r["input_tokens"] > 0 for r in cross_rows)

    l2 = res["summary"]["light_2_truncation"]
    assert l2["max_input_tokens"] == {
        "extraction": max(r["input_tokens"] for r in ext_rows),
        "self_check": max(r["input_tokens"] for r in self_rows),
        "cross_judge": max(r["input_tokens"] for r in cross_rows),
        "overall": max(
            max(r["input_tokens"] for r in ext_rows),
            max(r["input_tokens"] for r in self_rows),
            max(r["input_tokens"] for r in cross_rows),
        ),
    }
    assert l2["max_input_tokens"]["overall"] <= runner.MAX_SEQ_LEN

    l4 = res["summary"]["light_4_non_holdout_diagnostics"]
    assert set(l4["accept_rate_by_judge_model"].keys()) == set(runner.DEFAULT_MODELS)
    assert l4["judge_collapse_warning"] is False
    assert l4["collapsed_judge_models"] == []


# ---------------------------------------------------------------------------
# 9. Qwen/Qwen3.8-27B Support, Qwen3_5ForConditionalGeneration, & Single-Model N/A
# ---------------------------------------------------------------------------


def test_qwen38_27b_registration_aliases_and_vram_budget() -> None:
    resolved = runner.normalize_model_names(
        ["Qwen/Qwen3.8-27B", "qwen3.8-27b", "qwen38-27b", "Qwen3.8-27B"]
    )
    assert resolved == ["Qwen3.8-27B"]

    fallback_resolved = runner.normalize_model_names(
        ["Qwen/Qwen3-30B-A3B-Instruct-2507", "qwen3-30b-a3b-instruct-2507"]
    )
    assert fallback_resolved == ["Qwen3-30B-A3B-Instruct-2507"]

    spec = runner.MODEL_SPECS["Qwen3.8-27B"]
    assert spec.hf_id == "Qwen/Qwen3.8-27B"
    assert spec.stop_token == "<|im_end|>"
    assert spec.gated is False
    assert spec.prefer_image_text_to_text is True

    a100_80 = runner.check_vram_budget("Qwen3.8-27B", 80.0)
    assert a100_80["within_budget"] is True
    for small_vram in (16.0, 24.0, 40.0):
        with pytest.raises(RuntimeError, match="HOLD"):
            runner.check_vram_budget("Qwen3.8-27B", small_vram)


def test_qwen3_5_conditional_generation_uses_auto_model_for_image_text_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.manual_seed = lambda seed: None
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda idx: types.SimpleNamespace(total_memory=80e9),
        manual_seed_all=lambda seed: None,
        reset_peak_memory_stats=lambda idx: None,
    )
    fake_torch.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeTok:
        eos_token_id = 248044
        pad_token_id = None

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 248046 if tok == "<|im_end|>" else -1

    class _FakeModelObj:
        def eval(self) -> None:
            pass

    calls: list[tuple[str, str, dict]] = []

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(hf_id: str, **kwargs):
            return _FakeTok()

    class _FakeAutoConfig:
        def __init__(self, archs: list[str], model_type: str) -> None:
            self._archs = archs
            self._model_type = model_type

        def from_pretrained(self, hf_id: str, **kwargs):
            return types.SimpleNamespace(
                architectures=self._archs, model_type=self._model_type
            )

    class _FakeImageTextToText:
        @staticmethod
        def from_pretrained(hf_id: str, **kwargs):
            calls.append(("AutoModelForImageTextToText", hf_id, kwargs))
            return _FakeModelObj()

    class _FakeCausalLM:
        @staticmethod
        def from_pretrained(hf_id: str, **kwargs):
            calls.append(("AutoModelForCausalLM", hf_id, kwargs))
            return _FakeModelObj()

    # 1. Qwen3_5ForConditionalGeneration must route to AutoModelForImageTextToText
    fake_tf = types.ModuleType("transformers")
    fake_tf.__version__ = "4.59.0"
    fake_tf.AutoTokenizer = _FakeAutoTokenizer
    fake_tf.AutoConfig = _FakeAutoConfig(["Qwen3_5ForConditionalGeneration"], "qwen3_5")
    fake_tf.AutoModelForImageTextToText = _FakeImageTextToText
    fake_tf.AutoModelForCausalLM = _FakeCausalLM
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    backend = runner.HfGpuBackend(
        seed=runner.SEED, hf_revisions={"Qwen3.8-27B": "rev_qwen38"}
    )
    info = backend.load_model("Qwen3.8-27B")
    assert info["loader"] == "_FakeImageTextToText"
    assert info["eos_token_ids"] == [248044, 248046]
    assert len(calls) == 1
    assert calls[0][0] == "AutoModelForImageTextToText"
    assert calls[0][1] == "Qwen/Qwen3.8-27B"
    assert calls[0][2]["revision"] == "rev_qwen38"
    assert calls[0][2]["dtype"] == "bf16"

    # 2. Missing AutoModelForImageTextToText gives graceful HOLD error for Qwen3_5
    calls.clear()
    fake_tf_old = types.ModuleType("transformers")
    fake_tf_old.__version__ = "4.40.0"
    fake_tf_old.AutoTokenizer = _FakeAutoTokenizer
    fake_tf_old.AutoConfig = _FakeAutoConfig(["Qwen3_5ForConditionalGeneration"], "qwen3_5")
    fake_tf_old.AutoModelForCausalLM = _FakeCausalLM
    monkeypatch.setitem(sys.modules, "transformers", fake_tf_old)

    backend_old = runner.HfGpuBackend(
        seed=runner.SEED, hf_revisions={"Qwen3.8-27B": "rev_qwen38"}
    )
    with pytest.raises(RuntimeError, match="AutoModelForImageTextToText"):
        backend_old.load_model("Qwen3.8-27B")
    assert calls == []

    # 3. CausalLM models still load cleanly via AutoModelForCausalLM even without AutoModelForImageTextToText
    fake_tf_old.AutoConfig = _FakeAutoConfig(["Qwen2ForCausalLM"], "qwen2")
    backend_q25 = runner.HfGpuBackend(
        seed=runner.SEED, hf_revisions={"Qwen2.5-7B-Instruct": "rev_q25"}
    )
    info_q25 = backend_q25.load_model("Qwen2.5-7B-Instruct")
    assert info_q25["loader"] == "_FakeCausalLM"
    assert len(calls) == 1 and calls[0][0] == "AutoModelForCausalLM"


def test_enable_thinking_chat_template_fallback_and_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import types

    class _FakeTensor:
        def __init__(self, vals: list[int]) -> None:
            self._vals = vals
            self.shape = (1, len(vals))

        def __getitem__(self, key):
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], slice):
                return _FakeTensor(self._vals[key[1]])
            if key == 0:
                return _Fake1DTensor(self._vals)
            raise KeyError(key)

        def to(self, device):
            return self

    class _Fake1DTensor:
        def __init__(self, vals: list[int]) -> None:
            self._vals = vals
            self.shape = (len(vals),)

        def __getitem__(self, key):
            if isinstance(key, slice):
                return _Fake1DTensor(self._vals[key])
            return self._vals[key]

    class _FakeEncoded(dict):
        def to(self, device):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            in_len = kwargs["input_ids"].shape[1]
            return _FakeTensor([1] * (in_len + 3))

    # 1. Tokenizer supporting enable_thinking receives enable_thinking=False by default
    seen_kwargs: list[dict] = []

    class _ThinkAwareTokenizer:
        eos_token_id = 248044
        pad_token_id = 248044
        all_special_tokens = ["<|im_end|>", "<|endoftext|>", "<think>", "</think>"]

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            seen_kwargs.append(dict(kwargs))
            if kwargs.get("enable_thinking"):
                return "<|im_start|>assistant\n<think>\n"
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

        def __call__(self, text, return_tensors="pt", truncation=False):
            return _FakeEncoded({"input_ids": _FakeTensor([1, 2, 3])})

        def decode(self, ids, skip_special_tokens=True):
            assert skip_special_tokens is False
            if seen_kwargs and seen_kwargs[-1].get("enable_thinking"):
                return 'step 1</think>\n{"nodes": []}<|im_end|>'
            return '{"nodes": []}<|im_end|>'

    backend_default = runner.HfGpuBackend(seed=runner.SEED)
    assert backend_default.enable_thinking is False
    backend_default._loaded_name = "Qwen3.8-27B"
    backend_default._tokenizer = _ThinkAwareTokenizer()
    backend_default._model = _FakeModel()
    backend_default._eos_ids = [248044, 248046]

    out_off = backend_default.generate(
        "Qwen3.8-27B", [{"role": "user", "content": "hi"}], item_id="t/1", stage="extract"
    )
    assert seen_kwargs[-1] == {"enable_thinking": False}
    assert out_off["raw_output"] == '{"nodes": []}'
    assert runner.parse_strict_json_object(out_off["raw_output"])[0] == {"nodes": []}

    # With enable_thinking=True and prompt opening <think>\n, prepend <think> so depth balances
    backend_on = runner.HfGpuBackend(seed=runner.SEED, enable_thinking=True)
    backend_on._loaded_name = "Qwen3.8-27B"
    backend_on._tokenizer = _ThinkAwareTokenizer()
    backend_on._model = _FakeModel()
    backend_on._eos_ids = [248044, 248046]
    out_on = backend_on.generate(
        "Qwen3.8-27B", [{"role": "user", "content": "hi"}], item_id="t/1", stage="extract"
    )
    assert seen_kwargs[-1] == {"enable_thinking": True}
    assert out_on["raw_output"].startswith("<think>\nstep 1</think>")
    assert runner.parse_strict_json_object(out_on["raw_output"])[0] == {"nodes": []}

    # 2. Fallbacks when apply_chat_template does NOT accept enable_thinking
    class _NoThinkArgTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "PLAIN_PROMPT"

    assert (
        runner._format_chat_prompt(
            _NoThinkArgTokenizer(), [{"role": "user", "content": "hi"}], enable_thinking=False
        )
        == "PLAIN_PROMPT"
    )

    class _KwargsRejectingTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            if "enable_thinking" in kwargs:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            return "FALLBACK_PROMPT"

    assert (
        runner._format_chat_prompt(
            _KwargsRejectingTokenizer(), [{"role": "user", "content": "hi"}], enable_thinking=False
        )
        == "FALLBACK_PROMPT"
    )

    # 3. CLI flag defaults to False and toggles via --enable-thinking
    args_default = runner._build_parser().parse_args([])
    assert args_default.enable_thinking is False
    args_enabled = runner._build_parser().parse_args(["--enable-thinking"])
    assert args_enabled.enable_thinking is True


@requires_local_splits
def test_single_model_cross_judge_and_majority_vote_na_preserved(
    tmp_path: Path,
) -> None:
    assert runner.extract_binary_decision("N/A_SINGLE_MODEL") == "N/A_SINGLE_MODEL"
    assert runner.compute_majority_vote("ACCEPT", "ACCEPT", "N/A_SINGLE_MODEL") == "N/A_SINGLE_MODEL"
    assert runner.compute_majority_vote("REJECT", "REJECT", "N/A_SINGLE_MODEL") == "N/A_SINGLE_MODEL"
    assert runner.compute_both_accept_2of2("ACCEPT", "N/A_SINGLE_MODEL") == "N/A_SINGLE_MODEL"

    out_dir = tmp_path / "single_qwen38_mock"
    res = runner.run_pipeline(
        split="smoke_20",
        models=["Qwen3.8-27B"],
        output_dir=out_dir,
        smoke_n=3,
        resume=False,
        cpu_mock=True,
    )
    assert res["per_item_count"] == 3
    per_rows = [
        json.loads(l)
        for l in (out_dir / "per_item_records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["model"] == "Qwen3.8-27B" for r in per_rows)
    assert all(r["cross_judge"] == "N/A_SINGLE_MODEL" for r in per_rows)

    gold_truth = {(r["item_id"], r["model"]): True for r in per_rows}
    long_rows = runner.export_long_table_6arms(per_rows, gold_truth_by_key=gold_truth)
    for lr in long_rows:
        if lr["arm"] in ("cross_judge", "majority_vote"):
            assert lr["correct"] is None
        else:
            assert isinstance(lr["correct"], bool)

    l4 = res["summary"]["light_4_non_holdout_diagnostics"]
    assert l4["arm_accept_rates"]["cross_judge"] == "N/A_SINGLE_MODEL"
    assert l4["arm_accept_rates"]["majority_vote"] == "N/A_SINGLE_MODEL"
    assert l4["arm_reject_rates"]["cross_judge"] == "N/A_SINGLE_MODEL"
    assert l4["arm_reject_rates"]["majority_vote"] == "N/A_SINGLE_MODEL"
    assert l4["both_accept_2of2_reject_rate"] == "N/A_SINGLE_MODEL"
    assert l4["v2_vs_baseline_matrix"]["cross_judge"]["na_single_model"] == 3
    assert l4["v2_vs_baseline_matrix"]["majority_vote"]["na_single_model"] == 3
    assert l4["v2_vs_baseline_matrix"]["cross_judge"]["both_reject"] == 0
    assert l4["v2_vs_baseline_matrix"]["majority_vote"]["both_reject"] == 0

