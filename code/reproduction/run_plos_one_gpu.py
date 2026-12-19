#!/usr/bin/env python3
"""Colab dual-model GPU inference & baseline runner for PLOS ONE Route A.

Implements docs/plos_one_route_a_plan.md §5 & §7.2:
- Models: Qwen/Qwen2.5-7B-Instruct, meta-llama/Llama-3.1-8B-Instruct,
  Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration via AutoModelForImageTextToText),
  and Qwen/Qwen3-30B-A3B-Instruct-2507 (bfloat16).
- Sequential model loading on single GPU (del model; torch.cuda.empty_cache()) with
  VRAM/KV check <= 0.88 * VRAM ([NB-2]) and lightweight diagnostic probe logging (<= 2%).
- Locked deterministic config: apply_chat_template(..., tokenize=False, add_generation_prompt=True,
  enable_thinking=False when supported), exact eos_token_id (<|im_end|> / <|eot_id|>),
  do_sample=False, seed=202603, max_seq_len=3072, max_new_tokens=1024, depth-tracked
  <think> stripping (unclosed -> FAIL-THINK-UNCLOSED), retries=0, few-shot exemplars from dev_15.json only.
- Information-equivalent baselines: v1, v2, schema_only, self_check, cross_judge, majority_vote.
- Atomic 16-field per-item .jsonl + idempotent --resume + 6-arm long-table export ([NB-3])
  + summary_diagnostics.json (Light 1..4 + training lights marked N/A).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_CALC_ROOT = HERE.parent
DATA_DIR = HERE / "data" / "plos_one"

# Ensure sibling implementation/ and fault_constructors_v2 load without PYTHONPATH.
if str(REPO_CALC_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_CALC_ROOT))

from implementation.plos_one_v2 import (  # noqa: E402
    ACCEPT,
    ACTIVE_SINGLE_SENTENCE_ATOMS,
    FAIL_AMBIGUOUS,
    FAIL_COMPLEXITY_CAP,
    INACTIVE_SINGLE_SENTENCE_ATOMS,
    HornRule,
    Node,
    compile_inventory,
    compile_inventory_v2,
    decide_mapping_v1,
    verify_mapping_v2,
)

def _load_fc_v2():
    fc_path = HERE / "fault_constructors_v2.py"
    spec = importlib.util.spec_from_file_location("fault_constructors_v2", fc_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fault_constructors_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


fc_v2 = _load_fc_v2()

# Locked inference parameters (§5.1)
SEED = 202603
BATCH_SIZE = 1
MAX_SEQ_LEN = 3072
MAX_NEW_TOKENS = 1024
RETRIES = 0
VRAM_UTIL_CAP = 0.88
MIN_GPU_VRAM_GB = 22.0  # Disallow T4 (16 GB); require L4 (24 GB) or A100 (40+ GB)
DEFAULT_ENABLE_THINKING = False

ARMS: tuple[str, ...] = (
    "v2",
    "v1",
    "schema_only",
    "self_check",
    "cross_judge",
    "majority_vote",
)

RECORD_KEYS_16: tuple[str, ...] = (
    "item_id",
    "task",
    "dataset",
    "model",
    "arm",
    "raw_output",
    "parsed_answer",
    "correct",
    "verifier_v1",
    "verifier_v2",
    "schema_only",
    "self_check",
    "cross_judge",
    "truncated",
    "tokens",
    "latency_ms",
)

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct",
)

DEV_EXEMPLAR_IDS: tuple[str, ...] = (
    "BioRED/36172ec96395",
    "HealthFC/0b548207d483",
    "CliniFact/a049c6528731",
    "HealthFC/f2d18a098126",
    "NLI4CT-P/6a5f6000ab7c",
)

# Hand-verified, gold-calibrated dev_15 few-shot ASTs (Option A1 [S2-P0-2] + S3-P0-1 parity):
# balanced parentheses, zero discourse/stopword spans, zero OOV/inactive atoms,
# covering TREATS/CAUSES/INHIBITS/STIMULATES/AFFECTS, HAS_AGENT/HAS_THEME, NEG, FACT, PROBABLE,
# and verified against compile_inventory_v2 + verify_mapping_v2.
CALIBRATED_DEV_EXEMPLAR_ASTS: dict[str, dict[str, Any]] = {
    "BioRED/36172ec96395": {
        "nodes": [
            {"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True, "evidence": "treat"},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True, "evidence": "Apomorphine"},
            {
                "node_id": "n3",
                "atoms": ["HAS_THEME"],
                "rules": [],
                "scientific": True,
                "evidence": "symptoms of Parkinson's disease",
            },
            {"node_id": "n4", "atoms": ["FACT"], "rules": [], "scientific": True, "evidence": "treat"},
        ]
    },
    "HealthFC/0b548207d483": {
        "nodes": [
            {"node_id": "n1", "atoms": ["AFFECTS"], "rules": [], "scientific": True, "evidence": "effect"},
            {"node_id": "n2", "atoms": ["NEG"], "rules": [], "scientific": True, "evidence": "cannot"},
        ]
    },
    "CliniFact/a049c6528731": {
        "nodes": [
            {"node_id": "n1", "atoms": ["CAUSES"], "rules": [], "scientific": True, "evidence": "caused"},
            {
                "node_id": "n2",
                "atoms": ["HAS_AGENT"],
                "rules": [],
                "scientific": True,
                "evidence": "the patient's endogenous flora",
            },
            {
                "node_id": "n3",
                "atoms": ["HAS_THEME"],
                "rules": [],
                "scientific": True,
                "evidence": "surgical site infections (SSIs)",
            },
            {"node_id": "n4", "atoms": ["INHIBITS"], "rules": [], "scientific": True, "evidence": "prevent"},
            {"node_id": "n5", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True, "evidence": "strategies"},
            {
                "node_id": "n6",
                "atoms": ["HAS_THEME"],
                "rules": [],
                "scientific": True,
                "evidence": "bacterial contamination of the surgical incision",
            },
            {"node_id": "n7", "atoms": ["FACT"], "rules": [], "scientific": True, "evidence": "caused"},
        ]
    },
    "HealthFC/f2d18a098126": {
        "nodes": [
            {"node_id": "n1", "atoms": ["STIMULATES"], "rules": [], "scientific": True, "evidence": "increases"},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True, "evidence": "it"},
            {"node_id": "n3", "atoms": ["HAS_THEME"], "rules": [], "scientific": True, "evidence": "this risk"},
            {"node_id": "n4", "atoms": ["FACT"], "rules": [], "scientific": True, "evidence": "increases"},
        ]
    },
    "NLI4CT-P/6a5f6000ab7c": {
        "nodes": [
            {"node_id": "n1", "atoms": ["TREATS"], "rules": [], "scientific": True, "evidence": "treatments"},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True, "evidence": "trastuzumab"},
            {"node_id": "n3", "atoms": ["HAS_THEME"], "rules": [], "scientific": True, "evidence": "Patients"},
            {"node_id": "n4", "atoms": ["PROBABLE"], "rules": [], "scientific": True, "evidence": "must"},
        ]
    },
}

DISALLOWED_EXEMPLAR_EVIDENCE_SPANS: frozenset[str] = frozenset(
    {"since there", "cannot", "however", "there", "it seems plausible", "unlikely", "we show"}
)

THINK_TAG_RE = re.compile(
    "(?:\\*{1,2}|_{1,2})?[<\\uff1c]\\s*([/\\uff0f]?)\\s*think\\s*[>\\uff1e](?:\\*{1,2}|_{1,2})?",
    re.IGNORECASE,
)

ATOM_SPEC_TEXT = """13 active single-sentence atoms (ONLY these 13):
- Event (5): TREATS (treat/therapy/monotherapy/cure/alleviate); CAUSES (cause/induce/produce/trigger/lead to); INHIBITS (inhibit/suppress/block/reduce/decrease/prevent/protect against); STIMULATES (stimulate/increase/enhance/promote/activate/elevate/improve); AFFECTS (affect/effect/influence/impact/modulate/regulate). (Forbidden: ASSOCIATED_WITH)
- Factuality (4; DEFAULT FACT RULE: emit FACT unless overridden):
  * FACT: default for asserted events without negation/hedges/counterfactuals
  * PROBABLE: must, should, ought, likely, likelihood, probable, probability, probably, need
  * POSSIBLE: may, might, can (not cannot), could, would (not counterfactual), possible, possibly, possibility, potential, plausible, seem, appear, suggest, indicate, unclear, uncertain, hypothesize, speculate
  * COUNTERFACT: would have + VBN, could/cannot rule out
- Argument (2): HAS_AGENT (initiator; skip "We"/"This study"); HAS_THEME (target/outcome, incl. "supportive for X")
- Polarity (1): NEG (not, no, neither, without, cannot, failed to, unable to, unlikely)
- Condition (1): CONDITIONAL (ONLY if [not even if], unless, provided [that], assuming, dependent upon; NEVER PPs like "in higher doses"/"in patients"). (Forbidden: SAME_PRED)"""

ERROR_DEFINITIONS_TEXT = """Error definitions (13-atom contract):
1. Omission: Supported active atom (incl. default FACT) is missing. (Never expect CONDITIONAL without explicit cue.)
2. Collapse: >=2 distinct atoms in one node (len(node["atoms"]) >= 2). Separate 1-atom nodes are NEVER Collapse.
3. Extra-Atom: Unsupported active atom (e.g. invented CAUSES or PP CONDITIONAL), inactive (ASSOCIATED_WITH, SAME_PRED), or OOV atom.
4. Role-Swap: HAS_AGENT and HAS_THEME swapped.
5. Ambiguous: Redundant duplicate nodes for same span or parallel Horn rules."""


@dataclass(frozen=True)
class ModelSpec:
    short_name: str
    hf_id: str
    stop_token: str
    weights_gb: float
    kv_layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int
    overhead_gb: float
    gated: bool
    prefer_image_text_to_text: bool = False


MODEL_SPECS: dict[str, ModelSpec] = {
    "Qwen2.5-7B-Instruct": ModelSpec(
        short_name="Qwen2.5-7B-Instruct",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        stop_token="<|im_end|>",
        weights_gb=15.20,
        kv_layers=28,
        kv_heads=4,
        head_dim=128,
        dtype_bytes=2,
        overhead_gb=2.00,
        gated=False,
    ),
    "Llama-3.1-8B-Instruct": ModelSpec(
        short_name="Llama-3.1-8B-Instruct",
        hf_id="meta-llama/Llama-3.1-8B-Instruct",
        stop_token="<|eot_id|>",
        weights_gb=16.06,
        kv_layers=32,
        kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        overhead_gb=2.00,
        gated=True,
    ),
    "Qwen3.8-27B": ModelSpec(
        short_name="Qwen3.8-27B",
        hf_id="Qwen/Qwen3.8-27B",
        stop_token="<|im_end|>",
        weights_gb=55.60,
        # 64 hybrid layers: 16 full-attention KV layers (+ 48 linear-attention layers)
        kv_layers=16,
        kv_heads=4,
        head_dim=256,
        dtype_bytes=2,
        overhead_gb=3.00,
        gated=False,
        prefer_image_text_to_text=True,
    ),
    "Qwen3-30B-A3B-Instruct-2507": ModelSpec(
        short_name="Qwen3-30B-A3B-Instruct-2507",
        hf_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        stop_token="<|im_end|>",
        weights_gb=61.00,
        kv_layers=48,
        kv_heads=4,
        head_dim=128,
        dtype_bytes=2,
        overhead_gb=2.00,
        gated=False,
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "Qwen3.8-27B": "Qwen3.8-27B",
    "Qwen/Qwen3.8-27B": "Qwen3.8-27B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "qwen38-27b": "Qwen3.8-27B",
    "Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B-A3B-Instruct-2507",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "Qwen3-30B-A3B-Instruct-2507",
    "qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B-Instruct-2507",
}


class ThinkTagError(ValueError):
    """Raised when <think>...</think> nesting is unclosed or unmatched."""

    def __init__(self, message: str, *, code: str = "FAIL-THINK-UNCLOSED") -> None:
        super().__init__(message)
        self.code = code


def normalize_model_names(raw_models: list[str] | None) -> list[str]:
    if not raw_models:
        return list(DEFAULT_MODELS)
    expanded: list[str] = []
    for entry in raw_models:
        for part in entry.split(","):
            name = part.strip()
            if not name:
                continue
            if name not in MODEL_ALIASES:
                raise ValueError(
                    f"Unsupported model {name!r}. Allowed: {sorted(MODEL_ALIASES)}"
                )
            canonical = MODEL_ALIASES[name]
            if canonical not in expanded:
                expanded.append(canonical)
    if not expanded:
        raise ValueError("At least one model must be specified")
    return expanded


def estimate_model_vram_gb(
    model_name: str,
    *,
    seq_budget: int = MAX_SEQ_LEN + MAX_NEW_TOKENS,
) -> dict[str, float]:
    """Compute theoretical VRAM = weights + 2 * L * H * D * B * seq_budget + overhead."""
    spec = MODEL_SPECS[model_name]
    kv_bytes = 2 * spec.kv_layers * spec.kv_heads * spec.head_dim * spec.dtype_bytes * seq_budget
    kv_gb = round(kv_bytes / 1e9, 4)
    total_gb = round(spec.weights_gb + kv_gb + spec.overhead_gb, 2)
    return {
        "weights_gb": spec.weights_gb,
        "kv_gb": kv_gb,
        "overhead_gb": spec.overhead_gb,
        "estimated_vram_gb": total_gb,
        "seq_budget": float(seq_budget),
    }


def check_vram_budget(model_name: str, total_vram_gb: float) -> dict[str, Any]:
    """Verify sequential single-GPU VRAM fits <= 0.88 * VRAM and blocks T4 (16 GB)."""
    est = estimate_model_vram_gb(model_name)
    limit_gb = round(VRAM_UTIL_CAP * total_vram_gb, 2)
    ok = (total_vram_gb >= MIN_GPU_VRAM_GB) and (est["estimated_vram_gb"] <= limit_gb)
    info = {
        **est,
        "gpu_total_vram_gb": round(total_vram_gb, 2),
        "vram_limit_088_gb": limit_gb,
        "within_budget": ok,
    }
    if not ok:
        raise RuntimeError(
            f"HOLD: VRAM budget check failed for {model_name}: "
            f"estimated={est['estimated_vram_gb']} GB, limit(0.88*VRAM)={limit_gb} GB, "
            f"total_vram={total_vram_gb:.2f} GB (min required {MIN_GPU_VRAM_GB} GB; T4 forbidden)."
        )
    return info


def resolve_hf_token() -> str | None:
    """Read HF token at runtime from env or ~/.cache/huggingface/token; never print or embed."""
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    cache_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_path.is_file():
        tok = cache_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def preflight_hf_gated_access(model_names: list[str]) -> dict[str, str]:
    """Verify HF authorization before loading models; HOLD on failure, never swap models."""
    token = resolve_hf_token()
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "HOLD: huggingface_hub is required for GPU inference mode."
        ) from exc

    api = HfApi(token=token)
    statuses: dict[str, str] = {}
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        if spec.gated and not token:
            raise RuntimeError(
                f"HOLD: {spec.hf_id} is gated and no HF_TOKEN was found in environment "
                "or ~/.cache/huggingface/token. Do NOT silently switch models."
            )
        try:
            info = api.model_info(spec.hf_id, token=token)
            sha = getattr(info, "sha", None)
            if not isinstance(sha, str) or not sha.strip():
                raise RuntimeError(
                    f"HOLD: Could not resolve pinned commit SHA revision for {spec.hf_id}."
                )
            statuses[model_name] = sha.strip()
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"HOLD: HF gated preflight failed for {spec.hf_id}: {exc}. "
                "Do NOT silently switch models."
            ) from exc
    return statuses


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant {token!r}")


def strip_think_blocks(raw_text: str) -> str:
    """Strip nested <think>...</think> blocks with depth tracking.

    Supports standard ASCII <think>/</think>, fullwidth U+FF1C/U+FF1E/U+FF0F think tags, and
    markdown bold-wrapped variants such as **<think>**...**</think>**.
    Raises ThinkTagError('FAIL-THINK-UNCLOSED') if any <think> is unclosed or
    any </think> is unmatched.
    """
    depth = 0
    last_pos = 0
    chunks: list[str] = []
    for match in THINK_TAG_RE.finditer(raw_text):
        is_closing = bool(match.group(1))
        if not is_closing:
            if depth == 0:
                chunks.append(raw_text[last_pos : match.start()])
            depth += 1
        else:
            if depth == 0:
                raise ThinkTagError("Unmatched closing </think> tag")
            depth -= 1
            if depth == 0:
                last_pos = match.end()
    if depth != 0:
        raise ThinkTagError(f"Unclosed <think> block (remaining depth={depth})")
    chunks.append(raw_text[last_pos:])
    return "".join(chunks).strip()


def parse_strict_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None, str]:
    """Strip nested <think> blocks and strictly parse a single JSON object (retries=0)."""
    try:
        stripped = strip_think_blocks(raw_text)
    except ThinkTagError as exc:
        return None, exc.code, ""
    if not stripped:
        return None, "FAIL-JSON-EMPTY", stripped
    try:
        obj = json.loads(stripped, parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, ValueError):
        return None, "FAIL-JSON-PARSE", stripped
    if not isinstance(obj, dict):
        return None, "FAIL-JSON-NOT-OBJECT", stripped
    return obj, None, stripped


def validate_and_build_ast(
    parsed: dict[str, Any] | None,
) -> tuple[tuple[Node, ...] | None, str, dict[str, Any]]:
    """Validate candidate JSON AST schema and construct tuple[Node, ...].

    Returns (nodes_or_none, schema_only_decision, diagnostics).
    - `schema_only_decision` is 'ACCEPT' only when node fields are structurally valid,
      non-empty, unique node_id, and every atom in nodes/rules is in ACTIVE_SINGLE_SENTENCE_ATOMS.
    - If structural types are valid even with OOV/inactive atoms, `nodes` is still built so
      v1/v2 can evaluate and OOV diagnostics can be counted accurately.
    """
    diag: dict[str, Any] = {
        "schema_error": None,
        "inactive_atoms": [],
        "unknown_oov_atoms": [],
        "has_oov_or_inactive": False,
    }
    if parsed is None:
        diag["schema_error"] = "PARSED_NONE"
        return None, "REJECT", diag

    raw_nodes = parsed.get("nodes")
    if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
        diag["schema_error"] = "MISSING_OR_EMPTY_NODES"
        return None, "REJECT", diag

    seen_ids: set[str] = set()
    built_nodes: list[Node] = []
    inactive_found: set[str] = set()
    unknown_oov_found: set[str] = set()

    for idx, entry in enumerate(raw_nodes):
        if not isinstance(entry, dict):
            diag["schema_error"] = f"NODE_{idx}_NOT_OBJECT"
            return None, "REJECT", diag

        node_id = entry.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip() or node_id in seen_ids:
            diag["schema_error"] = f"NODE_{idx}_INVALID_OR_DUP_ID"
            return None, "REJECT", diag
        seen_ids.add(node_id)

        raw_atoms = entry.get("atoms")
        if not isinstance(raw_atoms, list) or not all(
            isinstance(a, str) and a.strip() for a in raw_atoms
        ):
            diag["schema_error"] = f"NODE_{idx}_INVALID_ATOMS"
            return None, "REJECT", diag

        scientific = entry.get("scientific", True)
        if not isinstance(scientific, bool):
            diag["schema_error"] = f"NODE_{idx}_INVALID_SCIENTIFIC_BOOL"
            return None, "REJECT", diag

        raw_rules = entry.get("rules", [])
        if not isinstance(raw_rules, list):
            diag["schema_error"] = f"NODE_{idx}_INVALID_RULES"
            return None, "REJECT", diag

        built_rules: list[HornRule] = []
        for r_idx, r_entry in enumerate(raw_rules):
            if not isinstance(r_entry, dict):
                diag["schema_error"] = f"NODE_{idx}_RULE_{r_idx}_NOT_OBJECT"
                return None, "REJECT", diag
            premises = r_entry.get("premises")
            head = r_entry.get("head")
            if (
                not isinstance(premises, list)
                or not all(isinstance(p, str) and p.strip() for p in premises)
                or not isinstance(head, str)
                or not head.strip()
            ):
                diag["schema_error"] = f"NODE_{idx}_RULE_{r_idx}_INVALID_FIELDS"
                return None, "REJECT", diag
            for atom in (*premises, head):
                if atom in INACTIVE_SINGLE_SENTENCE_ATOMS:
                    inactive_found.add(atom)
                elif atom not in ACTIVE_SINGLE_SENTENCE_ATOMS:
                    unknown_oov_found.add(atom)
            built_rules.append(HornRule(frozenset(premises), head))

        for atom in raw_atoms:
            if atom in INACTIVE_SINGLE_SENTENCE_ATOMS:
                inactive_found.add(atom)
            elif atom not in ACTIVE_SINGLE_SENTENCE_ATOMS:
                unknown_oov_found.add(atom)

        built_nodes.append(
            Node(
                node_id=node_id,
                atoms=frozenset(raw_atoms),
                rules=tuple(built_rules),
                scientific=scientific,
            )
        )

    diag["inactive_atoms"] = sorted(inactive_found)
    diag["unknown_oov_atoms"] = sorted(unknown_oov_found)
    diag["has_oov_or_inactive"] = bool(inactive_found or unknown_oov_found)
    if inactive_found or unknown_oov_found:
        diag["schema_error"] = "DISALLOWED_ATOM_OUTSIDE_13_ACTIVE"
        return tuple(built_nodes), "REJECT", diag

    return tuple(built_nodes), "ACCEPT", diag


def ast_json_from_inventory(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    """Build canonical faithful JSON AST dict from a compiled dev_15 item inventory."""
    nodes = [
        {
            "node_id": f"n{idx + 1}",
            "atoms": [b["atom"]],
            "rules": [],
            "scientific": True,
            "evidence": b["text"],
        }
        for idx, b in enumerate(inventory)
    ]
    return {"nodes": nodes}


def load_split_items(split: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["items"]
    if not isinstance(items, list) or not items:
        raise ValueError(f"Empty or invalid items in {path}")
    return items


def _has_balanced_parens(text: str) -> bool:
    pairs = {"(": ")", "[": "]"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack.pop() != ch:
                return False
    return not stack


def load_dev15_few_shots() -> list[dict[str, Any]]:
    """Load 3 gold-calibrated, verified few-shot exemplars exclusively from dev_15.json."""
    dev_items = load_split_items("dev_15")
    by_id = {item["item_id"]: item for item in dev_items}
    exemplars: list[dict[str, Any]] = []
    for ex_id in DEV_EXEMPLAR_IDS:
        if ex_id not in by_id:
            raise KeyError(f"Missing required dev_15 exemplar {ex_id!r}")
        if ex_id not in CALIBRATED_DEV_EXEMPLAR_ASTS:
            raise KeyError(f"Missing calibrated AST for dev_15 exemplar {ex_id!r}")
        item = by_id[ex_id]
        ast_obj = CALIBRATED_DEV_EXEMPLAR_ASTS[ex_id]
        for node_entry in ast_obj["nodes"]:
            ev = str(node_entry.get("evidence", ""))
            assert _has_balanced_parens(ev), f"Unbalanced parens in exemplar {ex_id}: {ev!r}"
            if any(atom in ("HAS_AGENT", "HAS_THEME") for atom in node_entry.get("atoms", [])):
                assert (
                    ev.strip().lower() not in DISALLOWED_EXEMPLAR_EVIDENCE_SPANS
                ), f"Disallowed discourse/stopword arg span in {ex_id}: {ev!r}"
        ast_text = json.dumps(ast_obj, ensure_ascii=True)
        parsed = json.loads(ast_text)
        nodes, schema_dec, _ = validate_and_build_ast(parsed)
        assert schema_dec == "ACCEPT" and nodes is not None
        inv = compile_inventory_v2(item["text"], None)
        v2_res = verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True)
        assert v2_res.decision == ACCEPT, f"dev_15 exemplar {ex_id} failed v2: {v2_res}"
        exemplars.append(
            {
                "item_id": item["item_id"],
                "text": item["text"],
                "ast_obj": ast_obj,
                "ast_json": ast_text,
            }
        )
    return exemplars


def build_extraction_messages(
    sentence: str,
    exemplars: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build information-equivalent extraction chat messages using dev_15 few-shots."""
    system_prompt = (
        "Scientific predicate-mapping extractor (13 active single-sentence atoms).\n"
        f"{ATOM_SPEC_TEXT}\n\n"
        'Output ONLY raw ASCII JSON: {"nodes": [{"node_id": "n1", "atoms": ["ATOM"], "rules": [], "scientific": true, "evidence": "span"}]}\n'
        "Rules:\n"
        "- DEFAULT FACT: Always emit a FACT node for asserted events unless NEG, COUNTERFACT, PROBABLE, or POSSIBLE applies (e.g. 'X reduces Y' -> INHIBITS, HAS_AGENT, HAS_THEME, FACT).\n"
        "- MICRO-PATTERNS: 'Study suggests X may reduce Y' -> INHIBITS, HAS_AGENT, HAS_THEME, POSSIBLE; "
        "'Possibility of effects' -> AFFECTS, POSSIBLE; 'If untreated, X causes Y' -> CAUSES, HAS_AGENT, HAS_THEME, CONDITIONAL; "
        "'X would have reduced Y' -> INHIBITS, COUNTERFACT.\n"
        "- NO INVENTED ATOMS: Never abuse CONDITIONAL for PPs ('in higher doses', 'in patients'); never default to AFFECTS or invent CAUSES.\n"
        "- ONE ATOM PER NODE: Put 1 atom per node; repeat occurrences at distinct spans get separate nodes."
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for ex in exemplars:
        messages.append(
            {
                "role": "user",
                "content": f"Sentence: {ex['text']}\nExtract the AST JSON.",
            }
        )
        messages.append({"role": "assistant", "content": ex["ast_json"]})
    messages.append(
        {
            "role": "user",
            "content": f"Sentence: {sentence}\nExtract the AST JSON.",
        }
    )
    return messages


def build_judge_exemplars(exemplars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build strictly 1:1 balanced (3 ACCEPT : 3 REJECT) dev_15 judge exemplars.

    Positive exemplars cover:
    1) Default FACT rule + no PP CONDITIONAL (HealthFC/f2d18a098126)
    2) Explicit PROBABLE/POSSIBLE modality replacing default FACT (NLI4CT-P/6a5f6000ab7c)
    3) Multi-node positive AST across multiple predicates + default FACT (CliniFact/a049c6528731)
    Negative exemplars cover Omission, Extra-Atom + Role-Swap, and Collapse.
    """
    by_id = {ex["item_id"]: ex for ex in exemplars}
    ex_neg = by_id.get("HealthFC/0b548207d483", exemplars[min(1, len(exemplars) - 1)])
    ex_stim = by_id.get("HealthFC/f2d18a098126", exemplars[-1])
    ex_prob = by_id.get("NLI4CT-P/6a5f6000ab7c", exemplars[-1])
    ex_multi = by_id.get("CliniFact/a049c6528731", exemplars[min(2, len(exemplars) - 1)])

    omit_neg_bad = {
        "nodes": [
            {
                "node_id": "n1",
                "atoms": ["AFFECTS"],
                "rules": [],
                "scientific": True,
                "evidence": "effect",
            }
        ]
    }
    swap_extra_bad = {
        "nodes": [
            {"node_id": "n1", "atoms": ["STIMULATES"], "rules": [], "scientific": True, "evidence": "increases"},
            {"node_id": "n2", "atoms": ["HAS_AGENT"], "rules": [], "scientific": True, "evidence": "this risk"},
            {"node_id": "n3", "atoms": ["HAS_THEME"], "rules": [], "scientific": True, "evidence": "it"},
            {"node_id": "n4", "atoms": ["FACT"], "rules": [], "scientific": True, "evidence": "increases"},
            {"node_id": "n5", "atoms": ["CONDITIONAL"], "rules": [], "scientific": True, "evidence": "In higher doses"},
        ]
    }
    collapsed_bad = {
        "nodes": [
            {
                "node_id": "n1",
                "atoms": ["AFFECTS", "NEG"],
                "rules": [],
                "scientific": True,
                "evidence": "effect cannot",
            }
        ]
    }
    return [
        {
            "item_id": ex_stim["item_id"],
            "text": ex_stim["text"],
            "candidate_ast": ex_stim["ast_obj"],
            "candidate_ast_json": ex_stim["ast_json"],
            "decision": "ACCEPT",
            "defects": [],
            "reason": (
                "n1=STIMULATES('increases'), n2=HAS_AGENT('it'), n3=HAS_THEME('this risk'), "
                "and default n4=FACT('increases') match with 1 atom/node and no PP CONDITIONAL."
            ),
            "expected_v2_decision": ACCEPT,
        },
        {
            "item_id": ex_neg["item_id"],
            "text": ex_neg["text"],
            "candidate_ast": omit_neg_bad,
            "candidate_ast_json": json.dumps(omit_neg_bad, ensure_ascii=True),
            "decision": "REJECT",
            "defects": ["Omission"],
            "reason": "n1=AFFECTS('effect') has 1 atom (no Collapse), but NEG ('cannot') is omitted.",
            "expected_v2_decision": "FAIL-OMISSION",
        },
        {
            "item_id": ex_prob["item_id"],
            "text": ex_prob["text"],
            "candidate_ast": ex_prob["ast_obj"],
            "candidate_ast_json": ex_prob["ast_json"],
            "decision": "ACCEPT",
            "defects": [],
            "reason": (
                "n1=TREATS('treatments'), n2=HAS_AGENT('trastuzumab'), n3=HAS_THEME('Patients'), "
                "and n4=PROBABLE('must') match with 1 atom/node; explicit PROBABLE/POSSIBLE modality legitimately replaces default FACT."
            ),
            "expected_v2_decision": ACCEPT,
        },
        {
            "item_id": ex_stim["item_id"],
            "text": ex_stim["text"],
            "candidate_ast": swap_extra_bad,
            "candidate_ast_json": json.dumps(swap_extra_bad, ensure_ascii=True),
            "decision": "REJECT",
            "defects": ["Extra-Atom", "Role-Swap"],
            "reason": "n2/n3 swap HAS_AGENT ('this risk') and HAS_THEME ('it'); n5 adds unsupported CONDITIONAL ('In higher doses').",
            "expected_v2_decision": "FAIL-EXTRA",
        },
        {
            "item_id": ex_multi["item_id"],
            "text": ex_multi["text"],
            "candidate_ast": ex_multi["ast_obj"],
            "candidate_ast_json": ex_multi["ast_json"],
            "decision": "ACCEPT",
            "defects": [],
            "reason": (
                "n1..n3 map CAUSES('caused') and n4..n6 map INHIBITS('prevent') with default n7=FACT('caused') "
                "across 7 separate 1-atom nodes; multi-node positive ASTs with distinct predicates are valid (not Collapse or Ambiguous)."
            ),
            "expected_v2_decision": ACCEPT,
        },
        {
            "item_id": ex_neg["item_id"],
            "text": ex_neg["text"],
            "candidate_ast": collapsed_bad,
            "candidate_ast_json": json.dumps(collapsed_bad, ensure_ascii=True),
            "decision": "REJECT",
            "defects": ["Collapse"],
            "reason": "n1 merges AFFECTS and NEG in one node (len(atoms)==2 >= 2).",
            "expected_v2_decision": "FAIL-COLLAPSE",
        },
    ]


def build_judge_messages(
    sentence: str,
    candidate_ast: dict[str, Any],
    exemplars: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build identical information-equivalent judge prompt for Self-Check & Cross-Model Judge."""
    system_prompt = (
        "Strict structural-mapping judge verifying candidate AST JSON under the 13 active atoms.\n"
        f"{ATOM_SPEC_TEXT}\n\n"
        f"{ERROR_DEFINITIONS_TEXT}\n\n"
        "Checks: (1) Collapse ONLY IF any node has len(node['atoms']) >= 2; if all len==1, NEVER report Collapse. "
        "(2) Default FACT is VALID and REQUIRED unless NEG/POSSIBLE/PROBABLE/COUNTERFACT applies; explicit POSSIBLE/PROBABLE cues legitimately replace FACT; separate 1-atom nodes across multiple predicates are VALID; verify no PP CONDITIONAL. "
        "(3) Verify event atoms and HAS_AGENT/HAS_THEME roles. "
        "(4) In 'reason', cite exact node_ids, atoms, and sentence spans; no boilerplate.\n"
        'Output raw ASCII JSON ONLY: {"decision": "ACCEPT" or "REJECT", "defects": [...], "reason": "node-and-span reason"}'
    )
    judge_exemplars = build_judge_exemplars(exemplars)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for jex in judge_exemplars:
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Sentence: {jex['text']}\n"
                    f"Candidate AST: {jex['candidate_ast_json']}\n"
                    "Judge faithfulness."
                ),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "decision": jex["decision"],
                        "defects": jex["defects"],
                        "reason": jex["reason"],
                    },
                    ensure_ascii=True,
                ),
            }
        )
    messages.append(
        {
            "role": "user",
            "content": (
                f"Sentence: {sentence}\n"
                f"Candidate AST: {json.dumps(candidate_ast, ensure_ascii=True)}\n"
                "Judge faithfulness."
            ),
        }
    )
    return messages


def parse_judge_output(raw_text: str) -> dict[str, Any]:
    """Parse judge raw output strictly (depth-tracked <think>, retries=0)."""
    parsed, err_code, _ = parse_strict_json_object(raw_text)
    if parsed is None:
        return {
            "decision": "REJECT",
            "defects": [],
            "reason": err_code or "FAIL-JSON-PARSE",
            "parse_ok": False,
            "parse_error": err_code or "FAIL-JSON-PARSE",
            "formatted": f"REJECT ({err_code or 'FAIL-JSON-PARSE'})",
        }

    decision_raw = parsed.get("decision")
    if not isinstance(decision_raw, str) or decision_raw.strip().upper() not in (
        "ACCEPT",
        "REJECT",
    ):
        return {
            "decision": "REJECT",
            "defects": [],
            "reason": "FAIL-JUDGE-SCHEMA",
            "parse_ok": False,
            "parse_error": "FAIL-JUDGE-SCHEMA",
            "formatted": "REJECT (FAIL-JUDGE-SCHEMA)",
        }

    decision = decision_raw.strip().upper()
    raw_defects = parsed.get("defects", [])
    defects = (
        [str(d).strip() for d in raw_defects if str(d).strip()]
        if isinstance(raw_defects, list)
        else []
    )
    reason = str(parsed.get("reason", "")).strip()
    if decision == "ACCEPT":
        formatted = "ACCEPT"
    elif defects:
        formatted = f"REJECT ({', '.join(defects)})"
    elif reason:
        formatted = f"REJECT ({reason[:80]})"
    else:
        formatted = "REJECT"
    return {
        "decision": decision,
        "defects": defects,
        "reason": reason,
        "parse_ok": True,
        "parse_error": None,
        "formatted": formatted,
    }


def extract_binary_decision(verdict_str: str) -> str:
    """Normalize arm verdict string to 'ACCEPT', 'REJECT', or 'N/A_SINGLE_MODEL'."""
    s = verdict_str.strip()
    if s == "N/A_SINGLE_MODEL":
        return "N/A_SINGLE_MODEL"
    if s == "ACCEPT" or s.startswith("ACCEPT "):
        return "ACCEPT"
    return "REJECT"


def compute_majority_vote(schema_only: str, self_check: str, cross_judge: str) -> str:
    """Deterministic 2/3 majority vote over {schema_only, self_check, cross_judge}."""
    if cross_judge.strip() == "N/A_SINGLE_MODEL":
        return "N/A_SINGLE_MODEL"
    votes = (
        extract_binary_decision(schema_only),
        extract_binary_decision(self_check),
        extract_binary_decision(cross_judge),
    )
    rejects = sum(1 for v in votes if v != "ACCEPT")
    return "REJECT" if rejects >= 2 else "ACCEPT"


def compute_both_accept_2of2(self_check: str, cross_judge: str) -> str:
    """Sensitivity metric: ACCEPT iff both LLM judges ACCEPT (or N/A_SINGLE_MODEL)."""
    if cross_judge.strip() == "N/A_SINGLE_MODEL":
        return "N/A_SINGLE_MODEL"
    if (
        extract_binary_decision(self_check) == "ACCEPT"
        and extract_binary_decision(cross_judge) == "ACCEPT"
    ):
        return "ACCEPT"
    return "REJECT"


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _conservative_token_estimate(messages: list[dict[str, str]]) -> int:
    total_chars = sum(len(m["role"]) + len(m["content"]) + 12 for m in messages)
    return math.ceil(total_chars / 3.0)


def run_dry_run_scan(
    split: str,
    *,
    smoke_n: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """0-compute prompt, zero-leakage, inactive-atom, and length scan."""
    items = load_split_items(split)
    if smoke_n is not None:
        items = items[:smoke_n]
    exemplars = load_dev15_few_shots()

    ex_ids = {ex["item_id"] for ex in exemplars}
    ex_texts = {_norm_text(ex["text"]) for ex in exemplars}
    item_ids = {it["item_id"] for it in items}
    item_texts = {_norm_text(it["text"]) for it in items}

    id_overlap = sorted(item_ids & ex_ids)
    text_overlap_count = len(item_texts & ex_texts)

    if split != "dev_15" and (id_overlap or text_overlap_count > 0):
        raise AssertionError(
            f"Leakage detected between {split} and dev_15 exemplars: "
            f"id_overlap={id_overlap}, text_overlap={text_overlap_count}"
        )

    inactive_in_fewshot_asts = 0
    for ex in exemplars:
        _, s_dec, ex_diag = validate_and_build_ast(ex["ast_obj"])
        if s_dec != "ACCEPT" or ex_diag["inactive_atoms"]:
            inactive_in_fewshot_asts += 1
    inactive_in_inventories = 0
    ext_char_lens: list[int] = []
    ext_tok_ests: list[int] = []
    judge_char_lens: list[int] = []
    judge_tok_ests: list[int] = []

    for item in items:
        inv = compile_inventory_v2(item["text"], None)
        if any(b.atom in INACTIVE_SINGLE_SENTENCE_ATOMS for b in inv):
            inactive_in_inventories += 1

        ext_msgs = build_extraction_messages(item["text"], exemplars)
        ext_chars = sum(len(m["content"]) for m in ext_msgs)
        ext_toks = _conservative_token_estimate(ext_msgs)
        ext_char_lens.append(ext_chars)
        ext_tok_ests.append(ext_toks)

        # Check judge prompt against canonical v2 AST size
        sample_ast = {
            "nodes": [
                {
                    "node_id": f"n{idx + 1}",
                    "atoms": [b.atom],
                    "rules": [],
                    "scientific": True,
                    "evidence": b.text,
                }
                for idx, b in enumerate(inv)
            ]
        }
        judge_msgs = build_judge_messages(item["text"], sample_ast, exemplars)
        judge_chars = sum(len(m["content"]) for m in judge_msgs)
        judge_toks = _conservative_token_estimate(judge_msgs)
        judge_char_lens.append(judge_chars)
        judge_tok_ests.append(judge_toks)

        # Prompt lengths verified against MAX_SEQ_LEN below

    max_ext_tok = max(ext_tok_ests)
    max_judge_tok = max(judge_tok_ests)
    if max_ext_tok > MAX_SEQ_LEN or max_judge_tok > MAX_SEQ_LEN:
        raise AssertionError(
            f"Prompt exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}: "
            f"ext={max_ext_tok}, judge={max_judge_tok}"
        )

    scan_report = {
        "mode": "dry_run_scan_only",
        "split": split,
        "n_items": len(items),
        "n_few_shot_exemplars": len(exemplars),
        "few_shot_ids": [ex["item_id"] for ex in exemplars],
        "id_overlap_with_dev15_exemplars": len(id_overlap),
        "text_overlap_with_dev15_exemplars": text_overlap_count,
        "inactive_atoms_in_inventories": inactive_in_inventories,
        "inactive_atoms_in_fewshot_asts": inactive_in_fewshot_asts,
        "max_seq_len": MAX_SEQ_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "extraction_prompt_chars_max": max(ext_char_lens),
        "extraction_prompt_tokens_est_max": max_ext_tok,
        "judge_prompt_chars_max": max(judge_char_lens),
        "judge_prompt_tokens_est_max": max_judge_tok,
        "all_within_max_seq_len": True,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(output_dir / f"dry_run_scan_{split}.json", scan_report)
    return scan_report


# ---------------------------------------------------------------------------
# Atomic File & Checkpoint Helpers (--resume idempotency)
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(
        path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    )


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    _atomic_write_text(path, payload)


def _append_jsonl_line(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_checkpoint_jsonl(
    path: Path,
    key_fields: tuple[str, ...],
) -> dict[tuple[str, ...], dict[str, Any]]:
    """Load valid JSONL rows keyed by `key_fields`; safely ignores partial last line if interrupted."""
    records: dict[tuple[str, ...], dict[str, Any]] = {}
    if not path.is_file():
        return records
    lines = path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                continue  # partial write from sudden preemption
            raise
        if isinstance(obj, dict) and all(k in obj for k in key_fields):
            key = tuple(str(obj[k]) for k in key_fields)
            records[key] = obj
    return records


# ---------------------------------------------------------------------------
# Mock & GPU Inference Backends
# ---------------------------------------------------------------------------


class InferenceBackend:
    """Abstract interface for sequential single-model generation."""

    def load_model(self, model_name: str) -> dict[str, Any]:
        raise NotImplementedError

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        *,
        item_id: str,
        stage: str,
        candidate_ast: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def unload_model(self, model_name: str) -> dict[str, Any]:
        raise NotImplementedError


class CpuMockBackend(InferenceBackend):
    """Deterministic CPU mock backend exercising <think> nesting, faults, & judge arms."""

    def __init__(self, *, seed: int = SEED) -> None:
        self.seed = seed
        self._loaded: str | None = None

    def load_model(self, model_name: str) -> dict[str, Any]:
        assert self._loaded is None, "Sequential loading violated: previous model still loaded"
        self._loaded = model_name
        est_gb = estimate_model_vram_gb(model_name)["estimated_vram_gb"]
        mock_vram_gb = 24.0 if est_gb <= VRAM_UTIL_CAP * 24.0 else 80.0
        return check_vram_budget(model_name, total_vram_gb=mock_vram_gb)

    def unload_model(self, model_name: str) -> dict[str, Any]:
        self._loaded = None
        return {"peak_vram_gb": estimate_model_vram_gb(model_name)["estimated_vram_gb"]}

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        *,
        item_id: str,
        stage: str,
        candidate_ast: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self._loaded == model_name
        digest = hashlib.sha256(
            f"{self.seed}:{model_name}:{stage}:{item_id}".encode("utf-8")
        ).hexdigest()
        bucket = int(digest[:4], 16) % 10

        user_prompt = messages[-1]["content"]
        if stage == "extract":
            # Extract sentence text from "Sentence: ...\nExtract the AST JSON."
            sent = user_prompt.split("Sentence: ", 1)[1].rsplit("\nExtract", 1)[0]
            inv = compile_inventory_v2(sent, None)
            nodes_list = [
                {
                    "node_id": f"n{i + 1}",
                    "atoms": [b.atom],
                    "rules": [],
                    "scientific": True,
                    "evidence": b.text,
                }
                for i, b in enumerate(inv)
            ]
            # Inject controlled realistic errors on ~20% of items (bucket 0 = collapse, bucket 1 = omission)
            if bucket == 0 and len(nodes_list) >= 2:
                # Collapse first two distinct boundaries into one node
                merged_atoms = sorted({nodes_list[0]["atoms"][0], nodes_list[1]["atoms"][0]})
                nodes_list = [
                    {
                        "node_id": "n_collapsed",
                        "atoms": merged_atoms,
                        "rules": [],
                        "scientific": True,
                    }
                ] + nodes_list[2:]
            elif bucket == 1 and len(nodes_list) >= 2:
                # Omit last non-event boundary (or last boundary)
                drop_idx = next(
                    (i for i, b in enumerate(inv) if b.cls != "event"),
                    len(nodes_list) - 1,
                )
                nodes_list = [n for i, n in enumerate(nodes_list) if i != drop_idx]

            json_str = json.dumps({"nodes": nodes_list}, ensure_ascii=True)
            # Exercise nested <think>...</think> stripping on bucket % 2 == 0
            if bucket in (2, 4, 6):
                raw_output = (
                    "<think>Analyzing predicate boundaries... "
                    "<think>Checking 13 active atoms.</think> Ready.</think>\n"
                    + json_str
                )
            else:
                raw_output = json_str
            tokens = max(24, len(raw_output) // 4)
            return {
                "raw_output": raw_output,
                "tokens": tokens,
                "truncated": False,
                "input_truncated": False,
                "input_tokens": _conservative_token_estimate(messages),
                "latency_ms": round(12.0 + (bucket * 0.5), 2),
            }

        # Judge stages: self_check or cross_judge
        assert candidate_ast is not None
        sent = user_prompt.split("Sentence: ", 1)[1].split("\nCandidate AST:", 1)[0]
        inv = compile_inventory_v2(sent, None)
        # Reconstruct AST to know true contract defects
        nodes, _, _ = validate_and_build_ast(candidate_ast)
        v2_res = (
            verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True)
            if nodes is not None
            else None
        )
        is_contract_valid = v2_res is not None and v2_res.decision == ACCEPT

        # Realistic Self-Check blind spot: misses ~50% of collapses in mock, Cross-Judge catches more
        if stage == "self_check" and not is_contract_valid:
            if v2_res is not None and "FAIL-COLLAPSE" in v2_res.failures and bucket % 2 == 0:
                payload = {
                    "decision": "ACCEPT",
                    "defects": [],
                    "reason": "Mock self-check missed same-node collapse.",
                }
            else:
                payload = {
                    "decision": "REJECT",
                    "defects": ["Collapse" if v2_res and "FAIL-COLLAPSE" in v2_res.failures else "Omission"],
                    "reason": "Detected structural mapping defect.",
                }
        elif not is_contract_valid:
            payload = {
                "decision": "REJECT",
                "defects": ["Collapse" if v2_res and "FAIL-COLLAPSE" in v2_res.failures else "Omission"],
                "reason": "Cross-judge detected structural mapping defect.",
            }
        else:
            payload = {
                "decision": "ACCEPT",
                "defects": [],
                "reason": "All 13-atom boundaries appear faithfully represented.",
            }
        raw_output = json.dumps(payload, ensure_ascii=True)
        return {
            "raw_output": raw_output,
            "tokens": max(16, len(raw_output) // 4),
            "truncated": False,
            "input_truncated": False,
            "input_tokens": _conservative_token_estimate(messages),
            "latency_ms": round(9.0 + (bucket * 0.3), 2),
        }


def _is_image_text_to_text_config(cfg: Any, spec: ModelSpec) -> bool:
    """Detect Qwen3_5ForConditionalGeneration / multimodal conditional-gen models."""
    if cfg is not None:
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        model_type = str(getattr(cfg, "model_type", "") or "").lower()
        if any(
            "ConditionalGeneration" in a
            and ("Qwen3_5" in a or "Qwen3_8" in a or "Qwen3VL" in a or "Qwen2_5_VL" in a)
            for a in archs
        ):
            return True
        if model_type in {"qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_vl", "qwen2_5_vl"}:
            return True
        if archs and any(a.endswith("ForCausalLM") for a in archs):
            return False
    return bool(spec.prefer_image_text_to_text)


def _format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = DEFAULT_ENABLE_THINKING,
) -> str:
    """Format chat prompt, passing enable_thinking cleanly when supported by template."""
    supports_enable_thinking = False
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        params = sig.parameters
        supports_enable_thinking = (
            "enable_thinking" in params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
    except (TypeError, ValueError):
        supports_enable_thinking = False

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if supports_enable_thinking:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


class HfGpuBackend(InferenceBackend):
    """Real Colab L4/A100/H100 bfloat16 sequential HuggingFace inference backend."""

    def __init__(
        self,
        *,
        seed: int = SEED,
        hf_revisions: dict[str, str] | None = None,
        enable_thinking: bool = DEFAULT_ENABLE_THINKING,
    ) -> None:
        self.seed = seed
        self.token = resolve_hf_token()
        self.hf_revisions: dict[str, str] = dict(hf_revisions or {})
        self.enable_thinking = bool(enable_thinking)
        self._model: Any = None
        self._tokenizer: Any = None
        self._eos_ids: list[int] = []
        self._loaded_name: str | None = None

    def load_model(self, model_name: str) -> dict[str, Any]:
        import torch
        import transformers

        AutoConfig = getattr(transformers, "AutoConfig", None)
        AutoModelForCausalLM = getattr(transformers, "AutoModelForCausalLM", None)
        AutoModelForImageTextToText = getattr(
            transformers, "AutoModelForImageTextToText", None
        )
        AutoTokenizer = getattr(transformers, "AutoTokenizer", None)

        if not torch.cuda.is_available():
            raise RuntimeError("HOLD: CUDA GPU is required for real HF GPU inference.")
        if self._loaded_name is not None:
            raise RuntimeError("Sequential loading error: unload active model first.")
        if AutoTokenizer is None:
            raise RuntimeError("HOLD: transformers.AutoTokenizer is required.")

        props = torch.cuda.get_device_properties(0)
        total_vram_gb = props.total_memory / 1e9
        vram_info = check_vram_budget(model_name, total_vram_gb)

        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.cuda.reset_peak_memory_stats(0)

        spec = MODEL_SPECS[model_name]
        revision = self.hf_revisions.get(model_name)
        if not revision:
            revision = preflight_hf_gated_access([model_name])[model_name]
            self.hf_revisions[model_name] = revision
        tokenizer = AutoTokenizer.from_pretrained(
            spec.hf_id, revision=revision, token=self.token
        )
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        first_eos = raw_eos[0] if isinstance(raw_eos, (list, tuple)) and raw_eos else raw_eos
        if getattr(tokenizer, "pad_token_id", None) is None and isinstance(first_eos, int):
            tokenizer.pad_token_id = first_eos

        stop_id = tokenizer.convert_tokens_to_ids(spec.stop_token)
        eos_candidates: list[Any] = (
            list(raw_eos) if isinstance(raw_eos, (list, tuple)) else [raw_eos]
        )
        eos_candidates.append(stop_id)
        eos_ids: list[int] = []
        for eid in eos_candidates:
            if isinstance(eid, int) and eid >= 0 and eid not in eos_ids:
                eos_ids.append(eid)
        if not eos_ids:
            raise RuntimeError(f"HOLD: No valid eos_token_id resolved for {spec.hf_id}")

        cfg: Any = None
        if AutoConfig is not None:
            try:
                cfg = AutoConfig.from_pretrained(
                    spec.hf_id, revision=revision, token=self.token
                )
            except Exception as exc:
                if spec.prefer_image_text_to_text:
                    tf_ver = getattr(transformers, "__version__", "unknown")
                    raise RuntimeError(
                        f"HOLD: Failed to load AutoConfig for {spec.hf_id} on transformers=={tf_ver}: {exc}. "
                        "Upgrade transformers to a version supporting Qwen3_5ForConditionalGeneration."
                    ) from exc
                raise

        if _is_image_text_to_text_config(cfg, spec):
            if AutoModelForImageTextToText is None:
                tf_ver = getattr(transformers, "__version__", "unknown")
                raise RuntimeError(
                    f"HOLD: AutoModelForImageTextToText is unavailable in transformers=={tf_ver} "
                    f"(required for {spec.hf_id} / Qwen3_5ForConditionalGeneration). "
                    "Upgrade transformers before running this model."
                )
            model_loader = AutoModelForImageTextToText
        else:
            if AutoModelForCausalLM is None:
                raise RuntimeError("HOLD: transformers.AutoModelForCausalLM is unavailable.")
            model_loader = AutoModelForCausalLM

        model = model_loader.from_pretrained(
            spec.hf_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map="auto",
            token=self.token,
        )
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._eos_ids = eos_ids
        self._loaded_name = model_name
        return {**vram_info, "eos_token_ids": eos_ids, "loader": model_loader.__name__}

    def _decode_generated_ids(self, gen_ids: Any, *, prompt_text: str = "") -> str:
        """Decode generated tokens preserving <think>/</think> for strict depth checking."""
        raw_output = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
        special_tokens = set(getattr(self._tokenizer, "all_special_tokens", []) or [])
        if self._loaded_name in MODEL_SPECS:
            special_tokens.add(MODEL_SPECS[self._loaded_name].stop_token)
        special_tokens -= {"<think>", "</think>", "\uff1cthink\uff1e", "\uff1c\uff0fthink\uff1e"}
        for tok in sorted((t for t in special_tokens if isinstance(t, str) and t), key=len, reverse=True):
            raw_output = raw_output.replace(tok, "")
        if re.search(r"<think>\s*$", prompt_text) and not re.match(r"^\s*<think>", raw_output):
            raw_output = "<think>\n" + raw_output
        return raw_output

    def generate(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        *,
        item_id: str,
        stage: str,
        candidate_ast: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        assert self._loaded_name == model_name
        assert self._model is not None and self._tokenizer is not None

        prompt_text = _format_chat_prompt(
            self._tokenizer, messages, enable_thinking=self.enable_thinking
        )
        untruncated = self._tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=False,
        )
        raw_input_len = int(untruncated["input_ids"].shape[1])
        input_truncated = raw_input_len > MAX_SEQ_LEN
        if input_truncated:
            encoded = {
                k: v[:, :MAX_SEQ_LEN].to(self._model.device)
                for k, v in untruncated.items()
            }
        else:
            encoded = {k: v.to(self._model.device) for k, v in untruncated.items()}
        input_len = int(encoded["input_ids"].shape[1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self._model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                eos_token_id=self._eos_ids,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out[0][input_len:]
        gen_tokens = int(gen_ids.shape[0])
        output_truncated = gen_tokens >= MAX_NEW_TOKENS and int(gen_ids[-1]) not in self._eos_ids
        raw_output = self._decode_generated_ids(gen_ids, prompt_text=prompt_text)
        return {
            "raw_output": raw_output,
            "tokens": gen_tokens,
            "truncated": bool(output_truncated or input_truncated),
            "input_truncated": bool(input_truncated),
            "input_tokens": raw_input_len,
            "latency_ms": round(latency_ms, 2),
        }

    def unload_model(self, model_name: str) -> dict[str, Any]:
        import torch

        peak_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
        total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        self._eos_ids = []
        self._loaded_name = None
        gc.collect()
        torch.cuda.empty_cache()
        if peak_gb > VRAM_UTIL_CAP * total_gb:
            raise RuntimeError(
                f"HOLD: Measured peak VRAM {peak_gb} GB exceeded 0.88 * {total_gb} GB for {model_name}"
            )
        return {"peak_vram_gb": peak_gb, "gpu_total_vram_gb": total_gb}


# ---------------------------------------------------------------------------
# Controlled Contract Stress Tests & Summary Diagnostics (§7.2 Lights 1..4)
# ---------------------------------------------------------------------------


def run_controlled_contract_stress_tests(
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run all 7 CONSTRUCTIONS_V2 (faithful + 3 single + 3 mixed) on split inventories."""
    results: dict[str, dict[str, Any]] = {}
    for name in fc_v2.CONSTRUCTIONS_V2:
        expected = fc_v2.CONSTRUCTIONS_V2[name][1]
        applicable = 0
        na_precondition = 0
        v1_correct = 0
        v2_correct = 0
        v1_codes: Counter[str] = Counter()
        v2_codes: Counter[str] = Counter()

        for item in items:
            inv = compile_inventory_v2(item["text"], None)
            nodes, status = fc_v2.build_construction_v2(name, inv)
            if nodes is None:
                na_precondition += 1
                v2_codes[status] += 1
                continue
            applicable += 1
            d1 = decide_mapping_v1(inv, None, nodes)
            d2 = verify_mapping_v2(inv, None, nodes, strict_closed_vocab=True).decision
            v1_codes[d1] += 1
            v2_codes[d2] += 1
            pred1 = "ACCEPT" if d1 == ACCEPT else "REJECT"
            pred2 = "ACCEPT" if d2 == ACCEPT else "REJECT"
            if pred1 == expected:
                v1_correct += 1
            if pred2 == expected:
                v2_correct += 1

        results[name] = {
            "expected": expected,
            "total_items": len(items),
            "applicable": applicable,
            "na_precondition": na_precondition,
            "v1_correct": v1_correct,
            "v2_correct": v2_correct,
            "v1_rate": round(v1_correct / applicable, 4) if applicable else None,
            "v2_rate": round(v2_correct / applicable, 4) if applicable else None,
            "v1_codes": dict(sorted(v1_codes.items())),
            "v2_codes": dict(sorted(v2_codes.items())),
        }
    return results


def export_long_table_6arms(
    per_item_records: list[dict[str, Any]],
    *,
    gold_truth_by_key: dict[tuple[str, str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Expand 16-field per-(item_id, model) records to 6-arm long table ([NB-3])."""
    long_rows: list[dict[str, Any]] = []
    for rec in per_item_records:
        verdicts = {
            "v2": extract_binary_decision(rec["verifier_v2"]),
            "v1": extract_binary_decision(rec["verifier_v1"]),
            "schema_only": extract_binary_decision(rec["schema_only"]),
            "self_check": extract_binary_decision(rec["self_check"]),
            "cross_judge": extract_binary_decision(rec["cross_judge"]),
            "majority_vote": compute_majority_vote(
                rec["schema_only"], rec["self_check"], rec["cross_judge"]
            ),
        }
        gold_faithful: bool | None = None
        if gold_truth_by_key is not None:
            key = (rec["item_id"], rec["model"])
            if key not in gold_truth_by_key:
                raise KeyError(f"Missing gold truth for {key}")
            gold_faithful = gold_truth_by_key[key]

        for arm in ARMS:
            row = {k: rec[k] for k in RECORD_KEYS_16}
            row["arm"] = arm
            if gold_faithful is None or verdicts[arm] == "N/A_SINGLE_MODEL":
                row["correct"] = None
            else:
                pred_accept = verdicts[arm] == "ACCEPT"
                row["correct"] = bool(pred_accept == gold_faithful)
            assert tuple(row.keys()) == RECORD_KEYS_16
            long_rows.append(row)
    return long_rows


def build_summary_diagnostics(
    *,
    split: str,
    mode: str,
    models: list[str],
    items: list[dict[str, Any]],
    per_item_records: list[dict[str, Any]],
    ext_ckpts: dict[tuple[str, str], dict[str, Any]],
    self_ckpts: dict[tuple[str, str], dict[str, Any]],
    cross_ckpts: dict[tuple[str, str], dict[str, Any]],
    vram_logs: dict[str, Any],
    probe_time_ms: float,
    input_fingerprint: str,
    run_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build summary_diagnostics.json covering §7.2 Lights 1..4."""
    total_records = len(per_item_records)
    dynamic_has_repeat_by_id: dict[str, bool] = {}
    for it in items:
        inv_v2 = compile_inventory_v2(it["text"], None)
        atom_counts = Counter(b.atom for b in inv_v2)
        dynamic_has_repeat_by_id[it["item_id"]] = any(cnt >= 2 for cnt in atom_counts.values())

    # Light 1: JSON parse & structural AST failure rates
    ext_json_parse_fails = sum(1 for r in per_item_records if r["parsed_answer"] is None)
    ext_schema_ast_fails = sum(
        1
        for r in per_item_records
        if r["parsed_answer"] is not None and r["verifier_v2"] == "FAIL-SCHEMA-AST"
    )
    ext_parse_fails = ext_json_parse_fails + ext_schema_ast_fails
    unclosed_think_fails = sum(
        1 for r in per_item_records if r["verifier_v2"] == "FAIL-THINK-UNCLOSED"
    )
    self_parse_fails = sum(
        1
        for r in per_item_records
        if (r["item_id"], r["model"]) in self_ckpts
        and not self_ckpts[(r["item_id"], r["model"])].get("parse_ok", True)
    )
    cross_parse_fails = sum(
        1
        for r in per_item_records
        if (r["item_id"], r["model"]) in cross_ckpts
        and not cross_ckpts[(r["item_id"], r["model"])].get("parse_ok", True)
    )

    per_model_parse: dict[str, Any] = {}
    for m in models:
        m_recs = [r for r in per_item_records if r["model"] == m]
        n_m = len(m_recs) or 1
        m_json_fail = sum(1 for r in m_recs if r["parsed_answer"] is None)
        m_schema_fail = sum(
            1
            for r in m_recs
            if r["parsed_answer"] is not None and r["verifier_v2"] == "FAIL-SCHEMA-AST"
        )
        m_ext_fail = m_json_fail + m_schema_fail
        per_model_parse[m] = {
            "n": len(m_recs),
            "extraction_parse_failure_rate": round(m_ext_fail / n_m, 4),
            "extraction_parse_success_rate": round(1.0 - m_ext_fail / n_m, 4),
            "json_parse_failure_count": m_json_fail,
            "schema_ast_failure_count": m_schema_fail,
        }

    # Light 2: Truncation & token multiplier
    ext_trunc = sum(
        1
        for r in per_item_records
        if ext_ckpts[(r["item_id"], r["model"])].get("truncated", False)
    )
    self_trunc = sum(
        1
        for r in per_item_records
        if self_ckpts.get((r["item_id"], r["model"]), {}).get("truncated", False)
    )
    cross_trunc = sum(
        1
        for r in per_item_records
        if cross_ckpts.get((r["item_id"], r["model"]), {}).get("truncated", False)
    )
    input_trunc_count = sum(
        int(ext_ckpts[(r["item_id"], r["model"])].get("input_truncated", False))
        + int(self_ckpts.get((r["item_id"], r["model"]), {}).get("input_truncated", False))
        + int(cross_ckpts.get((r["item_id"], r["model"]), {}).get("input_truncated", False))
        for r in per_item_records
    )
    any_trunc = sum(1 for r in per_item_records if r["truncated"])
    ext_input_tokens = [
        int(ext_ckpts[(r["item_id"], r["model"])].get("input_tokens", 0))
        for r in per_item_records
    ]
    self_input_tokens = [
        int(self_ckpts.get((r["item_id"], r["model"]), {}).get("input_tokens", 0))
        for r in per_item_records
    ]
    cross_input_tokens = [
        int(cross_ckpts.get((r["item_id"], r["model"]), {}).get("input_tokens", 0))
        for r in per_item_records
    ]
    max_input_tokens = {
        "extraction": max(ext_input_tokens, default=0),
        "self_check": max(self_input_tokens, default=0),
        "cross_judge": max(cross_input_tokens, default=0),
    }
    max_input_tokens["overall"] = max(max_input_tokens.values(), default=0)
    ext_tokens = sum(
        int(ext_ckpts[(r["item_id"], r["model"])].get("tokens", 0))
        for r in per_item_records
    )
    all_tokens = sum(int(r["tokens"]) for r in per_item_records)
    total_infer_ms = sum(float(r["latency_ms"]) for r in per_item_records)
    probe_overhead_pct = (
        round(100.0 * probe_time_ms / total_infer_ms, 4) if total_infer_ms > 0 else 0.0
    )

    # Light 3: v1 vs v2 ambiguity, complexity cap, and OOV rate
    denom = total_records or 1
    v1_ambig = sum(1 for r in per_item_records if r["verifier_v1"] == FAIL_AMBIGUOUS)
    v2_ambig = sum(1 for r in per_item_records if r["verifier_v2"] == FAIL_AMBIGUOUS)
    v2_r17_ambig = sum(
        1 for r in per_item_records if r.get("verifier_v2_r17_legacy") == FAIL_AMBIGUOUS
    )
    v2_cap = sum(1 for r in per_item_records if r["verifier_v2"] == FAIL_COMPLEXITY_CAP)

    repeat_recs = [
        r for r in per_item_records if dynamic_has_repeat_by_id.get(r["item_id"], False)
    ]
    rep_denom = len(repeat_recs) or 1
    rep_v1_ambig = sum(1 for r in repeat_recs if r["verifier_v1"] == FAIL_AMBIGUOUS)
    rep_v2_ambig = sum(1 for r in repeat_recs if r["verifier_v2"] == FAIL_AMBIGUOUS)

    parsed_recs = [
        r
        for r in per_item_records
        if r["parsed_answer"] is not None and r["verifier_v2"] != "FAIL-SCHEMA-AST"
    ]
    parsed_denom = len(parsed_recs) or 1
    oov_any = 0
    inactive_any = 0
    unknown_oov_any = 0
    for r in parsed_recs:
        _, _, diag = validate_and_build_ast(r["parsed_answer"])
        if diag["has_oov_or_inactive"]:
            oov_any += 1
        if diag["inactive_atoms"]:
            inactive_any += 1
        if diag["unknown_oov_atoms"]:
            unknown_oov_any += 1

    # Light 4: Non-Holdout baseline comparison & controlled contract stress tests
    arm_accept_rates: dict[str, float | str] = {}
    arm_reject_rates: dict[str, float | str] = {}
    both_accept_2of2_rejects = 0
    both_accept_2of2_valid = 0
    v2_vs_baseline_disagree: dict[str, dict[str, int]] = {
        b: {"both_accept": 0, "both_reject": 0, "v2_reject_base_accept": 0, "v2_accept_base_reject": 0}
        for b in ("v1", "v2_r17_legacy", "schema_only", "self_check", "cross_judge", "majority_vote")
    }

    self_false_collapse = 0
    cross_false_collapse = 0
    for r in per_item_records:
        parsed_ans = r.get("parsed_answer")
        nodes_raw = parsed_ans.get("nodes", []) if isinstance(parsed_ans, dict) else []
        has_multi_atom_node = any(
            isinstance(n, dict) and isinstance(n.get("atoms"), list) and len(n["atoms"]) >= 2
            for n in nodes_raw
        )
        if not has_multi_atom_node:
            if "Collapse" in str(r.get("self_check", "")):
                self_false_collapse += 1
            if "Collapse" in str(r.get("cross_judge", "")):
                cross_false_collapse += 1
        verdicts = {
            "v2": extract_binary_decision(r["verifier_v2"]),
            "v1": extract_binary_decision(r["verifier_v1"]),
            "v2_r17_legacy": extract_binary_decision(
                r.get("verifier_v2_r17_legacy", "REJECT")
            ),
            "schema_only": extract_binary_decision(r["schema_only"]),
            "self_check": extract_binary_decision(r["self_check"]),
            "cross_judge": extract_binary_decision(r["cross_judge"]),
            "majority_vote": compute_majority_vote(
                r["schema_only"], r["self_check"], r["cross_judge"]
            ),
        }
        both_2of2 = compute_both_accept_2of2(r["self_check"], r["cross_judge"])
        if both_2of2 != "N/A_SINGLE_MODEL":
            both_accept_2of2_valid += 1
            if both_2of2 != "ACCEPT":
                both_accept_2of2_rejects += 1
        for b, bucket in v2_vs_baseline_disagree.items():
            if verdicts[b] == "N/A_SINGLE_MODEL":
                bucket["na_single_model"] = bucket.get("na_single_model", 0) + 1
                continue
            v2_ok = verdicts["v2"] == "ACCEPT"
            b_ok = verdicts[b] == "ACCEPT"
            if v2_ok and b_ok:
                bucket["both_accept"] += 1
            elif not v2_ok and not b_ok:
                bucket["both_reject"] += 1
            elif not v2_ok and b_ok:
                bucket["v2_reject_base_accept"] += 1
            else:
                bucket["v2_accept_base_reject"] += 1

    for arm in ARMS:
        arm_verdicts: list[str] = []
        for r in per_item_records:
            if arm == "v2":
                v = extract_binary_decision(r["verifier_v2"])
            elif arm == "v1":
                v = extract_binary_decision(r["verifier_v1"])
            elif arm == "majority_vote":
                v = compute_majority_vote(
                    r["schema_only"], r["self_check"], r["cross_judge"]
                )
            else:
                v = extract_binary_decision(r[arm])
            arm_verdicts.append(v)
        valid_arm = [v for v in arm_verdicts if v != "N/A_SINGLE_MODEL"]
        if per_item_records and not valid_arm:
            arm_accept_rates[arm] = "N/A_SINGLE_MODEL"
            arm_reject_rates[arm] = "N/A_SINGLE_MODEL"
        else:
            arm_denom = len(valid_arm) or 1
            acc_cnt = sum(1 for v in valid_arm if v == "ACCEPT")
            arm_accept_rates[arm] = round(acc_cnt / arm_denom, 4)
            arm_reject_rates[arm] = round(1.0 - acc_cnt / arm_denom, 4)

    v2_r17_legacy_accept_rate = round(
        sum(
            1
            for r in per_item_records
            if extract_binary_decision(r.get("verifier_v2_r17_legacy", "REJECT")) == "ACCEPT"
        )
        / denom,
        4,
    )

    judge_buckets: dict[str, dict[str, int]] = {
        m: {
            "total": 0,
            "skipped": 0,
            "accept_count": 0,
            "self_check_total": 0,
            "self_check_skipped": 0,
            "self_check_accept_count": 0,
            "cross_judge_total": 0,
            "cross_judge_skipped": 0,
            "cross_judge_accept_count": 0,
        }
        for m in models
    }

    def _record_judge_obs(jm: str, stage_prefix: str, formatted: str) -> None:
        if jm not in judge_buckets:
            judge_buckets[jm] = {
                "total": 0,
                "skipped": 0,
                "accept_count": 0,
                "self_check_total": 0,
                "self_check_skipped": 0,
                "self_check_accept_count": 0,
                "cross_judge_total": 0,
                "cross_judge_skipped": 0,
                "cross_judge_accept_count": 0,
            }
        b = judge_buckets[jm]
        is_skipped = "SKIPPED_" in formatted
        is_accept = (not is_skipped) and (extract_binary_decision(formatted) == "ACCEPT")
        b["total"] += 1
        b[f"{stage_prefix}_total"] += 1
        if is_skipped:
            b["skipped"] += 1
            b[f"{stage_prefix}_skipped"] += 1
        if is_accept:
            b["accept_count"] += 1
            b[f"{stage_prefix}_accept_count"] += 1

    for r in per_item_records:
        key = (r["item_id"], r["model"])
        self_rec = self_ckpts.get(key, {})
        self_jm = str(self_rec.get("judge_model") or r["model"])
        self_fmt = str(self_rec.get("formatted") if "formatted" in self_rec else r.get("self_check", "REJECT"))
        _record_judge_obs(self_jm, "self_check", self_fmt)

        cross_rec = cross_ckpts.get(key, {})
        cross_fmt_fallback = r.get("cross_judge", "N/A_SINGLE_MODEL")
        if cross_rec or (cross_fmt_fallback != "N/A_SINGLE_MODEL" and len(models) >= 2):
            cross_jm = cross_rec.get("judge_model") or _peer_model(r["model"], models)
            if cross_jm is not None:
                cross_fmt = str(
                    cross_rec.get("formatted") if "formatted" in cross_rec else cross_fmt_fallback
                )
                _record_judge_obs(str(cross_jm), "cross_judge", cross_fmt)

    accept_rate_by_judge_model: dict[str, dict[str, Any]] = {}
    for jm, b in judge_buckets.items():
        non_skipped = b["total"] - b["skipped"]
        sc_non_skipped = b["self_check_total"] - b["self_check_skipped"]
        cj_non_skipped = b["cross_judge_total"] - b["cross_judge_skipped"]
        accept_rate_by_judge_model[jm] = {
            "total": b["total"],
            "skipped": b["skipped"],
            "non_skipped": non_skipped,
            "accept_count": b["accept_count"],
            "overall_accept_rate": round(b["accept_count"] / b["total"], 4) if b["total"] > 0 else None,
            "non_skipped_accept_rate": round(b["accept_count"] / non_skipped, 4) if non_skipped > 0 else None,
            "self_check_total": b["self_check_total"],
            "self_check_non_skipped": sc_non_skipped,
            "self_check_accept_count": b["self_check_accept_count"],
            "self_check_non_skipped_accept_rate": (
                round(b["self_check_accept_count"] / sc_non_skipped, 4) if sc_non_skipped > 0 else None
            ),
            "cross_judge_total": b["cross_judge_total"],
            "cross_judge_non_skipped": cj_non_skipped,
            "cross_judge_accept_count": b["cross_judge_accept_count"],
            "cross_judge_non_skipped_accept_rate": (
                round(b["cross_judge_accept_count"] / cj_non_skipped, 4) if cj_non_skipped > 0 else None
            ),
        }

    collapsed_judge_models = [
        jm
        for jm, stats in accept_rate_by_judge_model.items()
        if stats["non_skipped"] > 0 and stats["accept_count"] == 0
    ]
    judge_collapse_warning = bool(collapsed_judge_models)

    stress_tests = run_controlled_contract_stress_tests(items)

    return {
        "run_metadata": {
            "split": split,
            "mode": mode,
            "models": models,
            "n_items": len(items),
            "n_records": total_records,
            "input_fingerprint": input_fingerprint,
            "run_fingerprint": run_fingerprint,
            "seed": SEED,
            "max_seq_len": MAX_SEQ_LEN,
            "max_new_tokens": MAX_NEW_TOKENS,
            "retries": RETRIES,
            "vram_checks": vram_logs,
            "probe_time_ms": round(probe_time_ms, 3),
            "total_inference_ms": round(total_infer_ms, 2),
            "probe_overhead_pct": probe_overhead_pct,
        },
        "training_diagnostics": {
            "mode": "inference_only_zero_training",
            "grad_norm_ratio": "N/A",
            "representation_cosine_collapse": "N/A",
            "soft_prefix_attention_share": "N/A",
        },
        "light_1_json_parse_failure": {
            "extraction_parse_failure_rate": round(ext_parse_fails / denom, 4),
            "extraction_parse_success_rate": round(1.0 - ext_parse_fails / denom, 4),
            "json_parse_failure_count": ext_json_parse_fails,
            "schema_ast_failure_count": ext_schema_ast_fails,
            "unclosed_think_count": unclosed_think_fails,
            "self_check_parse_failure_rate": round(self_parse_fails / denom, 4),
            "cross_judge_parse_failure_rate": round(cross_parse_fails / denom, 4),
            "alert_threshold": 0.10,
            "per_model": per_model_parse,
        },
        "light_2_truncation": {
            "extraction_truncation_rate": round(ext_trunc / denom, 4),
            "self_check_truncation_rate": round(self_trunc / denom, 4),
            "cross_judge_truncation_rate": round(cross_trunc / denom, 4),
            "any_stage_truncation_rate": round(any_trunc / denom, 4),
            "input_truncation_count": input_trunc_count,
            "max_input_tokens": max_input_tokens,
            "hard_redline": 0.10,
            "extraction_tokens": ext_tokens,
            "total_tokens": all_tokens,
            "token_multiplier": round(all_tokens / (ext_tokens or 1), 4),
        },
        "light_3_verifier_and_oov": {
            "v1_ambiguous_rate": round(v1_ambig / denom, 4),
            "v2_ambiguous_rate": round(v2_ambig / denom, 4),
            "v2_r17_legacy_ambiguous_rate": round(v2_r17_ambig / denom, 4),
            "ambiguous_reduction_pp": round(100.0 * (v1_ambig - v2_ambig) / denom, 2),
            "repeat_atom_n": len(repeat_recs),
            "repeat_atom_v1_ambiguous_rate": round(rep_v1_ambig / rep_denom, 4)
            if repeat_recs
            else None,
            "repeat_atom_v2_ambiguous_rate": round(rep_v2_ambig / rep_denom, 4)
            if repeat_recs
            else None,
            "v2_complexity_cap_rate": round(v2_cap / denom, 4),
            "oov_atom_rate": round(oov_any / parsed_denom, 4),
            "inactive_atom_rate": round(inactive_any / parsed_denom, 4),
            "unknown_oov_atom_rate": round(unknown_oov_any / parsed_denom, 4),
        },
        "light_4_non_holdout_diagnostics": {
            "arm_accept_rates": arm_accept_rates,
            "arm_reject_rates": arm_reject_rates,
            "v2_r17_legacy_accept_rate": v2_r17_legacy_accept_rate,
            "both_accept_2of2_reject_rate": (
                "N/A_SINGLE_MODEL"
                if (per_item_records and both_accept_2of2_valid == 0)
                else round(both_accept_2of2_rejects / (both_accept_2of2_valid or 1), 4)
            ),
            "accept_rate_by_judge_model": accept_rate_by_judge_model,
            "judge_collapse_warning": judge_collapse_warning,
            "collapsed_judge_models": collapsed_judge_models,
            "v2_vs_baseline_matrix": v2_vs_baseline_disagree,
            "judge_false_collapse_counts": {
                "self_check": self_false_collapse,
                "cross_judge": cross_false_collapse,
            },
            "controlled_contract_stress_tests": stress_tests,
        },
    }


# ---------------------------------------------------------------------------
# End-to-End Runner
# ---------------------------------------------------------------------------


def _peer_model(model_name: str, models: list[str]) -> str | None:
    if len(models) < 2:
        return None
    idx = models.index(model_name)
    return models[(idx + 1) % len(models)]


_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _get_git_sha(expected_git_sha: str | None = None) -> str:
    repo_root = REPO_CALC_ROOT.parent
    pinned_raw = (
        expected_git_sha
        or os.environ.get("PLOS_ONE_GIT_SHA")
        or None
    )
    pinned = pinned_raw.strip().lower() if isinstance(pinned_raw, str) and pinned_raw.strip() else None
    if pinned is not None and not _HEX_SHA_RE.match(pinned):
        raise RuntimeError(f"HOLD: Invalid expected git_sha {pinned!r}; must be 7-40 hex chars.")

    file_sha: str | None = None
    for candidate in (repo_root / ".git_sha", HERE / ".git_sha"):
        if candidate.is_file():
            txt = candidate.read_text(encoding="utf-8").strip().lower()
            if txt and _HEX_SHA_RE.match(txt):
                file_sha = txt
                break

    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    live_sha = proc.stdout.strip().lower() if proc.returncode == 0 and proc.stdout.strip() else None

    if live_sha is not None:
        if pinned is not None and not (live_sha.startswith(pinned) or pinned.startswith(live_sha)):
            raise RuntimeError(
                f"HOLD: git_sha mismatch: live HEAD={live_sha} vs expected={pinned}"
            )
        return live_sha

    if pinned is not None:
        if file_sha is not None and not (file_sha.startswith(pinned) or pinned.startswith(file_sha)):
            raise RuntimeError(
                f"HOLD: git_sha mismatch: .git_sha={file_sha} vs expected={pinned}"
            )
        return pinned

    if file_sha is not None:
        return file_sha

    raise RuntimeError(
        "HOLD: Cannot resolve git_sha (no .git repository, no .git_sha file, and no "
        "--expected-git-sha / PLOS_ONE_GIT_SHA provided). Refusing to record 'UNKNOWN'."
    )


def _compute_prompt_sha256(exemplars: list[dict[str, Any]]) -> str:
    payload = {
        "extract": build_extraction_messages("__PROBE_SENTENCE__", exemplars),
        "judge": build_judge_messages("__PROBE_SENTENCE__", {"nodes": []}, exemplars),
    }
    canonical = json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _get_spacy_versions() -> tuple[str, str]:
    import spacy
    from implementation.plos_one_compiler_v2 import _get_nlp

    nlp = _get_nlp()
    spacy_ver = str(getattr(spacy, "__version__", "unknown"))
    model_ver = str(nlp.meta.get("version", "unknown"))
    return spacy_ver, model_ver


def _build_run_fingerprint(
    *,
    split: str,
    smoke_n: int | None,
    item_ids_sha256: str,
    dataset_sha256: str,
    dev_15_sha256: str,
    models: list[str],
    cpu_mock: bool,
    prompt_sha256: str,
    git_sha: str,
    hf_revisions: dict[str, str],
    spacy_version: str | None = None,
    spacy_model_version: str | None = None,
    enable_thinking: bool = DEFAULT_ENABLE_THINKING,
) -> dict[str, Any]:
    if spacy_version is None or spacy_model_version is None:
        spacy_version, spacy_model_version = _get_spacy_versions()
    return {
        "split": split,
        "smoke_n": smoke_n,
        "item_ids_sha256": item_ids_sha256,
        "dataset_sha256": dataset_sha256,
        "dev_15_sha256": dev_15_sha256,
        "models": list(models),
        "hf_revisions": dict(hf_revisions),
        "mode": "cpu_mock" if cpu_mock else "gpu",
        "seed": SEED,
        "max_seq_len": MAX_SEQ_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "enable_thinking": bool(enable_thinking),
        "prompt_sha256": prompt_sha256,
        "git_sha": git_sha,
        "spacy_version": spacy_version,
        "spacy_model_version": spacy_model_version,
    }


def _validate_resume_fingerprint(
    fingerprint_path: Path,
    expected: dict[str, Any],
    *,
    ignore_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    if not fingerprint_path.is_file():
        raise RuntimeError(
            f"HOLD: --resume refused because run_fingerprint.json is missing at {fingerprint_path}."
        )
    try:
        recorded = json.loads(fingerprint_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"HOLD: --resume refused because run_fingerprint.json is invalid JSON: {exc}"
        ) from exc
    if not isinstance(recorded, dict):
        raise RuntimeError("HOLD: --resume refused because run_fingerprint.json is not a JSON object.")

    all_keys = sorted((set(expected.keys()) | set(recorded.keys())) - ignore_keys)
    mismatches = {
        k: {"recorded": recorded.get(k), "expected": expected.get(k)}
        for k in all_keys
        if recorded.get(k) != expected.get(k) or k not in recorded or k not in expected
    }
    if mismatches:
        raise RuntimeError(
            "HOLD: --resume refused due to run_fingerprint.json mismatch: "
            + json.dumps(mismatches, ensure_ascii=True, sort_keys=True)
        )
    return recorded


def run_pipeline(
    *,
    split: str,
    models: list[str],
    output_dir: Path,
    smoke_n: int | None = None,
    resume: bool = False,
    cpu_mock: bool = False,
    expected_git_sha: str | None = None,
    enable_thinking: bool = DEFAULT_ENABLE_THINKING,
) -> dict[str, Any]:
    """Execute sequential extraction, self-check, cross-judge, verification, and export."""
    items = load_split_items(split)
    if smoke_n is not None:
        items = items[:smoke_n]
    exemplars = load_dev15_few_shots()

    split_bytes = json.dumps(
        [it["item_id"] for it in items], ensure_ascii=True
    ).encode("utf-8")
    input_fingerprint = hashlib.sha256(split_bytes).hexdigest()
    dataset_sha256 = _file_sha256(DATA_DIR / f"{split}.json")
    dev_15_sha256 = _file_sha256(DATA_DIR / "dev_15.json")
    resolved_git_sha = _get_git_sha(expected_git_sha=expected_git_sha)
    spacy_version, spacy_model_version = _get_spacy_versions()
    prompt_sha256 = _compute_prompt_sha256(exemplars)

    output_dir.mkdir(parents=True, exist_ok=True)
    ext_path = output_dir / "raw_extractions.jsonl"
    self_path = output_dir / "raw_self_checks.jsonl"
    cross_path = output_dir / "raw_cross_judges.jsonl"
    vram_path = output_dir / "vram_logs.json"
    fingerprint_path = output_dir / "run_fingerprint.json"

    if resume:
        static_expected = _build_run_fingerprint(
            split=split,
            smoke_n=smoke_n,
            item_ids_sha256=input_fingerprint,
            dataset_sha256=dataset_sha256,
            dev_15_sha256=dev_15_sha256,
            models=models,
            cpu_mock=cpu_mock,
            prompt_sha256=prompt_sha256,
            git_sha=resolved_git_sha,
            hf_revisions={m: "cpu_mock" for m in models} if cpu_mock else {},
            spacy_version=spacy_version,
            spacy_model_version=spacy_model_version,
            enable_thinking=enable_thinking,
        )
        _validate_resume_fingerprint(
            fingerprint_path,
            static_expected,
            ignore_keys=frozenset() if cpu_mock else frozenset({"hf_revisions"}),
        )
        if not cpu_mock:
            hf_revisions = preflight_hf_gated_access(models)
        else:
            hf_revisions = {m: "cpu_mock" for m in models}
        expected_fingerprint = _build_run_fingerprint(
            split=split,
            smoke_n=smoke_n,
            item_ids_sha256=input_fingerprint,
            dataset_sha256=dataset_sha256,
            dev_15_sha256=dev_15_sha256,
            models=models,
            cpu_mock=cpu_mock,
            prompt_sha256=prompt_sha256,
            git_sha=resolved_git_sha,
            hf_revisions=hf_revisions,
            spacy_version=spacy_version,
            spacy_model_version=spacy_model_version,
            enable_thinking=enable_thinking,
        )
        _validate_resume_fingerprint(fingerprint_path, expected_fingerprint)
        ext_ckpts = _load_checkpoint_jsonl(ext_path, ("item_id", "model"))
        self_ckpts = _load_checkpoint_jsonl(self_path, ("item_id", "model"))
        cross_ckpts = _load_checkpoint_jsonl(cross_path, ("item_id", "model"))
        vram_logs: dict[str, Any] = (
            json.loads(vram_path.read_text(encoding="utf-8"))
            if vram_path.is_file()
            else {}
        )
    else:
        if not cpu_mock:
            hf_revisions = preflight_hf_gated_access(models)
        else:
            hf_revisions = {m: "cpu_mock" for m in models}
        expected_fingerprint = _build_run_fingerprint(
            split=split,
            smoke_n=smoke_n,
            item_ids_sha256=input_fingerprint,
            dataset_sha256=dataset_sha256,
            dev_15_sha256=dev_15_sha256,
            models=models,
            cpu_mock=cpu_mock,
            prompt_sha256=prompt_sha256,
            git_sha=resolved_git_sha,
            hf_revisions=hf_revisions,
            spacy_version=spacy_version,
            spacy_model_version=spacy_model_version,
            enable_thinking=enable_thinking,
        )
        for p in (
            ext_path,
            self_path,
            cross_path,
            vram_path,
            fingerprint_path,
            output_dir / "per_item_records.jsonl",
            output_dir / "long_table_6arms.jsonl",
            output_dir / "summary_diagnostics.json",
        ):
            if p.exists():
                p.unlink()
        _atomic_write_json(fingerprint_path, expected_fingerprint)
        ext_ckpts = {}
        self_ckpts = {}
        cross_ckpts = {}
        vram_logs = {}

    backend: InferenceBackend = (
        CpuMockBackend(seed=SEED)
        if cpu_mock
        else HfGpuBackend(
            seed=SEED, hf_revisions=hf_revisions, enable_thinking=enable_thinking
        )
    )
    new_inferences = 0
    probe_time_ms = 0.0

    # Pass 1..K: for each model sequentially, extract + self-check
    parsed_ast_cache: dict[
        tuple[str, str], tuple[dict[str, Any] | None, tuple[Node, ...] | None]
    ] = {}

    def _get_parsed_ast(
        item_id: str, model_name: str
    ) -> tuple[dict[str, Any] | None, tuple[Node, ...] | None]:
        key = (item_id, model_name)
        if key not in parsed_ast_cache:
            raw_out = ext_ckpts[key]["raw_output"]
            parsed, _, _ = parse_strict_json_object(raw_out)
            if parsed is None:
                parsed_ast_cache[key] = (None, None)
            else:
                nodes, _, _ = validate_and_build_ast(parsed)
                parsed_ast_cache[key] = (parsed, nodes)
        return parsed_ast_cache[key]

    for model_name in models:
        need_extract = any((it["item_id"], model_name) not in ext_ckpts for it in items)
        need_self = any((it["item_id"], model_name) not in self_ckpts for it in items)
        if not need_extract and not need_self:
            continue

        load_info = backend.load_model(model_name)
        vram_logs[f"{model_name}_pass1"] = load_info
        try:
            for item in items:
                item_id = item["item_id"]
                key = (item_id, model_name)
                if key not in ext_ckpts:
                    msgs = build_extraction_messages(item["text"], exemplars)
                    gen = backend.generate(
                        model_name, msgs, item_id=item_id, stage="extract"
                    )
                    row = {
                        "item_id": item_id,
                        "model": model_name,
                        "raw_output": gen["raw_output"],
                        "tokens": gen["tokens"],
                        "input_tokens": int(gen.get("input_tokens", 0)),
                        "truncated": gen["truncated"],
                        "input_truncated": bool(gen.get("input_truncated", False)),
                        "latency_ms": gen["latency_ms"],
                    }
                    ext_ckpts[key] = row
                    _append_jsonl_line(ext_path, row)
                    new_inferences += 1

                if key not in self_ckpts:
                    parsed, nodes = _get_parsed_ast(item_id, model_name)
                    if parsed is None or nodes is None:
                        skip_tag = (
                            "SKIPPED_EXTRACTION_PARSE_FAIL"
                            if parsed is None
                            else "SKIPPED_SCHEMA_AST_FAIL"
                        )
                        s_row = {
                            "item_id": item_id,
                            "model": model_name,
                            "judge_model": model_name,
                            "raw_output": "",
                            "tokens": 0,
                            "input_tokens": 0,
                            "truncated": False,
                            "input_truncated": False,
                            "latency_ms": 0.0,
                            "parse_ok": True,
                            "formatted": f"REJECT ({skip_tag})",
                        }
                    else:
                        j_msgs = build_judge_messages(item["text"], parsed, exemplars)
                        gen = backend.generate(
                            model_name,
                            j_msgs,
                            item_id=item_id,
                            stage="self_check",
                            candidate_ast=parsed,
                        )
                        j_parsed = parse_judge_output(gen["raw_output"])
                        s_row = {
                            "item_id": item_id,
                            "model": model_name,
                            "judge_model": model_name,
                            "raw_output": gen["raw_output"],
                            "tokens": gen["tokens"],
                            "input_tokens": int(gen.get("input_tokens", 0)),
                            "truncated": gen["truncated"],
                            "input_truncated": bool(gen.get("input_truncated", False)),
                            "latency_ms": gen["latency_ms"],
                            "parse_ok": j_parsed["parse_ok"],
                            "formatted": j_parsed["formatted"],
                        }
                    self_ckpts[key] = s_row
                    _append_jsonl_line(self_path, s_row)
                    new_inferences += 1
        finally:
            unload_info = backend.unload_model(model_name)
            vram_logs[f"{model_name}_pass1_unload"] = unload_info
            _atomic_write_json(vram_path, vram_logs)

    # Cross-Model Judge pass (sequential loading: judge_model evaluates target_model ASTs)
    if len(models) >= 2:
        # Order so second model (already last loaded conceptually, or sequential) evaluates first
        for target_model in models:
            judge_model = _peer_model(target_model, models)
            assert judge_model is not None
            need_cross = any(
                (it["item_id"], target_model) not in cross_ckpts for it in items
            )
            if not need_cross:
                continue

            load_info = backend.load_model(judge_model)
            vram_logs[f"{judge_model}_cross_for_{target_model}"] = load_info
            try:
                for item in items:
                    item_id = item["item_id"]
                    key = (item_id, target_model)
                    if key in cross_ckpts:
                        continue
                    parsed, nodes = _get_parsed_ast(item_id, target_model)
                    if parsed is None or nodes is None:
                        skip_tag = (
                            "SKIPPED_EXTRACTION_PARSE_FAIL"
                            if parsed is None
                            else "SKIPPED_SCHEMA_AST_FAIL"
                        )
                        c_row = {
                            "item_id": item_id,
                            "model": target_model,
                            "judge_model": judge_model,
                            "raw_output": "",
                            "tokens": 0,
                            "input_tokens": 0,
                            "truncated": False,
                            "input_truncated": False,
                            "latency_ms": 0.0,
                            "parse_ok": True,
                            "formatted": f"REJECT ({skip_tag})",
                        }
                    else:
                        j_msgs = build_judge_messages(item["text"], parsed, exemplars)
                        gen = backend.generate(
                            judge_model,
                            j_msgs,
                            item_id=item_id,
                            stage="cross_judge",
                            candidate_ast=parsed,
                        )
                        j_parsed = parse_judge_output(gen["raw_output"])
                        c_row = {
                            "item_id": item_id,
                            "model": target_model,
                            "judge_model": judge_model,
                            "raw_output": gen["raw_output"],
                            "tokens": gen["tokens"],
                            "input_tokens": int(gen.get("input_tokens", 0)),
                            "truncated": gen["truncated"],
                            "input_truncated": bool(gen.get("input_truncated", False)),
                            "latency_ms": gen["latency_ms"],
                            "parse_ok": j_parsed["parse_ok"],
                            "formatted": j_parsed["formatted"],
                        }
                    cross_ckpts[key] = c_row
                    _append_jsonl_line(cross_path, c_row)
                    new_inferences += 1
            finally:
                unload_info = backend.unload_model(judge_model)
                vram_logs[f"{judge_model}_cross_unload"] = unload_info
                _atomic_write_json(vram_path, vram_logs)

    # Deterministic assembly of 16-field per-item records (+ legacy r17 ablation diagnostic)
    t_probe0 = time.perf_counter()
    per_item_records: list[dict[str, Any]] = []
    for item in items:
        item_id = item["item_id"]
        inv = compile_inventory_v2(item["text"], None)
        inv_r17 = compile_inventory(item["text"], None)
        for model_name in models:
            key = (item_id, model_name)
            ext_rec = ext_ckpts[key]
            self_rec = self_ckpts[key]
            cross_rec = cross_ckpts.get(key)

            parsed, parse_err, _ = parse_strict_json_object(ext_rec["raw_output"])
            if parsed is None:
                err_code = parse_err or "FAIL-JSON-PARSE"
                v1_verdict = err_code
                v2_verdict = err_code
                v2_r17_legacy_verdict = err_code
                schema_verdict = "REJECT"
            else:
                nodes, schema_verdict, _ = validate_and_build_ast(parsed)
                if nodes is None:
                    v1_verdict = "FAIL-SCHEMA-AST"
                    v2_verdict = "FAIL-SCHEMA-AST"
                    v2_r17_legacy_verdict = "FAIL-SCHEMA-AST"
                else:
                    v1_verdict = decide_mapping_v1(inv, None, nodes)
                    v2_verdict = verify_mapping_v2(
                        inv, None, nodes, strict_closed_vocab=True
                    ).decision
                    v2_r17_legacy_verdict = verify_mapping_v2(
                        inv_r17, None, nodes, strict_closed_vocab=True
                    ).decision

            self_verdict = self_rec["formatted"]
            cross_verdict = (
                cross_rec["formatted"] if cross_rec is not None else "N/A_SINGLE_MODEL"
            )
            any_truncated = bool(
                ext_rec["truncated"]
                or self_rec["truncated"]
                or (cross_rec["truncated"] if cross_rec is not None else False)
            )
            total_tokens = (
                int(ext_rec["tokens"])
                + int(self_rec["tokens"])
                + (int(cross_rec["tokens"]) if cross_rec is not None else 0)
            )
            total_latency = round(
                float(ext_rec["latency_ms"])
                + float(self_rec["latency_ms"])
                + (float(cross_rec["latency_ms"]) if cross_rec is not None else 0.0),
                2,
            )

            record = {
                "item_id": item_id,
                "task": item["task"],
                "dataset": item["dataset"],
                "model": model_name,
                "arm": "v2",
                "raw_output": ext_rec["raw_output"],
                "parsed_answer": parsed,
                "correct": None,
                "verifier_v1": v1_verdict,
                "verifier_v2": v2_verdict,
                "schema_only": schema_verdict,
                "self_check": self_verdict,
                "cross_judge": cross_verdict,
                "truncated": any_truncated,
                "tokens": total_tokens,
                "latency_ms": total_latency,
                "verifier_v2_r17_legacy": v2_r17_legacy_verdict,
            }
            assert tuple(record.keys())[:16] == RECORD_KEYS_16
            per_item_records.append(record)

    probe_time_ms = round((time.perf_counter() - t_probe0) * 1000.0, 3)
    summary_path = output_dir / "summary_diagnostics.json"
    if resume and new_inferences == 0 and summary_path.is_file():
        prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        probe_time_ms = float(prev_summary["run_metadata"]["probe_time_ms"])

    long_rows = export_long_table_6arms(per_item_records, gold_truth_by_key=None)
    summary = build_summary_diagnostics(
        split=split,
        mode="cpu_mock" if cpu_mock else "gpu",
        models=models,
        items=items,
        per_item_records=per_item_records,
        ext_ckpts=ext_ckpts,
        self_ckpts=self_ckpts,
        cross_ckpts=cross_ckpts,
        vram_logs=vram_logs,
        probe_time_ms=probe_time_ms,
        input_fingerprint=input_fingerprint,
        run_fingerprint=expected_fingerprint,
    )

    _atomic_write_jsonl(output_dir / "per_item_records.jsonl", per_item_records)
    _atomic_write_jsonl(output_dir / "long_table_6arms.jsonl", long_rows)
    _atomic_write_json(output_dir / "summary_diagnostics.json", summary)

    return {
        "output_dir": str(output_dir),
        "per_item_count": len(per_item_records),
        "long_table_count": len(long_rows),
        "summary": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PLOS ONE Route A dual-model GPU inference & baseline runner."
    )
    parser.add_argument(
        "--split",
        choices=("dev_15", "smoke_20", "eval_250"),
        default="smoke_20",
        help="Dataset split to run.",
    )
    parser.add_argument(
        "--smoke-n",
        type=int,
        default=None,
        help="Optional item limit (e.g. for subset smoke tests).",
    )
    parser.add_argument(
        "--dry-run-scan-only",
        action="store_true",
        help="Run 0-compute prompt, overlap, inactive-atom, and length scan only.",
    )
    parser.add_argument(
        "--cpu-mock-smoke",
        action="store_true",
        help="Run full end-to-end pipeline on CPU with deterministic mock model outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to run (short or HF IDs; comma or space separated).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for atomic JSONL and summary_diagnostics.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Idempotently resume from completed checkpoints in --output-dir.",
    )
    parser.add_argument(
        "--expected-git-sha",
        type=str,
        default=None,
        help="Optional pinned git commit SHA (also supports PLOS_ONE_GIT_SHA env or .git_sha file).",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ENABLE_THINKING,
        help="Enable model thinking blocks via chat template when supported (default: False).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    models = normalize_model_names(args.models)

    if args.dry_run_scan_only:
        report = run_dry_run_scan(
            args.split, smoke_n=args.smoke_n, output_dir=args.output_dir
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    out_dir = args.output_dir or (
        HERE / "outputs" / f"{args.split}_{'mock' if args.cpu_mock_smoke else 'gpu'}"
    )
    result = run_pipeline(
        split=args.split,
        models=models,
        output_dir=out_dir,
        smoke_n=args.smoke_n,
        resume=args.resume,
        cpu_mock=args.cpu_mock_smoke,
        expected_git_sha=args.expected_git_sha,
        enable_thinking=args.enable_thinking,
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
