# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-to-module indexer weight audit for live vLLM workers."""

from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

from .reference import compare_tensors


def audit_indexer_weights(model: torch.nn.Module, model_path: str) -> list[dict]:
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    out = []
    for module in model.modules():
        if type(module).__name__ != "Qwen4ExpQSAAttention":
            continue
        layer = int(module.indexer.layer_id)
        suffix = f"layers.{layer}.self_attn.indexer."
        row = {"layer": layer}
        for short in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
            matches = [k for k in weight_map if k.endswith(suffix + short)]
            if not matches:
                row[short] = {"error": "checkpoint key not found"}
                continue
            key = matches[0]
            with safe_open(os.path.join(model_path, weight_map[key]), framework="pt") as f:
                expected = f.get_tensor(key)
            if short == "index_qk_proj.weight":
                if getattr(module, "fuse_indexer_projection", False):
                    weight = getattr(module.qkv_proj, "weight", None)
                    if weight is None:
                        row[short] = {"error": "fused fp16 weight retired by quantization"}
                        continue
                    actual = weight[-expected.shape[0] :]
                else:
                    actual = module.indexer.index_qk_proj.weight
            elif short == "q_layernorm.weight":
                actual = module.indexer.q_layernorm.weight
            else:
                actual = module.indexer.k_layernorm.weight
            cast_expected = expected.to(device=actual.device, dtype=actual.dtype)
            row[short] = compare_tensors(actual, cast_expected)
            row[short]["shape"] = list(expected.shape)
        out.append(row)
    return out
