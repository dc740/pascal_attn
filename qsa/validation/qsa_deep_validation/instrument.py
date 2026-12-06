# SPDX-License-Identifier: Apache-2.0
"""In-process QSA indexer instrumentation for a live vLLM worker.

The hooks keep an independent streaming fp32 reference beside the real paged
cache, then emit small JSONL comparison events.  They are deliberately not
part of vLLM and are installed only by validation probes.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import torch

from .reference import (
    QSAReferenceConfig,
    apply_neox_rope,
    canonical_positions,
    compare_tensors,
    exact_topk,
    gemma_rmsnorm,
    score_blocks,
)

_ACTIVE: "LayerValidator | None" = None
_ATTENTION_ACTIVE: "LayerValidator | None" = None
_PATCHED = False
_STATES: list["LayerValidator"] = []


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (torch.finfo, torch.dtype)):
        return str(value)
    return value


class StreamingReference:
    def __init__(self, cfg: QSAReferenceConfig, q_w: torch.Tensor, k_w: torch.Tensor):
        self.cfg = cfg
        self.q_w = q_w.detach().float().cpu()
        self.k_w = k_w.detach().float().cpu()
        self.raw_rows: list[torch.Tensor] = []
        self.pos_rows: list[torch.Tensor] = []
        self.compressed: list[torch.Tensor] = []
        self.next_pos = 0

    def append_step(
        self, projected_qk: torch.Tensor, positions: torch.Tensor, logical: torch.Tensor
    ) -> dict[str, Any]:
        cfg = self.cfg
        qdim = cfg.indexer_heads * cfg.indexer_head_dim
        logical_cpu = logical.detach().cpu().long()
        if logical_cpu.numel() and int(logical_cpu[0]) != self.next_pos:
            raise RuntimeError(
                f"non-contiguous validation stream: got {int(logical_cpu[0])}, "
                f"expected {self.next_pos}"
            )
        if logical_cpu.numel() > 1 and not bool(
            (logical_cpu[1:] == logical_cpu[:-1] + 1).all()
        ):
            raise RuntimeError("validation stream positions are not consecutive")

        pos3 = canonical_positions(positions.detach().cpu().long())
        q_flat = projected_qk[:, :qdim].detach().float().cpu()
        raw = projected_qk[:, qdim:].detach().float().cpu()
        q = q_flat.view(-1, cfg.indexer_heads, cfg.indexer_head_dim)
        q_ref = apply_neox_rope(
            gemma_rmsnorm(q, self.q_w, cfg.rms_eps), positions.detach().cpu().long(), cfg
        )
        r = cfg.indexer_compress_ratio
        new_blocks: list[tuple[int, int]] = []
        for row in range(projected_qk.shape[0]):
            pos = int(logical_cpu[row])
            self.raw_rows.append(raw[row].clone())
            self.pos_rows.append(pos3[:, row].clone())
            self.next_pos = pos + 1
            if (pos + 1) % r == 0:
                start = pos - r + 1
                pooled = torch.stack(self.raw_rows[start : pos + 1]).float().mean(0)
                kn = gemma_rmsnorm(pooled, self.k_w, cfg.rms_eps)
                p = torch.stack(self.pos_rows[start : start + 1], dim=1)
                ck = apply_neox_rope(kn.view(1, 1, -1), p, cfg)[0, 0]
                self.compressed.append(ck)
                new_blocks.append((pos, pos // r))
        return {
            "q_ref": q_ref,
            "logical_cpu": logical_cpu,
            "positions_cpu": pos3,
            "new_blocks": new_blocks,
        }

    def reference_scores(self, q_ref: torch.Tensor, visible: int) -> torch.Tensor:
        if visible <= 0:
            return torch.empty(q_ref.shape[0], 0)
        keys = torch.stack(self.compressed[:visible]).float()
        return score_blocks(q_ref, keys)


class LayerValidator:
    def __init__(
        self,
        attention: torch.nn.Module,
        layer_id: int,
        artifact_dir: str,
        target_blocks: set[int] | None = None,
        sample_stride: int = 251,
    ):
        self.attention = attention
        self.indexer = attention.indexer
        self.layer_id = layer_id
        self.sample_stride = sample_stride
        self.target_blocks = target_blocks or set()
        self.cfg = QSAReferenceConfig(
            indexer_heads=self.indexer.index_n_heads,
            indexer_head_dim=self.indexer.index_head_dim,
            indexer_compress_ratio=self.indexer.compress_ratio,
            indexer_token_budget=self.indexer.token_topk,
        )
        self.reference = StreamingReference(
            self.cfg, self.indexer.q_layernorm.weight, self.indexer.k_layernorm.weight
        )
        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        self.rank = rank
        os.makedirs(artifact_dir, exist_ok=True)
        name = f"qsa-events-layer{layer_id}-rank{rank}-pid{os.getpid()}.jsonl"
        self.path = os.path.join(artifact_dir, name)
        self.file = open(self.path, "a", buffering=1)
        self.step: dict[str, Any] | None = None
        self.step_index = 0
        self.run_tag = 0
        self.error_count = 0

    def emit(self, kind: str, data: dict[str, Any]) -> None:
        rec = {
            "kind": kind,
            "layer": self.layer_id,
            "rank": self.rank,
            "step_index": self.step_index,
            "run_tag": self.run_tag,
            "time": time.time(),
        }
        rec.update(data)
        self.file.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")

    def pre_hook(self, module, args, kwargs) -> None:
        global _ACTIVE
        try:
            metadata = module._metadata()
            if metadata is None:
                return
            raw_meta, comp_meta = metadata
            n = raw_meta.num_actual_tokens
            projected = args[0][:n].detach()
            positions = args[1][..., :n].detach()
            logical = comp_meta.logical_positions[:n].detach()
            if comp_meta.block_table.shape[0] != 1:
                self.emit("skipped", {"reason": "multi-request batch", "rows": n})
                return
            ref_step = self.reference.append_step(projected, positions, logical)
            self.step = {
                "rows": n,
                "logical": logical,
                "visible": comp_meta.visible_blocks[:n].detach(),
                "compressed_slots": comp_meta.slot_mapping[:n].detach(),
                "block_table": comp_meta.block_table.detach(),
                "num_decode_tokens": comp_meta.num_decode_tokens,
                "q_offset": 0,
                "q_parts": [],
                "q_events": [],
                **ref_step,
            }
            _ACTIVE = self
        except Exception as exc:  # never break model execution
            self.error_count += 1
            self.emit("instrumentation_error", {"phase": "pre", "error": repr(exc)})
            self.step = None

    def attention_pre_hook(self, module, args) -> None:
        global _ATTENTION_ACTIVE
        _ATTENTION_ACTIVE = self

    def attention_post_hook(self, module, args, output) -> None:
        global _ATTENTION_ACTIVE
        if _ATTENTION_ACTIVE is self:
            _ATTENTION_ACTIVE = None

    def capture_q(self, q: torch.Tensor, kind: str) -> None:
        st = self.step
        if st is None:
            return
        try:
            rows = q.shape[0]
            off = st["q_offset"]
            expected = st["q_ref"][off : off + rows].to(q.device)
            event = {"kind": kind, "rows": rows, **compare_tensors(q, expected)}
            st["q_events"].append(event)
            st["q_parts"].append(q.detach().clone())
            st["q_offset"] = off + rows
        except Exception as exc:
            self.error_count += 1
            self.emit("instrumentation_error", {"phase": "capture_q", "error": repr(exc)})

    @staticmethod
    def _cache_flat(cache: torch.Tensor) -> torch.Tensor:
        return cache.reshape(-1, cache.shape[-1])

    def _gather_compressed(self, count: int) -> torch.Tensor:
        st = self.step
        assert st is not None
        cache = self.indexer.compressed_key_cache.kv_cache
        page_size = cache.shape[1]
        table = st["block_table"][0]
        ids = torch.arange(count, device=cache.device)
        pages = table[ids // page_size].long()
        return cache[pages, ids % page_size, 0]

    def _validate_compression(self) -> list[dict[str, Any]]:
        st = self.step
        assert st is not None
        out: list[dict[str, Any]] = []
        if not st["new_blocks"]:
            return out
        cache = self.indexer.compressed_key_cache.kv_cache
        flat = self._cache_flat(cache)
        slots = st["compressed_slots"]
        logical = st["logical"]
        for pos, block in st["new_blocks"]:
            rows = (logical == pos).nonzero()
            if not rows.numel():
                continue
            slot = int(slots[int(rows[0])].item())
            if slot < 0:
                out.append({"pos": pos, "block": block, "missing_slot": True})
                continue
            actual = flat[slot]
            expected = self.reference.compressed[block].to(actual.device)
            out.append(
                {
                    "pos": pos,
                    "block": block,
                    "slot": slot,
                    **compare_tensors(actual, expected),
                }
            )
        return out

    @staticmethod
    def _expected_expansion_row(
        blocks: torch.Tensor, pos: int, visible: int, ratio: int
    ) -> tuple[list[int], int]:
        width = blocks.numel() * ratio + ratio - 1
        vals = [-1] * width
        complete = min(int(visible), blocks.numel())
        expanded_count = complete * ratio
        for col in range(expanded_count):
            block = int(blocks[col // ratio])
            token = block * ratio + (col % ratio)
            if token >= 0:
                vals[col] = token
        tail_start = ((pos + 1) // ratio) * ratio
        tail_count = (pos + 1) - tail_start
        for tail_offset in range(min(tail_count, ratio - 1)):
            idx = expanded_count + tail_offset
            if idx < width:
                vals[idx] = tail_start + tail_offset
        return vals, expanded_count + tail_count

    def _selection_row(
        self,
        row: int,
        actual_blocks: torch.Tensor,
        impl_keys: torch.Tensor | None,
    ) -> dict[str, Any]:
        st = self.step
        assert st is not None
        cfg = self.cfg
        pos = int(st["logical_cpu"][row])
        visible = min((pos + 1) // cfg.indexer_compress_ratio, len(self.reference.compressed))
        q1 = st["q_ref"][row : row + 1]
        result: dict[str, Any] = {"row": row, "pos": pos, "visible": visible}
        if visible <= 0:
            return result
        ref_scores = self.reference.reference_scores(q1, visible)[0]
        k = min(cfg.block_topk, visible)
        ref_vals, ref_idx = exact_topk(ref_scores.unsqueeze(0), visible, cfg.block_topk)
        ref_idx = ref_idx[0]
        actual = actual_blocks[row].detach().cpu()
        valid_actual = actual[:k]
        valid_ref = ref_idx[:k]
        aset = set(valid_actual[valid_actual >= 0].tolist())
        rset = set(valid_ref[valid_ref >= 0].tolist())
        result.update(
            {
                "ref_top8": valid_ref[:8].tolist(),
                "actual_top8": valid_actual[:8].tolist(),
                "sorted_equal": bool(torch.equal(valid_actual, valid_ref)),
                "overlap": len(aset & rset),
                "overlap_frac": len(aset & rset) / max(1, len(rset)),
            }
        )
        compressed = self.reference.compressed[:visible].float().cpu()
        for dtype, name in ((torch.float16, "fp16"), (torch.bfloat16, "bf16")):
            rq = q1.float().cpu().to(dtype).to(torch.float32)
            rk = compressed.to(dtype).to(torch.float32)
            dtype_scores = score_blocks(rq, rk)[0]
            _, dtype_idx = exact_topk(
                dtype_scores.unsqueeze(0), visible, cfg.block_topk
            )
            dtype_idx = dtype_idx[0][:k]
            dset = set(dtype_idx[dtype_idx >= 0].tolist())
            result[f"{name}_roundtrip_overlap"] = len(dset & rset)
        if visible > cfg.block_topk:
            ordered = torch.sort(ref_scores[:visible], descending=True).values
            result["ref_margin"] = float(
                ordered[cfg.block_topk - 1] - ordered[cfg.block_topk]
            )
        if impl_keys is not None and st["q_parts"]:
            actual_q = torch.cat(st["q_parts"], dim=0).float().cpu()
            impl_scores = score_blocks(actual_q[row : row + 1], impl_keys.float().cpu())[0]
            _, impl_idx = exact_topk(impl_scores.unsqueeze(0), visible, cfg.block_topk)
            impl_idx = impl_idx[0][:k]
            iset = set(impl_idx[impl_idx >= 0].tolist())
            result.update(
                {
                    "implinput_sorted_equal": bool(torch.equal(valid_actual, impl_idx)),
                    "implinput_overlap": len(aset & iset),
                    "implinput_overlap_frac": len(aset & iset) / max(1, len(iset)),
                    "implinput_top8": impl_idx[:8].tolist(),
                }
            )
            if visible > cfg.block_topk:
                ordered = torch.sort(impl_scores[:visible], descending=True).values
                result["impl_margin"] = float(
                    ordered[cfg.block_topk - 1] - ordered[cfg.block_topk]
                )
        targets = []
        for block in sorted(self.target_blocks):
            if block >= visible:
                continue
            rank_tensor = (ref_scores[:visible] > ref_scores[block]).sum()
            targets.append(
                {
                    "block": int(block),
                    "ref_score": float(ref_scores[block]),
                    "ref_rank": int(rank_tensor) + 1,
                    "selected": int(block) in aset,
                }
            )
        if targets:
            result["targets"] = targets
        return result

    @staticmethod
    def _sparse_reference_row(
        row: int,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        gate: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        count = int(indices[row, -1].item())
        tokens = indices[row, :count].long()
        tokens = tokens[tokens >= 0]
        if tokens.numel() == 0:
            return torch.zeros_like(query[row].float())
        request = int(token_to_req[row].item())
        page_size = key_cache.shape[1]
        pages = block_table[request, tokens // page_size].long()
        offsets = tokens % page_size
        q = query[row].float()
        q_heads = q.shape[0]
        kv_heads = key_cache.shape[2]
        group = q_heads // kv_heads
        outs = []
        for qh in range(q_heads):
            kvh = qh // group
            k = key_cache[pages, offsets, kvh].float()
            v = value_cache[pages, offsets, kvh].float()
            scores = (k @ q[qh]) * scale
            probs = torch.softmax(scores, dim=0)
            out = probs @ v
            g = gate[row, qh].float()
            outs.append(out * torch.sigmoid(g))
        return torch.stack(outs)

    def capture_sparse(
        self,
        output: torch.Tensor,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        gate: torch.Tensor,
        scale: float,
    ) -> None:
        try:
            rows = []
            candidate_rows = {query.shape[0] - 1, *getattr(self, "last_sample_rows", [])}
            for row in sorted(candidate_rows):
                if row < query.shape[0]:
                    expected = self._sparse_reference_row(
                        row,
                        query,
                        key_cache,
                        value_cache,
                        indices,
                        block_table,
                        token_to_req,
                        gate,
                        scale,
                    )
                    rows.append(
                        {
                            "row": int(row),
                            "valid_count": int(indices[row, -1].item()),
                            **compare_tensors(output[row], expected),
                        }
                    )
            if rows:
                self.emit("sparse", {"rows": rows})
        except Exception as exc:
            self.error_count += 1
            self.emit("instrumentation_error", {"phase": "sparse", "error": repr(exc)})

    def post_hook(self, module, args, kwargs, output) -> None:
        global _ACTIVE
        try:
            st = self.step
            if st is None:
                return
            comp_events = self._validate_compression()
            block_indices = kwargs.get("block_indices")
            selected = output[0] if isinstance(output, tuple) else output
            rows = int(st["rows"])
            positions_cpu = st["logical_cpu"]
            target_rows = sorted(
                {
                    rows - 1,
                    *[
                        r
                        for r in range(rows)
                        if int(positions_cpu[r]) >= self.cfg.indexer_token_budget
                        and int(positions_cpu[r]) % self.sample_stride == 0
                    ],
                }
            )
            impl_keys = None
            max_visible = int(st["visible"].max().item()) if rows else 0
            if max_visible > 0:
                impl_keys = self._gather_compressed(max_visible).detach().cpu()
            selection = []
            expansion_bad = []
            if block_indices is not None:
                for row in target_rows:
                    selection.append(
                        self._selection_row(
                            row, block_indices.detach(), impl_keys[: int(st["visible"][row])]
                            if impl_keys is not None
                            else None
                        )
                    )
                    pos = int(positions_cpu[row])
                    exp, count = self._expected_expansion_row(
                        block_indices[row].detach().cpu(),
                        pos,
                        int(st["visible"][row]),
                        self.cfg.indexer_compress_ratio,
                    )
                    actual = selected[row, :-1].detach().cpu().tolist()
                    if actual != exp or int(selected[row, -1].item()) != count:
                        expansion_bad.append(row)
            self.last_logical_cpu = positions_cpu.clone()
            self.last_sample_rows = list(target_rows)
            self.emit(
                "step",
                {
                    "rows": rows,
                    "pos_first": int(positions_cpu[0]) if rows else -1,
                    "pos_last": int(positions_cpu[-1]) if rows else -1,
                    "num_decode_tokens": int(st["num_decode_tokens"]),
                    "compression": comp_events,
                    "q": st["q_events"],
                    "selection": selection,
                    "expansion_bad_rows": expansion_bad,
                },
            )
        except Exception as exc:  # never break model execution
            self.error_count += 1
            self.emit("instrumentation_error", {"phase": "post", "error": repr(exc)})
        finally:
            self.step_index += 1
            self.step = None
            if _ACTIVE is self:
                _ACTIVE = None

    def reset(self, target_blocks: set[int] | None = None) -> dict[str, Any]:
        self.reference = StreamingReference(
            self.cfg, self.indexer.q_layernorm.weight, self.indexer.k_layernorm.weight
        )
        self.step = None
        self.last_sample_rows = []
        self.target_blocks = target_blocks or set()
        self.run_tag += 1
        self.emit("reset", {"target_blocks": sorted(self.target_blocks)})
        return {"layer": self.layer_id, "run_tag": self.run_tag}

    def close(self) -> dict[str, Any]:
        self.file.close()
        return {
            "layer": self.layer_id,
            "rank": self.rank,
            "path": self.path,
            "steps": self.step_index,
            "instrumentation_errors": self.error_count,
        }


def _wrap_selectors() -> None:
    global _PATCHED
    if _PATCHED:
        return
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    old_decode = ops.qsa_select_paged_decode
    old_prefill = ops.qsa_select_paged_prefill

    def decode_wrapper(q, *args, **kwargs):
        if _ACTIVE is not None:
            _ACTIVE.capture_q(q, "decode")
        return old_decode(q, *args, **kwargs)

    def prefill_wrapper(q, *args, **kwargs):
        if _ACTIVE is not None:
            _ACTIVE.capture_q(q, "prefill")
        return old_prefill(q, *args, **kwargs)

    ops.qsa_select_paged_decode = decode_wrapper
    ops.qsa_select_paged_prefill = prefill_wrapper

    from vllm import _custom_ops as custom_ops

    old_sparse = getattr(custom_ops, "pascal_qsa_sparse_attention", None)
    if old_sparse is not None:
        def sparse_wrapper(output, query, key_cache, value_cache, indices, block_table, token_to_req, gate, **kwargs):
            result = old_sparse(
                output, query, key_cache, value_cache, indices, block_table,
                token_to_req, gate, **kwargs
            )
            if _ATTENTION_ACTIVE is not None:
                _ATTENTION_ACTIVE.capture_sparse(
                    output, query, key_cache, value_cache, indices, block_table,
                    token_to_req, gate, float(kwargs.get("softmax_scale", 0.0))
                )
            return result

        custom_ops.pascal_qsa_sparse_attention = sparse_wrapper
    _PATCHED = True


def install_indexer_validation(
    model: torch.nn.Module,
    artifact_dir: str,
    layers: list[int] | None = None,
    target_blocks: list[int] | None = None,
    sample_stride: int = 251,
) -> dict[str, Any]:
    """Install hooks on QSA attention modules; called through LLM.apply_model."""
    _wrap_selectors()
    wanted = set(layers) if layers else None
    installed = []
    targets = set(target_blocks or [])
    for module in model.modules():
        if type(module).__name__ != "Qwen4ExpQSAAttention":
            continue
        layer_id = int(module.indexer.layer_id)
        if wanted is not None and layer_id not in wanted:
            continue
        state = LayerValidator(
            module,
            layer_id,
            artifact_dir,
            target_blocks=targets,
            sample_stride=sample_stride,
        )
        module.register_forward_pre_hook(state.attention_pre_hook)
        module.register_forward_hook(state.attention_post_hook)
        module.indexer.register_forward_pre_hook(state.pre_hook, with_kwargs=True)
        module.indexer.register_forward_hook(state.post_hook, with_kwargs=True)
        _STATES.append(state)
        installed.append(layer_id)
    return {"installed_layers": installed, "pid": os.getpid(), "artifact_dir": artifact_dir}


def reset_indexer_validation(
    model: torch.nn.Module, target_blocks: list[int] | None = None
) -> list[dict[str, Any]]:
    del model
    return [state.reset(set(target_blocks or [])) for state in _STATES]


def finalize_indexer_validation(model: torch.nn.Module) -> list[dict[str, Any]]:
    del model
    out = []
    while _STATES:
        out.append(_STATES.pop().close())
    return out
