# SPDX-License-Identifier: Apache-2.0
"""Independent fp32 reference implementation of the documented QSA indexer math.

This module intentionally does not import vLLM.  It implements the semantics
from first principles so kernel and integration tests do not share the code
under test.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class QSAReferenceConfig:
    indexer_heads: int = 4
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_token_budget: int = 2048
    indexer_rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    rms_eps: float = 1e-6
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    mrope_interleaved: bool = True

    @property
    def block_topk(self) -> int:
        return self.indexer_token_budget // self.indexer_compress_ratio


def canonical_positions(positions: torch.Tensor) -> torch.Tensor:
    """Return positions as [3, tokens], broadcasting text positions."""
    if positions.dim() == 1:
        return positions.unsqueeze(0).expand(3, -1)
    if positions.dim() == 2 and positions.shape[0] == 3:
        return positions
    if positions.dim() == 2 and positions.shape[-1] == 3:
        return positions.transpose(0, 1).contiguous()
    raise ValueError(f"unsupported positions shape {tuple(positions.shape)}")


def gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Zero-centered-weight RMSNorm in fp32, with no output downcast."""
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf * inv * (1.0 + weight.float())


def _axis_positions(
    positions: torch.Tensor, cfg: QSAReferenceConfig, half_rot: int
) -> torch.Tensor:
    """Choose the T/H/W position axis for each NeoX rotary pair."""
    pos = canonical_positions(positions).to(torch.float64)
    pair = torch.arange(half_rot, device=positions.device)
    if not cfg.mrope_interleaved:
        t_end, h_end = cfg.mrope_section[0], cfg.mrope_section[0] + cfg.mrope_section[1]
        axis = torch.zeros(half_rot, dtype=torch.long, device=positions.device)
        axis[t_end:h_end] = 1
        axis[h_end:] = 2
    else:
        hmask = ((pair % 3) == 1) & (pair < 3 * cfg.mrope_section[1])
        wmask = ((pair % 3) == 2) & (pair < 3 * cfg.mrope_section[2])
        axis = torch.zeros(half_rot, dtype=torch.long, device=positions.device)
        axis[hmask] = 1
        axis[wmask] = 2
    # pos: [3, tokens]; result: [tokens, half_rot]
    return pos[axis].transpose(0, 1)


def apply_neox_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cfg: QSAReferenceConfig = QSAReferenceConfig(),
) -> torch.Tensor:
    """Apply NeoX split-half RoPE to x [tokens, heads, head_dim] in fp32.

    Only the leading ``rotary_dim`` channels rotate; the remainder passes
    through.  Pair i consists of channels i and i + rotary_dim/2.
    Positions may be [tokens], [3, tokens], or [tokens, 3].
    """
    if x.dim() != 3:
        raise ValueError("x must be [tokens, heads, head_dim]")
    rd = cfg.indexer_rotary_dim
    half = rd // 2
    xf = x.float()
    out = xf.clone()
    freqs = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = torch.pow(
        torch.tensor(float(cfg.rope_theta), dtype=torch.float64, device=x.device),
        -2.0 * freqs / float(rd),
    )
    pos = _axis_positions(positions, cfg, half)
    angles = pos * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).float().unsqueeze(1)  # [tokens, 1, half]
    sin = torch.sin(angles).float().unsqueeze(1)
    x1 = xf[..., :half]
    x2 = xf[..., half:rd]
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:rd] = x2 * cos + x1 * sin
    return out


def prepare_queries(
    q: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    cfg: QSAReferenceConfig = QSAReferenceConfig(),
) -> torch.Tensor:
    qn = gemma_rmsnorm(q, q_norm_weight, cfg.rms_eps)
    return apply_neox_rope(qn, positions, cfg)


def compressed_key_at(
    raw_keys: torch.Tensor,
    positions: torch.Tensor,
    block_idx: int,
    k_norm_weight: torch.Tensor,
    cfg: QSAReferenceConfig = QSAReferenceConfig(),
    pooled_round_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return one fp32 compressed key.

    raw_keys is [tokens, head_dim].  Complete group ``block_idx`` is first
    mean-pooled, then RMS-normalized, then rotated at the first token position
    of the group.  ``pooled_round_dtype`` is an optional numerical-ablation
    hook and is not part of the ideal reference.
    """
    r = cfg.indexer_compress_ratio
    start = block_idx * r
    pooled = raw_keys[start : start + r].float().mean(dim=0)
    if pooled_round_dtype is not None:
        pooled = pooled.to(pooled_round_dtype).float()
    normed = gemma_rmsnorm(pooled, k_norm_weight, cfg.rms_eps)
    pos = canonical_positions(positions)[:, start : start + 1]
    return apply_neox_rope(normed.view(1, 1, -1), pos, cfg)[0, 0]


def score_blocks(
    q: torch.Tensor, compressed_keys: torch.Tensor
) -> torch.Tensor:
    """Scores [rows, blocks]: ReLU(q_h dot k_block), summed over heads."""
    dots = torch.einsum("rhd,bd->rhb", q.float(), compressed_keys.float())
    return torch.relu(dots).sum(dim=1)


def exact_topk(
    scores: torch.Tensor, visible: torch.Tensor | int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact torch top-k with -1 padding; visible is per row or scalar."""
    if isinstance(visible, int):
        visible = torch.full(
            (scores.shape[0],), visible, dtype=torch.long, device=scores.device
        )
    width = scores.shape[1]
    arange = torch.arange(width, device=scores.device).unsqueeze(0)
    masked = scores.float().masked_fill(arange >= visible.unsqueeze(1), -torch.inf)
    kk = min(k, width)
    vals, idx = torch.topk(masked, kk, dim=1, sorted=True)
    invalid = ~torch.isfinite(vals)
    idx = idx.masked_fill(invalid, -1)
    return vals, idx.to(torch.int32)


def expand_topk_blocks(
    topk_block_indices: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int = 4,
    causal_tail: bool = True,
) -> torch.Tensor:
    """Expand selected compressed blocks into causal token indices.

    Output rows contain exact selected block tokens, then the open causal
    tail, then -1 padding.  This mirrors the documented semantics, not the
    trailing-count packing used by the production buffer.
    """
    if positions.dim() != 1:
        positions = positions[-1]
    positions = positions.long()
    rows = topk_block_indices.shape[0]
    width = topk_block_indices.shape[1] * compress_ratio + compress_ratio - 1
    out = torch.full(
        (rows, width), -1, dtype=torch.int32, device=topk_block_indices.device
    )
    for row in range(rows):
        vals: list[int] = []
        for block in topk_block_indices[row].detach().cpu().tolist():
            if block < 0:
                continue
            vals.extend((int(block) * compress_ratio + i) for i in range(compress_ratio))
        if causal_tail:
            pos = int(positions[row].item())
            tail = (pos + 1) % compress_ratio
            vals.extend(range(pos - tail + 1, pos + 1))
        n = min(len(vals), width)
        if n:
            out[row, :n] = torch.tensor(
                vals[:n], dtype=torch.int32, device=topk_block_indices.device
            )
    return out


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    """Small numerical comparison summary for JSON artifacts."""
    a = actual.detach().float().cpu()
    e = expected.detach().float().cpu()
    if a.shape != e.shape:
        return {"shape_actual": list(a.shape), "shape_expected": list(e.shape)}
    diff = (a - e).abs()
    denom = e.norm().item()
    if diff.numel() and float(diff.max()) == 0.0:
        cos = 1.0
    else:
        cos = torch.nn.functional.cosine_similarity(
            a.reshape(-1), e.reshape(-1), dim=0, eps=1e-12
        ).item()
    return {
        "max_abs": diff.max().item() if diff.numel() else 0.0,
        "mean_abs": diff.mean().item() if diff.numel() else 0.0,
        "rel_l2": ((a - e).norm().item() / denom) if denom else float("inf"),
        "cosine": cos,
    }
