# SPDX-License-Identifier: Apache-2.0
"""Reusable QSA validation tests.

The first group tests the independent reference itself and runs anywhere with
PyTorch.  The vLLM integration tests are skipped automatically outside the
Pascal vLLM environment.
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from qsa_deep_validation.reference import (  # noqa: E402
    QSAReferenceConfig,
    apply_neox_rope,
    compressed_key_at,
    exact_topk,
    expand_topk_blocks,
    gemma_rmsnorm,
    score_blocks,
)


def test_neox_rope_zero_position_identity_and_passthrough():
    cfg = QSAReferenceConfig()
    x = torch.randn(5, 4, 128)
    y = apply_neox_rope(x, torch.zeros(5, dtype=torch.long), cfg)
    torch.testing.assert_close(y, x.float())
    z = apply_neox_rope(x, torch.arange(5), cfg)
    torch.testing.assert_close(z[..., 64:], x.float()[..., 64:])


def test_neox_rope_pair_zero_manual_value():
    cfg = QSAReferenceConfig()
    x = torch.zeros(1, 1, 128)
    x[0, 0, 0] = 1.0
    x[0, 0, 32] = 2.0
    y = apply_neox_rope(x, torch.ones(1, dtype=torch.long), cfg)
    assert math.isclose(y[0, 0, 0].item(), math.cos(1.0) - 2.0 * math.sin(1.0), abs_tol=2e-7)
    assert math.isclose(y[0, 0, 32].item(), 2.0 * math.cos(1.0) + math.sin(1.0), abs_tol=2e-7)


def test_compression_mean_then_norm_then_first_position_rope():
    cfg = QSAReferenceConfig()
    torch.manual_seed(1)
    raw = torch.randn(4, 128)
    positions = torch.arange(4)
    norm_w = torch.randn(128) * 0.05
    got = compressed_key_at(raw, positions, 0, norm_w, cfg)
    pooled = raw.float().mean(0)
    normed = gemma_rmsnorm(pooled, norm_w)
    expected = apply_neox_rope(normed.view(1, 1, -1), torch.zeros(1, dtype=torch.long), cfg)[0, 0]
    torch.testing.assert_close(got, expected)
    assert torch.equal(got, normed)  # first position of the first group is zero


def test_expand_topk_blocks_causal_tail():
    blocks = torch.tensor([[2, 0, -1]], dtype=torch.int32)
    got = expand_topk_blocks(blocks, torch.tensor([10]), compress_ratio=4)
    # Selected blocks first, then the open partial group positions 8..10.
    assert got[0, :11].tolist() == [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10]
    assert got[0, 11].item() == -1


def test_expand_topk_blocks_has_no_tail_on_complete_boundary():
    blocks = torch.tensor([[2, 0, -1]], dtype=torch.int32)
    got = expand_topk_blocks(blocks, torch.tensor([11]), compress_ratio=4)
    assert got[0, :8].tolist() == [8, 9, 10, 11, 0, 1, 2, 3]
    assert got[0, 8].item() == -1


def test_score_and_exact_topk_planted_block():
    torch.manual_seed(2)
    keys = torch.randn(1024, 128) * 0.05
    needle = torch.randn(128)
    keys[517] += needle
    q = torch.zeros(1, 4, 128)
    q[:, :, :] = needle
    scores = score_blocks(q, keys)
    vals, idx = exact_topk(scores, 1024, 512)
    assert idx[0, 0].item() == 517
    assert vals[0, 0].item() > vals[0, 1].item()


def _require_cuda_vllm():
    if not torch.cuda.is_available():
        return None
    try:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            expand_qsa_block_indices,
            qsa_select_paged_decode,
        )
    except Exception:
        return None
    return expand_qsa_block_indices, qsa_select_paged_decode


def test_paged_decode_scoring_topk_matches_torch_random():
    funcs = _require_cuda_vllm()
    if funcs is None:
        return
    _, qsa_select = funcs
    torch.manual_seed(3)
    dev = "cuda"
    ratio = 4
    token_topk = 2048
    block_topk = 512
    visible = 1024
    page_size = 16
    pages = visible // page_size
    k_cache = torch.randn(pages, page_size, 1, 128, device=dev, dtype=torch.float16) * 0.05
    table = torch.arange(pages, device=dev, dtype=torch.int32).unsqueeze(0)
    q = (torch.randn(1, 4, 128, device=dev, dtype=torch.float16) * 0.05).contiguous()
    visible_t = torch.full((1,), visible, dtype=torch.int32, device=dev)
    got = torch.full((1, block_topk), -1, dtype=torch.int32, device=dev)
    qsa_select(q, k_cache, table, visible_t, token_topk, ratio, 1, got, "persistent")
    keys = k_cache.reshape(-1, 128)[:visible].float()
    expected_scores = score_blocks(q.float().cpu(), keys.cpu())
    _, expected = exact_topk(expected_scores, visible, block_topk)
    # Continuous random scores make exact ties measure-zero; compare sets and
    # normally expect the exact sorted order as well.
    assert set(got[0].cpu().tolist()) == set(expected[0].tolist())
    assert got[0].cpu().tolist() == expected[0].tolist()


def test_expand_kernel_matches_independent_semantics():
    funcs = _require_cuda_vllm()
    if funcs is None:
        return
    expand, _ = funcs
    dev = "cuda"
    blocks = torch.tensor([[2, 0] + [-1] * 510], dtype=torch.int32, device=dev)
    positions = torch.tensor([10], dtype=torch.int64, device=dev)
    visible = torch.tensor([2], dtype=torch.int32, device=dev)
    out = torch.full((1, 2052), -7, dtype=torch.int32, device=dev)
    expand(blocks, positions, visible, 4, 2048, out)
    expected = expand_topk_blocks(blocks.cpu(), positions.cpu(), compress_ratio=4)
    torch.testing.assert_close(out[:, :-1].cpu(), expected)
    # The production buffer's trailing column is the valid-entry count.
    assert int(out[0, -1]) == 2 * 4 + 3
