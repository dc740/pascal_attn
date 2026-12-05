import json
import tempfile
import unittest
from pathlib import Path

import torch

from convert_w8a16 import (
    KPAD_ALIGN,
    dequantize_weight,
    convert_checkpoint,
    is_linear_weight,
    quantize_weight,
)

try:
    from safetensors import safe_open
    from safetensors.torch import save_file

    HAVE_SAFETENSORS = True
except ImportError:
    HAVE_SAFETENSORS = False


class QuantizeWeightTests(unittest.TestCase):
    def test_contract_padding_scales_and_dtype(self):
        weight = torch.tensor(
            [
                [1.0, -2.0, 0.5] + [0.25] * 13,
                [-0.125] * 16,
            ],
            dtype=torch.float32,
        )
        q, scales = quantize_weight(weight, 16)

        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(q.shape, (2, KPAD_ALIGN))
        self.assertEqual(scales.shape, (2, KPAD_ALIGN // 16))
        self.assertTrue(torch.equal(q[:, 16:], torch.zeros_like(q[:, 16:])))

        scale0 = torch.tensor(2.0 / 127.0, dtype=torch.float32)
        torch.testing.assert_close(scales[0, 0], scale0, rtol=0, atol=0)
        self.assertEqual(int(q[0, 0]), 64)
        self.assertEqual(int(q[0, 1]), -127)
        pad_scale = torch.tensor(1e-8, dtype=torch.float32) * (1.0 / 127.0)
        torch.testing.assert_close(scales[0, 1], pad_scale, rtol=0, atol=0)

        deq = dequantize_weight(q, scales, 16)[:, :16]
        err = (deq - weight).abs()
        self.assertLessEqual(float(err.max()), float(scales[0, 0]) / 2 + 1e-7)

    def test_input_is_rounded_to_fp16_before_scaling(self):
        # 1.0001 rounds to 1.0 in fp16. The runtime sees the fp16 parameter,
        # so the converter must scale from 1.0 rather than the fp32 source.
        weight = torch.tensor([[1.0001] + [0.0] * 15], dtype=torch.float32)
        q, scales = quantize_weight(weight, 16)
        torch.testing.assert_close(
            scales[0, 0],
            torch.tensor(1.0 / 127.0, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        self.assertEqual(int(q[0, 0]), 127)

    def test_selection_defaults_and_include_regex(self):
        yes = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
        ]
        no = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.input_layernorm.weight",
        ]
        for name in yes:
            self.assertTrue(is_linear_weight(name), name)
        for name in no:
            self.assertFalse(is_linear_weight(name), name)

        import re

        custom = "model.layers.0_attn.c_attn.weight"
        self.assertFalse(is_linear_weight(custom))
        self.assertTrue(
            is_linear_weight(custom, include_patterns=[re.compile(r"c_attn")])
        )


@unittest.skipUnless(HAVE_SAFETENSORS, "safetensors is not installed")
class ConvertCheckpointTests(unittest.TestCase):
    def test_end_to_end_checkpoint_format(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as parent:
            src = Path(src)
            out = Path(parent) / "converted"
            tensors = {
                "model.embed_tokens.weight": torch.randn(8, 4, dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.randn(
                    3, 20, dtype=torch.bfloat16
                ),
                "model.layers.0.self_attn.q_norm.weight": torch.randn(
                    4, dtype=torch.bfloat16
                ),
                "model.layers.0.mlp.gate_proj.weight": torch.randn(
                    2, 20, dtype=torch.float32
                ),
            }
            save_file(tensors, str(src / "model.safetensors"))
            index = {
                "metadata": {"total_size": 0, "custom": "kept"},
                "weight_map": {name: "model.safetensors" for name in tensors},
            }
            (src / "model.safetensors.index.json").write_text(json.dumps(index))
            (src / "config.json").write_text(
                json.dumps({"model_type": "test", "torch_dtype": "bfloat16"})
            )
            (src / "tokenizer_config.json").write_text("{}\n")

            summary = convert_checkpoint(src, out, group_size=16)
            self.assertEqual(summary["quantized_tensors"], 2)

            with safe_open(out / "model.safetensors", framework="pt", device="cpu") as f:
                keys = set(f.keys())
                self.assertIn("model.layers.0.self_attn.q_proj.weight_int8", keys)
                self.assertIn("model.layers.0.self_attn.q_proj.weight_scales", keys)
                self.assertNotIn("model.layers.0.self_attn.q_proj.weight", keys)
                self.assertIn("model.embed_tokens.weight", keys)
                q = f.get_tensor("model.layers.0.self_attn.q_proj.weight_int8")
                scales = f.get_tensor("model.layers.0.self_attn.q_proj.weight_scales")
                embed = f.get_tensor("model.embed_tokens.weight")
                norm = f.get_tensor("model.layers.0.self_attn.q_norm.weight")

            self.assertEqual(q.shape, (3, KPAD_ALIGN))
            self.assertEqual(scales.shape, (3, KPAD_ALIGN // 16))
            self.assertEqual(embed.dtype, torch.float16)
            self.assertEqual(norm.dtype, torch.float16)
            ref_q, ref_scales = quantize_weight(
                tensors["model.layers.0.self_attn.q_proj.weight"], 16
            )
            torch.testing.assert_close(q, ref_q, rtol=0, atol=0)
            torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0)

            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["torch_dtype"], "float16")
            qc = config["quantization_config"]
            self.assertEqual(qc["quant_method"], "w8a16_pascal")
            self.assertEqual(qc["checkpoint_format"], "int8")
            self.assertEqual(qc["group_size"], 16)

            out_index = json.loads((out / "model.safetensors.index.json").read_text())
            self.assertEqual(out_index["metadata"]["custom"], "kept")
            self.assertIn(
                "model.layers.0.self_attn.q_proj.weight_int8",
                out_index["weight_map"],
            )
            self.assertTrue((out / "tokenizer_config.json").is_file())

    def test_rejects_existing_quantization_config(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as parent:
            src = Path(src)
            save_file(
                {"model.layers.0.self_attn.q_proj.weight": torch.ones(1, 16)},
                str(src / "model.safetensors"),
            )
            (src / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "other"}})
            )
            with self.assertRaises(ValueError):
                convert_checkpoint(src, Path(parent) / "out")


if __name__ == "__main__":
    unittest.main()
