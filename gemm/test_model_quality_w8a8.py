import unittest

import torch

from model_quality_w8a8 import quantize_activation_dequantize


class QuantizeActivationTests(unittest.TestCase):
    def test_token_plain_quantize_dequantize(self):
        x = torch.tensor([[0.0, 1.0, -1.0, 2.0]], dtype=torch.float32)
        got = quantize_activation_dequantize(x, 0, False)
        scale = 2.0 / 127.0
        expected = torch.tensor([[0.0, 64 * scale, -64 * scale, 2.0]])
        torch.testing.assert_close(got, expected)

    def test_group_scales_are_independent(self):
        x = torch.tensor([[1.0, 0.0, 0.0, 100.0]], dtype=torch.float32)
        got = quantize_activation_dequantize(x, 2, False)
        self.assertAlmostEqual(got[0, 0].item(), 1.0, places=6)
        self.assertAlmostEqual(got[0, 3].item(), 100.0, places=4)

    def test_residual_reduces_rounding_error(self):
        torch.manual_seed(1)
        x = torch.randn(17, 256)
        plain = quantize_activation_dequantize(x, 0, False)
        residual = quantize_activation_dequantize(x, 0, True)
        plain_err = (plain - x).square().mean().item()
        residual_err = (residual - x).square().mean().item()
        self.assertLess(residual_err, plain_err * 0.01)

    def test_reject_incompatible_group(self):
        with self.assertRaises(ValueError):
            quantize_activation_dequantize(torch.zeros(2, 7), 4, False)


if __name__ == "__main__":
    unittest.main()
