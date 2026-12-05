import unittest

import torch

from model_quality import quantize_weight_inplace_


class QuantizeWeightTests(unittest.TestCase):
    def test_group_quantize_dequantize(self):
        w = torch.tensor([[0.0, 1.0, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        stats = quantize_weight_inplace_(w, 4, row_chunk=1)
        scale = 2.0 / 127.0
        expected = torch.tensor([[0.0, 64 * scale, -64 * scale, 2.0, 0.0, 0.0, 0.0, 0.0]])
        torch.testing.assert_close(w, expected)
        self.assertEqual(stats["elements"], 8)
        self.assertGreater(stats["rms_error_pct"], 0.0)

    def test_reject_incompatible_group(self):
        with self.assertRaises(ValueError):
            quantize_weight_inplace_(torch.zeros((1, 7)), 4)


if __name__ == "__main__":
    unittest.main()
