import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from extract_weights import export, stats


class ExportTests(unittest.TestCase):
    def test_roundtrip_and_fit(self):
        w = np.arange(-16, 16, dtype=np.float32).reshape(2, 16)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.bin"
            export(path, w)
            data = path.read_bytes()
            self.assertEqual(struct.unpack("<II", data[:8]), w.shape)
            np.testing.assert_array_equal(np.frombuffer(data[8:], dtype="<f4").reshape(w.shape), w)
        # Repeat to a supported group-64 dimension.
        s = stats(np.tile(w, (1, 4)))
        self.assertAlmostEqual(s["rms"], float(np.sqrt(np.mean(w.astype(float)**2))))
        self.assertLess(s["g16_weight_rms_error_pct"], 1)
        self.assertLess(s["g64_weight_rms_error_pct"], 1)

    def test_reject_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            for w in (np.zeros((0, 16)), np.array([[np.nan]]), np.zeros(16)):
                with self.assertRaises(ValueError):
                    export(Path(d) / "bad.bin", w)


@unittest.skipUnless(os.environ.get("GEMM_BENCH"), "set GEMM_BENCH to test the C++ file reader")
class ReaderTests(unittest.TestCase):
    def test_reject_bad_files_without_gpu(self):
        payload = struct.pack("<II16f", 1, 16, *([1.0] * 16))
        bad = [b"", struct.pack("<II", 0, 16), struct.pack("<II", 65537, 16),
               struct.pack("<II", 65536, 65536), payload[:-1], payload + b"x",
               struct.pack("<II16f", 1, 16, *([float("nan")] * 16))]
        with tempfile.TemporaryDirectory() as d:
            for data in bad:
                path = Path(d) / "bad.bin"
                path.write_bytes(data)
                result = subprocess.run([os.environ["GEMM_BENCH"], "--mode", "accuracy",
                                         "--weights-file", str(path)], capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(b"invalid weights file", result.stderr)


if __name__ == "__main__":
    unittest.main()
