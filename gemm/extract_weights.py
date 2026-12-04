#!/usr/bin/env python3
"""Export selected HF safetensors matrices for gemm_bench --weights-file.

CPU only. Output files: little-endian uint32 N,K and contiguous fp32 weights.
Statistics describe original weights, without clipping or calibration.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def stats(w):
    a = np.asarray(w, dtype=np.float32)
    assert a.ndim == 2 and np.isfinite(a).all()
    square = np.square(a, dtype=np.float64)
    rms = float(np.sqrt(square.mean()))
    row_rms = np.sqrt(square.mean(axis=1))
    col_rms = np.sqrt(square.mean(axis=0))
    absw = np.abs(a)
    result = dict(shape=list(a.shape), rms=rms, mean=float(a.mean(dtype=np.float64)),
                  max_abs=float(absw.max()), max_over_rms=float(absw.max()) / rms,
                  kurtosis=float(np.square(square).mean()) / rms**4,
                  fraction_gt_6rms=float((absw > 6*rms).mean()))
    for name, values in [("row_rms", row_rms), ("col_rms", col_rms),
                         ("row_peak_over_rms", absw.max(axis=1) / row_rms)]:
        result[name + "_p0_p50_p95_p99_p100"] = np.quantile(values, [0, .5, .95, .99, 1]).tolist()
    for group in (16, 64):
        assert a.shape[1] % group == 0
        groups = a.reshape(a.shape[0], -1, group)
        scales = np.abs(groups).max(axis=2) / 127
        fit = np.rint(groups / np.where(scales == 0, 1, scales)[:, :, None]) * scales[:, :, None]
        result[f"g{group}_weight_rms_error_pct"] = float(np.sqrt(np.square(groups-fit, dtype=np.float64).mean()) / rms * 100)
        result[f"g{group}_scale_p0_p50_p95_p99_p100"] = np.quantile(scales, [0, .5, .95, .99, 1]).tolist()
    return result


def export(path, w):
    a = np.asarray(w, dtype="<f4", order="C")
    if a.ndim != 2 or not np.isfinite(a).all() or min(a.shape) <= 0 or max(a.shape) > 65536 or a.size > 64*1024*1024:
        raise ValueError("matrix exceeds harness bounds or contains nonfinite values")
    with open(path, "wb") as f:
        f.write(struct.pack("<II", *a.shape))
        a.tofile(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 17, 35])
    args = p.parse_args()
    import torch
    from safetensors import safe_open
    torch.set_num_threads(8)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    projections = [f"self_attn.{x}_proj" for x in ("q", "k", "v", "o")] + [f"mlp.{x}_proj" for x in ("gate", "up", "down")]
    for layer in args.layers:
        for proj in projections:
            key = f"model.layers.{layer}.{proj}.weight"
            with safe_open(args.model / index[key], framework="pt", device="cpu") as f:
                w = f.get_tensor(key).float().numpy()
            result = stats(w)
            filename = key + ".bin"
            export(args.output / filename, w)
            result["file"] = filename
            results[key] = result
            print(json.dumps({key: result}), flush=True)
    (args.output / "stats.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
