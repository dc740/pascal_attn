#!/usr/bin/env python3
"""Convert an HF safetensors checkpoint to the w8a16_pascal int8 format.

The output keeps the original checkpoint layout. Each selected fp16/bf16
`*.weight` matrix is replaced by `*.weight_int8` and `*.weight_scales`; every
other tensor is copied and floating-point tensors are cast to fp16, matching
the dtype of the runtime path.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch

METHOD = "w8a16_pascal"
CHECKPOINT_FORMAT = "int8"
FORMAT_VERSION = 1
KPAD_ALIGN = 512
SUPPORTED_GROUP_SIZES = (0, 16, 32, 64, 128, 256, 512)

# Canonical unfused HF projection names. Already-fused names are included for
# checkpoints that store them that way; row-wise scales make later splitting
# or concatenation exact.
DEFAULT_LINEAR_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".qkv_proj.weight",
    ".gate_up_proj.weight",
    ".query_key_value.weight",
)


def kpad_size(k: int, align: int = KPAD_ALIGN) -> int:
    return (k + align - 1) // align * align


def quantize_weight(
    weight: torch.Tensor,
    group_size: int = 16,
    *,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` with the same contract as the vLLM on-load path.

    Returns int8 weights `[N, kpad]` and fp32 scales `[N, kpad/G]` (or
    `[N, 1]` for `group_size == 0`). The input is first rounded to fp16
    because the runtime quantizes the loaded fp16 parameter, not the original
    bf16/fp32 checkpoint value.
    """
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"unsupported group_size {group_size}")
    if weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError(f"weight must be a non-empty 2D matrix, got {weight.shape}")
    if not weight.dtype.is_floating_point:
        raise ValueError(f"weight must be floating point, got {weight.dtype}")

    w16 = weight.detach().to(dtype=torch.float16, device="cpu").contiguous()
    if not torch.isfinite(w16).all():
        raise ValueError("weight contains NaN, Inf, or values that overflow fp16")

    n, k = w16.shape
    kpad = kpad_size(k)
    group = group_size or kpad
    n_groups = kpad // group
    weight_int8 = torch.empty(n, kpad, dtype=torch.int8)
    scales = torch.empty(n, n_groups, dtype=torch.float32)

    for row0 in range(0, n, chunk_rows):
        row1 = min(row0 + chunk_rows, n)
        rows = row1 - row0
        w32 = torch.zeros(rows, kpad, dtype=torch.float32)
        w32[:, :k].copy_(w16[row0:row1])
        wg = w32.view(rows, n_groups, group)

        lo, hi = wg.aminmax(dim=2)
        # This exact reciprocal-multiply spelling is part of the bit-exact
        # runtime contract; scalar division can round differently.
        sc = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-8) * (1.0 / 127.0)
        q = (wg / sc.unsqueeze(2)).round().clamp(-127, 127)
        weight_int8[row0:row1].copy_(q.view(rows, kpad))
        scales[row0:row1].copy_(sc)

    return weight_int8, scales


def dequantize_weight(
    weight_int8: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Expand the padded int8 format to fp32, for validation and tests."""
    n, kpad = weight_int8.shape
    group = group_size or kpad
    q = weight_int8.float().view(n, kpad // group, group)
    return (q * scales.unsqueeze(2)).view(n, kpad)


def is_linear_weight(
    name: str,
    *,
    suffixes: tuple[str, ...] = DEFAULT_LINEAR_SUFFIXES,
    include_patterns: list[re.Pattern] | None = None,
) -> bool:
    if not name.endswith(".weight"):
        return False
    if name.endswith(suffixes):
        return True
    return bool(include_patterns and any(p.search(name) for p in include_patterns))


def quantization_metadata(group_size: int) -> dict:
    return {
        "quant_method": METHOD,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "format_version": FORMAT_VERSION,
        "group_size": group_size,
        "kpad_align": KPAD_ALIGN,
        "weight_dtype": "int8",
        "scale_dtype": "float32",
        "activation_dtype": "float16",
        "symmetric": True,
        "layout": "row_major_n_kpad",
    }


def _checkpoint_files(input_dir: Path) -> tuple[Path | None, list[str], dict | None]:
    index_paths = sorted(input_dir.glob("*.safetensors.index.json"))
    if len(index_paths) > 1:
        raise ValueError(f"multiple safetensors index files in {input_dir}")
    if index_paths:
        index = json.loads(index_paths[0].read_text())
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid weight_map in {index_paths[0]}")
        shard_files = list(dict.fromkeys(weight_map.values()))
        return index_paths[0], shard_files, index

    shard_files = sorted(p.name for p in input_dir.glob("*.safetensors"))
    return None, shard_files, None


def _copy_side_files(input_dir: Path, output_dir: Path) -> None:
    for src in input_dir.iterdir():
        if not src.is_file() or src.name.startswith("."):
            continue
        if src.name == "config.json" or src.suffix == ".safetensors":
            continue
        if src.name.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(src, output_dir / src.name)


def convert_checkpoint(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    group_size: int = 16,
    include_patterns: list[re.Pattern] | None = None,
) -> dict:
    """Convert a checkpoint tree and return a small machine-readable summary."""
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"unsupported group_size {group_size}")
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("input and output directories must differ")
    if not input_dir.is_dir():
        raise ValueError(f"input checkpoint does not exist: {input_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = input_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(f"missing config.json in {input_dir}")
    config = json.loads(config_path.read_text())
    if config.get("quantization_config") is not None:
        raise ValueError("input already has a quantization_config")

    index_path, shard_files, input_index = _checkpoint_files(input_dir)
    if not shard_files:
        raise ValueError(f"no safetensors shards found in {input_dir}")

    _copy_side_files(input_dir, output_dir)

    from safetensors import safe_open
    from safetensors.torch import save_file

    output_weight_map = {}
    total_size = 0
    quantized = []
    copied_tensors = 0
    source_weight_bytes = 0
    quantized_payload_bytes = 0

    for shard in shard_files:
        shard_path = input_dir / shard
        if not shard_path.is_file():
            raise ValueError(f"missing shard {shard_path}")
        output_tensors = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            names = list(f.keys())
            for name in names:
                tensor = f.get_tensor(name)
                if is_linear_weight(name, include_patterns=include_patterns):
                    if tensor.ndim != 2:
                        raise ValueError(f"selected linear weight is not 2D: {name}")
                    base = name.removesuffix(".weight")
                    qname = base + ".weight_int8"
                    sname = base + ".weight_scales"
                    if qname in names or sname in names:
                        raise ValueError(f"quantized tensor name collision at {base}")
                    q, scales = quantize_weight(tensor, group_size)
                    output_tensors[qname] = q
                    output_tensors[sname] = scales
                    quantized.append(name)
                    source_weight_bytes += tensor.numel() * 2
                    quantized_payload_bytes += q.numel() + scales.numel() * 4
                else:
                    if tensor.dtype.is_floating_point and tensor.dtype != torch.float16:
                        tensor = tensor.to(torch.float16)
                    output_tensors[name] = tensor.contiguous()
                    copied_tensors += 1

        save_file(output_tensors, str(output_dir / shard))
        for name, tensor in output_tensors.items():
            output_weight_map[name] = shard
            total_size += tensor.numel() * tensor.element_size()

    if not quantized:
        raise ValueError("no linear projection weights matched the conversion rules")

    config["torch_dtype"] = "float16"
    if "dtype" in config:
        config["dtype"] = "float16"
    config["quantization_config"] = quantization_metadata(group_size)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if index_path is not None or len(shard_files) > 1:
        metadata = dict((input_index or {}).get("metadata") or {})
        metadata["total_size"] = total_size
        output_index = {"metadata": metadata, "weight_map": output_weight_map}
        index_name = index_path.name if index_path is not None else "model.safetensors.index.json"
        (output_dir / index_name).write_text(json.dumps(output_index, indent=2) + "\n")

    return {
        "shards": len(shard_files),
        "quantized_tensors": len(quantized),
        "quantized_names": quantized,
        "copied_tensors": copied_tensors,
        "source_fp16_weight_bytes": source_weight_bytes,
        "quantized_payload_bytes": quantized_payload_bytes,
        "total_tensor_bytes": total_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="input HF checkpoint directory")
    parser.add_argument("output", type=Path, help="empty output checkpoint directory")
    parser.add_argument(
        "--group-size",
        type=int,
        default=16,
        choices=SUPPORTED_GROUP_SIZES,
        help="weight scale group size; 0 means one scale per row (default: 16)",
    )
    parser.add_argument(
        "--include-regex",
        action="append",
        default=[],
        help="additional regex for LinearBase weight names; may be repeated",
    )
    args = parser.parse_args()

    include = [re.compile(p) for p in args.include_regex]
    summary = convert_checkpoint(
        args.input,
        args.output,
        group_size=args.group_size,
        include_patterns=include,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
