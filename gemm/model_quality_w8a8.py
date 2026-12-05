#!/usr/bin/env python3
"""Teacher-forced quality comparison for grouped symmetric W8A8 quantization.

This is a torch-level quantize/dequantize simulation. It does not use or measure
the custom CUDA kernel. Body linear weights use the static W8 row/group contract
from the dp4a harness; their inputs are dynamically fake-quantized per token or
per token/channel-group, with an optional second int8 residual plane. Keeping
the dequantized tensors in the fp16 model is conservative: a production kernel
would apply fp32 scales inside the integer GEMM rather than round a dequantized
operand back to fp16 first.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from model_quality import (
    atomic_json_write,
    evaluate_pass,
    load_model,
    quantize_weight_inplace_,
)


# weight_group=0 is not useful here because row-wise static weights were already
# shown to be inaccurate. act_group=0 means one scale across the whole token.
VARIANTS = {
    "wg64_xtoken": {"weight_group": 64, "act_group": 0, "residual": False},
    "wg64_xg64": {"weight_group": 64, "act_group": 64, "residual": False},
    "wg64_xtoken_resq": {"weight_group": 64, "act_group": 0, "residual": True},
    "wg64_xg64_resq": {"weight_group": 64, "act_group": 64, "residual": True},
    "wg16_xtoken": {"weight_group": 16, "act_group": 0, "residual": False},
    "wg16_xg64": {"weight_group": 16, "act_group": 64, "residual": False},
    "wg16_xtoken_resq": {"weight_group": 16, "act_group": 0, "residual": True},
    "wg16_xg64_resq": {"weight_group": 16, "act_group": 64, "residual": True},
}

DEFAULT_VARIANTS = "wg64_xtoken,wg64_xg64,wg64_xtoken_resq,wg16_xtoken_resq"


def quantize_activation_dequantize(x, group, residual):
    """Apply the harness activation representation and return a same-dtype tensor.

    group=0 is one absmax scale per token row. Otherwise the input channel
    dimension is split into contiguous groups. In the residual form the first
    int8 plane is q0=round(x/s), and the second is q1=round((x-q0*s)/(s/256));
    the represented value is s*(q0+q1/256), exactly as in the dp4a harness.
    """
    if x.ndim < 1:
        raise ValueError(f"bad activation shape {tuple(x.shape)}")
    channels = x.shape[-1]
    xf = x.detach().float().reshape(-1, channels)
    rows = xf.shape[0]
    if group == 0:
        parts = xf.view(rows, 1, channels)
    else:
        if channels % group != 0:
            raise ValueError(f"activation channels {channels} are not divisible by group {group}")
        parts = xf.view(rows, channels // group, group)

    scales = parts.abs().amax(dim=2, keepdim=True) / 127.0
    denom = torch.where(scales == 0, torch.ones_like(scales), scales)
    q0 = torch.round(parts / denom).clamp_(-127, 127)
    deq = q0 * scales
    if residual:
        res_scale = scales * (1.0 / 256.0)
        res_denom = torch.where(res_scale == 0, torch.ones_like(res_scale), res_scale)
        res = parts - deq
        q1 = torch.round(res / res_denom).clamp_(-127, 127)
        deq = deq + q1 * res_scale
    return deq.reshape(x.shape).to(x.dtype)


def install_activation_hooks(body_modules, group, residual):
    handles = []

    def hook(module, args):
        if not args or not torch.is_tensor(args[0]):
            return None
        return (quantize_activation_dequantize(args[0], group, residual),) + tuple(args[1:])

    for _, module in body_modules:
        handles.append(module.register_forward_pre_hook(hook))
    return handles


def remove_hooks(handles):
    for handle in handles:
        handle.remove()
    handles.clear()


def body_linear_modules(model):
    """Transformer language-body Linear modules, excluding head and vision towers."""
    result = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name == "lm_head":
            continue
        parts = set(name.split("."))
        if "visual" in parts or "vision" in parts or "mtp" in parts:
            continue
        result.append((name, module))
    return result


def quantize_body(body_modules, group):
    err_sq = 0.0
    ref_sq = 0.0
    elements = 0
    for _, module in body_modules:
        stats = quantize_weight_inplace_(module.weight, group)
        err_sq += stats["err_sq"]
        ref_sq += stats["ref_sq"]
        elements += stats["elements"]
    return {
        "rms_error_pct": math.sqrt(err_sq / ref_sq) * 100.0 if ref_sq else 0.0,
        "elements": elements,
    }


def restore_body_weights(body_backup):
    with torch.no_grad():
        for module, original in body_backup:
            module.weight.copy_(original)


def prepare_variant(body_backup, body_modules, weight_group):
    t0 = time.time()
    restore_body_weights(body_backup)
    if body_modules and body_modules[0][1].weight.is_cuda:
        torch.cuda.synchronize(body_modules[0][1].weight.device)
    stats = {"body": quantize_body(body_modules, weight_group)}
    if body_modules and body_modules[0][1].weight.is_cuda:
        torch.cuda.synchronize(body_modules[0][1].weight.device)
    stats["seconds"] = time.time() - t0
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--num-chunks", type=int, default=16)
    parser.add_argument("--skip-chunks", type=int, default=0)
    parser.add_argument("--variants", default=DEFAULT_VARIANTS)
    parser.add_argument("--expected-body-linears", type=int, default=0)
    parser.add_argument("--corpus-label", default=None)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    selected = []
    for name in args.variants.split(","):
        name = name.strip()
        if not name:
            continue
        if name not in VARIANTS:
            raise ValueError(f"unknown variant {name}; choices: {sorted(VARIANTS)}")
        selected.append(name)

    print(f"loading tokenizer and text: {args.text}", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = args.text.read_text(errors="replace")
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    skip_tokens = args.seq_len * args.skip_chunks
    needed = args.seq_len * args.num_chunks
    if ids.numel() < skip_tokens + needed:
        raise ValueError(f"need {skip_tokens + needed} tokens, got {ids.numel()}")
    chunks = ids[skip_tokens:skip_tokens + needed].view(args.num_chunks, args.seq_len).contiguous()
    scored_tokens = args.num_chunks * (args.seq_len - 1)
    print(f"eval input: {args.num_chunks} chunks x {args.seq_len} tokens, {scored_tokens} scored positions", flush=True)

    print(f"loading fp16 model on {args.device}", flush=True)
    model = load_model(args.model, args.device)
    modules = body_linear_modules(model)
    print(f"body linear modules: {len(modules)}", flush=True)
    if args.expected_body_linears and len(modules) != args.expected_body_linears:
        raise RuntimeError(f"expected {args.expected_body_linears} body linear modules, got {len(modules)}")

    print("copying pristine fp16 body weights to host memory", flush=True)
    body_backup = [(module, module.weight.detach().cpu().clone()) for _, module in modules]

    results = {
        "metadata": {
            "model": str(args.model),
            "dtype": "float16",
            "attention_implementation": "eager",
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(args.device),
            "evaluation": {
                "text": str(args.text),
                "corpus_label": args.corpus_label or args.text.name,
                "format": "contiguous non-overlapping prefix chunks; no added BOS/EOS",
                "seq_len": args.seq_len,
                "num_chunks": args.num_chunks,
                "skip_chunks": args.skip_chunks,
                "input_tokens": needed,
                "scored_tokens": scored_tokens,
            },
            "quantization": {
                "weight_scheme": "symmetric signed int8, round-to-nearest, clamp +/-127, scale=absmax/127 per output row and input group",
                "activation_scheme": "dynamic symmetric signed int8 absmax/127 per token or token/input-channel-group; optional residual plane at scale/256",
                "simulation": "torch quantize+dequantize cast back to fp16 operands; transformer language-body Linear layers only; embedding/lm_head/vision/MTP excluded",
                "body_linear_modules": len(modules),
                "variants": VARIANTS,
            },
        },
        "variants": {},
    }

    print("evaluating fp16 baseline", flush=True)
    baseline_eval = evaluate_pass(model, chunks, args.device, "fp16")
    baseline_cache = baseline_eval.pop("cache")
    baseline_cache["summary"] = baseline_eval
    results["baseline"] = baseline_eval
    atomic_json_write(args.output, results)
    print(json.dumps({"fp16": baseline_eval}, sort_keys=True), flush=True)

    for name in selected:
        spec = VARIANTS[name]
        print(f"preparing {name}: {spec}", flush=True)
        quant_stats = prepare_variant(body_backup, modules, spec["weight_group"])
        handles = install_activation_hooks(modules, spec["act_group"], spec["residual"])
        try:
            print(f"evaluating {name}", flush=True)
            variant_eval = evaluate_pass(model, chunks, args.device, name, baseline_cache)
        finally:
            remove_hooks(handles)
        variant_eval["quantization"] = quant_stats
        variant_eval["weight_group"] = spec["weight_group"]
        variant_eval["activation_group"] = spec["act_group"]
        variant_eval["activation_residual"] = spec["residual"]
        results["variants"][name] = variant_eval
        atomic_json_write(args.output, results)
        printable = {k: v for k, v in variant_eval.items() if k != "quantization"}
        printable["weight_rms_error_pct"] = quant_stats["body"]["rms_error_pct"]
        print(json.dumps({name: printable}, sort_keys=True), flush=True)

    restore_body_weights(body_backup)
    if modules and modules[0][1].weight.is_cuda:
        torch.cuda.synchronize(modules[0][1].weight.device)
    atomic_json_write(args.output, results)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
