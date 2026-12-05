#!/usr/bin/env python3
"""Teacher-forced quality comparison for grouped symmetric W8A16 weight quantization.

This is a torch-level quantize/dequantize simulation. It does not use or measure
the custom CUDA kernel; it isolates the model-quality effect of the weight
representation itself. The exact-KL baseline cache is large: with the default
settings it needs about 20 GiB of host memory.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch


VARIANTS = {
    "g16_body": (16, "body"),
    "g16_body_head": (16, "head"),
    "g16_body_embed_head": (16, "embed_head"),
    "g64_body": (64, "body"),
    "g64_body_head": (64, "head"),
    "g64_body_embed_head": (64, "embed_head"),
}


def atomic_json_write(path, data):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def load_model(model_path, device):
    from transformers import AutoModelForCausalLM

    kwargs = dict(local_files_only=True, attn_implementation="eager")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, **kwargs)
    model.eval()
    return model.to(device)


def body_linear_modules(model):
    result = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name != "lm_head":
            result.append((name, module))
    return result


def quantize_weight_inplace_(weight, group, row_chunk=2048):
    """Apply symmetric absmax/127 int8 quantize+dequantize along input groups."""
    if weight.ndim != 2 or weight.shape[1] % group != 0:
        raise ValueError(f"bad weight shape {tuple(weight.shape)} for group {group}")
    rows, _ = weight.shape
    err_sq = 0.0
    ref_sq = 0.0
    elements = 0
    with torch.no_grad():
        for row0 in range(0, rows, row_chunk):
            row1 = min(rows, row0 + row_chunk)
            x = weight[row0:row1].detach().float()
            shape = x.shape
            xg = x.view(shape[0], shape[1] // group, group)
            scales = xg.abs().amax(dim=2, keepdim=True) / 127.0
            denom = torch.where(scales == 0, torch.ones_like(scales), scales)
            q = torch.round(xg / denom).clamp_(-127, 127)
            deq = (q * scales).view(shape)
            # The torch simulation must store weights in fp16. The small extra
            # rounding is included in this measured error because it is part of
            # the perturbation seen by the simulated model.
            out = deq.to(weight.dtype)
            diff = out.float() - x
            err_sq += float(diff.square().sum().item())
            ref_sq += float(x.square().sum().item())
            elements += x.numel()
            weight[row0:row1].copy_(out)
    return {
        "rms_error_pct": math.sqrt(err_sq / ref_sq) * 100.0 if ref_sq else 0.0,
        "elements": elements,
        "err_sq": err_sq,
        "ref_sq": ref_sq,
    }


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


def restore_weights(model, body_backup, embed_backup):
    with torch.no_grad():
        for module, original in body_backup:
            module.weight.copy_(original)
        embed = model.get_input_embeddings()
        embed.weight.copy_(embed_backup)
    # Re-establish weight tying after a head-only variant. The embedding itself
    # has just been restored, so this also restores the original fp16 lm_head.
    model.lm_head.weight = model.get_input_embeddings().weight


def prepare_variant(model, body_backup, embed_backup, body_modules, group, head_mode):
    t0 = time.time()
    restore_weights(model, body_backup, embed_backup)
    torch.cuda.synchronize(model.device)
    stats = {"body": quantize_body(body_modules, group)}
    if head_mode == "head":
        # Qwen3 ties lm_head to the input embedding. Untie a copy so this tests
        # output-head quantization without perturbing token embeddings.
        with torch.no_grad():
            untied = model.get_input_embeddings().weight.detach().clone()
            model.lm_head.weight = torch.nn.Parameter(untied, requires_grad=False)
        head_stats = quantize_weight_inplace_(model.lm_head.weight, group)
        stats["lm_head"] = {k: head_stats[k] for k in ("rms_error_pct", "elements")}
    elif head_mode == "embed_head":
        # In the tied configuration this one tensor is both the embedding table
        # and the output projection, so both uses see the same quantized values.
        embed_stats = quantize_weight_inplace_(model.get_input_embeddings().weight, group)
        stats["embed_and_lm_head"] = {k: embed_stats[k] for k in ("rms_error_pct", "elements")}
    elif head_mode != "body":
        raise ValueError(head_mode)
    torch.cuda.synchronize(model.device)
    stats["seconds"] = time.time() - t0
    return stats


@torch.inference_mode()
def evaluate_pass(model, chunks, device, label, baseline=None):
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.time()
    nchunks, seq_len = chunks.shape
    positions_per_chunk = seq_len - 1
    total_positions = nchunks * positions_per_chunk
    vocab = model.config.vocab_size

    if baseline is None:
        logp_store = torch.empty((total_positions, vocab), dtype=torch.float32)
        nll_store = torch.empty(total_positions, dtype=torch.float32)
        pred_store = torch.empty(total_positions, dtype=torch.int32)
    else:
        kl_store = torch.empty(total_positions, dtype=torch.float32)
        rev_kl_store = torch.empty(total_positions, dtype=torch.float32)
        nll_diff_store = torch.empty(total_positions, dtype=torch.float32)
        agree_store = torch.empty(total_positions, dtype=torch.bool)

    nll_sum = 0.0
    offset = 0
    for chunk_index in range(nchunks):
        input_ids = chunks[chunk_index:chunk_index + 1].to(device)
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        del out
        logp = torch.log_softmax(logits, dim=-1)
        del logits
        targets = input_ids[:, 1:]
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        pred = logp.argmax(dim=-1)
        flat_logp = logp.reshape(-1, vocab)
        flat_nll = nll.reshape(-1)
        flat_pred = pred.reshape(-1)
        npos = flat_nll.numel()
        nll_sum += float(flat_nll.double().sum().item())

        if baseline is None:
            logp_store[offset:offset + npos].copy_(flat_logp)
            nll_store[offset:offset + npos].copy_(flat_nll)
            pred_store[offset:offset + npos].copy_(flat_pred)
        else:
            base_logp = baseline["logp"][offset:offset + npos].to(device)
            base_nll = baseline["nll"][offset:offset + npos].to(device)
            base_pred = baseline["pred"][offset:offset + npos].to(device)
            kl = (base_logp.exp() * (base_logp - flat_logp)).sum(dim=1)
            rev_kl = (flat_logp.exp() * (flat_logp - base_logp)).sum(dim=1)
            kl_store[offset:offset + npos].copy_(kl)
            rev_kl_store[offset:offset + npos].copy_(rev_kl)
            nll_diff_store[offset:offset + npos].copy_(flat_nll - base_nll)
            agree_store[offset:offset + npos].copy_(flat_pred == base_pred)
            del base_logp, base_nll, base_pred, kl, rev_kl

        offset += npos
        del input_ids, logp, targets, nll, pred, flat_logp, flat_nll, flat_pred
        if (chunk_index + 1) % 8 == 0 or chunk_index + 1 == nchunks:
            print(f"{label}: evaluated {chunk_index + 1}/{nchunks} chunks", flush=True)

    if offset != total_positions:
        raise RuntimeError(f"position accounting error: {offset} != {total_positions}")
    torch.cuda.synchronize(device)
    elapsed = time.time() - t0
    mean_nll = nll_sum / total_positions
    result = {
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "scored_tokens": total_positions,
        "seconds": elapsed,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }

    if baseline is None:
        result["cache"] = {"logp": logp_store, "nll": nll_store, "pred": pred_store}
        return result

    diff = nll_diff_store.double()
    mean_diff = float(diff.mean().item())
    se_diff = float(diff.std().item() / math.sqrt(diff.numel())) if diff.numel() > 1 else 0.0
    # Positions inside one contiguous chunk are correlated. Chunk means are a
    # more conservative uncertainty unit than independent-token assumptions.
    chunk_diff = diff.view(nchunks, positions_per_chunk).mean(dim=1)
    chunk_se = float(chunk_diff.std().item() / math.sqrt(nchunks)) if nchunks > 1 else 0.0
    # Normal quantile for the token approximation; 2.04 is the two-sided 95%
    # Student-t quantile near 31 chunks. Use the t value whenever chunks exist.
    z_or_t = 2.04 if nchunks > 1 else 0.0
    base_ppl = baseline["summary"]["perplexity"]
    quant_ppl = result["perplexity"]
    result.update({
        "baseline_mean_nll": baseline["summary"]["mean_nll"],
        "baseline_perplexity": base_ppl,
        "mean_nll_diff": mean_diff,
        "mean_nll_diff_independent_se": se_diff,
        "mean_nll_diff_chunk_se": chunk_se,
        "perplexity_delta": quant_ppl - base_ppl,
        "perplexity_ratio": quant_ppl / base_ppl,
        "perplexity_increase_pct": (quant_ppl / base_ppl - 1.0) * 100.0,
        "perplexity_increase_pct_ci95_independent": [
            (math.exp(mean_diff - 1.96 * se_diff) - 1.0) * 100.0,
            (math.exp(mean_diff + 1.96 * se_diff) - 1.0) * 100.0,
        ],
        "perplexity_increase_pct_ci95_chunked": [
            (math.exp(mean_diff - z_or_t * chunk_se) - 1.0) * 100.0,
            (math.exp(mean_diff + z_or_t * chunk_se) - 1.0) * 100.0,
        ],
        "top1_agreement_pct": float(agree_store.float().mean().item() * 100.0),
        "kl_base_to_variant": distribution_stats(kl_store),
        "kl_variant_to_base": distribution_stats(rev_kl_store),
        "per_chunk": {
            "mean_nll_diff": [float(x) for x in chunk_diff.tolist()],
            "mean_kl_base_to_variant": [float(x) for x in kl_store.view(nchunks, positions_per_chunk).mean(dim=1).tolist()],
            "top1_agreement_pct": [float(x * 100.0) for x in agree_store.view(nchunks, positions_per_chunk).float().mean(dim=1).tolist()],
        },
    })
    return result


def distribution_stats(x):
    xf = x.float()
    return {
        "mean": float(xf.mean().item()),
        "median": float(xf.median().item()),
        "p95": float(torch.quantile(xf, 0.95).item()),
        "p99": float(torch.quantile(xf, 0.99).item()),
        "max": float(xf.max().item()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--num-chunks", type=int, default=32)
    parser.add_argument("--skip-chunks", type=int, default=0)
    parser.add_argument("--variants", default=",".join(VARIANTS))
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
    body_modules = body_linear_modules(model)
    print(f"body linear modules: {len(body_modules)}", flush=True)
    if len(body_modules) != 252:
        raise RuntimeError(f"expected 252 transformer linear modules for Qwen3-4B, got {len(body_modules)}")

    # CPU copies are the pristine fp16 reference. They let every variant start
    # from exactly the same weights without paying for repeated model loads.
    print("copying pristine fp16 weights to host memory", flush=True)
    body_backup = [(module, module.weight.detach().cpu().clone()) for _, module in body_modules]
    embed_backup = model.get_input_embeddings().weight.detach().cpu().clone()

    results = {
        "metadata": {
            "model": str(args.model),
            "dtype": "float16",
            "attention_implementation": "eager",
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(args.device),
            "evaluation": {
                "text": str(args.text),
                "format": "contiguous non-overlapping prefix chunks; no added BOS/EOS",
                "seq_len": args.seq_len,
                "num_chunks": args.num_chunks,
                "skip_chunks": args.skip_chunks,
                "input_tokens": needed,
                "scored_tokens": scored_tokens,
            },
            "quantization": {
                "scheme": "symmetric signed int8, round-to-nearest, clamp +/-127, scale=absmax/127 per output row and input group",
                "simulation": "torch quantize+dequantize; transformer body Linear weights only unless variant says otherwise",
                "body_linear_modules": len(body_modules),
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
        group, head_mode = VARIANTS[name]
        print(f"preparing {name}: group={group}, head_mode={head_mode}", flush=True)
        quant_stats = prepare_variant(model, body_backup, embed_backup, body_modules, group, head_mode)
        print(f"evaluating {name}", flush=True)
        variant_eval = evaluate_pass(model, chunks, args.device, name, baseline_cache)
        variant_eval["quantization"] = quant_stats
        variant_eval["group"] = group
        variant_eval["head_mode"] = head_mode
        results["variants"][name] = variant_eval
        atomic_json_write(args.output, results)
        printable = {k: v for k, v in variant_eval.items() if k != "quantization"}
        printable["weight_rms_error_pct"] = quant_stats["body"]["rms_error_pct"]
        print(json.dumps({name: printable}, sort_keys=True), flush=True)

    restore_weights(model, body_backup, embed_backup)
    torch.cuda.synchronize(args.device)
    atomic_json_write(args.output, results)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
