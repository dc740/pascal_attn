# SPDX-License-Identifier: Apache-2.0
"""Real-weight QSA indexer probe with planted needle blocks."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback


def install_worker(
    model,
    artifact_dir: str,
    layers: list[int],
    target_blocks: list[int],
    sample_stride: int,
):
    from qsa_deep_validation.instrument import install_indexer_validation

    return install_indexer_validation(
        model,
        artifact_dir,
        layers=layers,
        target_blocks=target_blocks,
        sample_stride=sample_stride,
    )


def finalize_worker(model):
    from qsa_deep_validation.instrument import finalize_indexer_validation

    return finalize_indexer_validation(model)


def reset_worker(model, target_blocks: list[int]):
    from qsa_deep_validation.instrument import reset_indexer_validation

    return reset_indexer_validation(model, target_blocks)


def audit_worker(model, model_path: str):
    from qsa_deep_validation.weight_audit import audit_indexer_weights

    return audit_indexer_weights(model, model_path)


def build_needle_prompt(tokenizer, total_tokens: int, depth: float):
    filler_text = (
        "The archive contains ordinary minutes, routine measurements, and "
        "unremarkable operational notes for the expedition.\n"
    )
    needle_text = (
        "The cobalt fox cipher is ZQ-73194. This distinctive fact must be "
        "remembered exactly.\n"
    )
    question_text = "\nQuestion: What is the cobalt fox cipher?\nAnswer:"
    filler_unit = tokenizer(filler_text, add_special_tokens=False).input_ids
    needle = tokenizer(needle_text, add_special_tokens=False).input_ids
    question = tokenizer(question_text, add_special_tokens=False).input_ids
    filler_needed = total_tokens - len(needle) - len(question)
    if filler_needed < 16:
        raise ValueError("total_tokens is too small for the probe prompt")
    reps = (filler_needed + len(filler_unit) - 1) // len(filler_unit)
    filler = (filler_unit * reps)[:filler_needed]
    pre_len = int(round(filler_needed * depth))
    ids = filler[:pre_len] + needle + filler[pre_len:] + question
    if len(ids) != total_tokens:
        raise AssertionError((len(ids), total_tokens))
    start = pre_len
    end = pre_len + len(needle) - 1
    blocks = sorted(set(range(start // 4, end // 4 + 1)))
    return ids, {
        "needle_start": start,
        "needle_end": end,
        "needle_len": len(needle),
        "target_blocks": blocks,
        "needle_text": needle_text,
        "question_text": question_text,
    }


def summarize_events(artifact_dir: str) -> dict:
    events = []
    for path in sorted(glob.glob(os.path.join(artifact_dir, "qsa-events-*.jsonl"))):
        with open(path) as f:
            events.extend(json.loads(line) for line in f if line.strip())
    steps = [e for e in events if e.get("kind") == "step"]
    errors = [e for e in events if e.get("kind") == "instrumentation_error"]
    comp = [c for e in steps for c in e.get("compression", [])]
    qcmp = [q for e in steps for q in e.get("q", [])]
    sel = [s for e in steps for s in e.get("selection", [])]
    sparse_attn = [r for e in events if e.get("kind") == "sparse" for r in e.get("rows", [])]
    sparse = [s for s in sel if s.get("visible", 0) > 512]
    def worst(rows, key):
        vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
        return max(vals) if vals else None
    summary = {
        "event_files": sorted(glob.glob(os.path.join(artifact_dir, "qsa-events-*.jsonl"))),
        "steps": len(steps),
        "instrumentation_errors": len(errors),
        "compression_rows": len(comp),
        "compression_worst_rel_l2": worst(comp, "rel_l2"),
        "compression_worst_max_abs": worst(comp, "max_abs"),
        "q_rows": len(qcmp),
        "q_worst_rel_l2": worst(qcmp, "rel_l2"),
        "q_worst_max_abs": worst(qcmp, "max_abs"),
        "selection_rows": len(sel),
        "sparse_selection_rows": len(sparse),
        "reference_exact_frac": (
            sum(bool(s.get("sorted_equal")) for s in sparse) / len(sparse) if sparse else None
        ),
        "reference_mean_overlap_frac": (
            sum(float(s.get("overlap_frac", 0)) for s in sparse) / len(sparse)
            if sparse else None
        ),
        "implinput_exact_frac": (
            sum(bool(s.get("implinput_sorted_equal")) for s in sparse) / len(sparse)
            if sparse else None
        ),
        "implinput_mean_overlap_frac": (
            sum(float(s.get("implinput_overlap_frac", 0)) for s in sparse) / len(sparse)
            if sparse else None
        ),
        "expansion_bad_rows": sum(len(e.get("expansion_bad_rows", [])) for e in steps),
        "sparse_attention_rows": len(sparse_attn),
        "sparse_attention_worst_rel_l2": worst(sparse_attn, "rel_l2"),
        "sparse_attention_worst_max_abs": worst(sparse_attn, "max_abs"),
    }
    target_rows = [t for s in sel for t in s.get("targets", [])]
    if target_rows:
        summary["target_rows"] = len(target_rows)
        summary["target_selected_frac"] = (
            sum(bool(t.get("selected")) for t in target_rows) / len(target_rows)
        )
        summary["target_best_rank"] = min(int(t.get("ref_rank", 10**9)) for t in target_rows)
        summary["target_worst_rank"] = max(int(t.get("ref_rank", -1)) for t in target_rows)

    per_run = {}
    for tag in sorted({e.get("run_tag", 0) for e in events}):
        rev = [e for e in events if e.get("run_tag", 0) == tag]
        rsteps = [e for e in rev if e.get("kind") == "step"]
        rsel = [x for e in rsteps for x in e.get("selection", [])]
        rsparse = [x for x in rsel if x.get("visible", 0) > 512]
        rt = [t for x in rsel for t in x.get("targets", [])]
        per_run[str(tag)] = {
            "steps": len(rsteps),
            "sparse_selection_rows": len(rsparse),
            "reference_mean_overlap_frac": (
                sum(float(x.get("overlap_frac", 0)) for x in rsparse) / len(rsparse)
                if rsparse else None
            ),
            "implinput_mean_overlap_frac": (
                sum(float(x.get("implinput_overlap_frac", 0)) for x in rsparse) / len(rsparse)
                if rsparse else None
            ),
            "target_selected_frac": (
                sum(bool(t.get("selected")) for t in rt) / len(rt) if rt else None
            ),
            "target_rows": len(rt),
        }
    summary["per_run"] = per_run
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--tokens", type=int, nargs="+", default=[4096])
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--decode-tokens", type=int, default=4)
    ap.add_argument("--layers", type=int, nargs="*", default=[3])
    ap.add_argument("--sample-stride", type=int, default=251)
    ap.add_argument("--max-num-batched-tokens", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--cpu-offload-gb", type=float, default=65.0)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--load-format", default=None)
    ap.add_argument("--production-quant-config", action="store_true")
    args = ap.parse_args()

    started = time.time()
    os.makedirs(args.artifact_dir, exist_ok=True)
    report = {"status": "fail", "args": vars(args), "started_unix": started}
    try:
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams, TokensPrompt
        import vllm

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        prompts = [
            (tokens, *build_needle_prompt(tokenizer, tokens, args.depth))
            for tokens in args.tokens
        ]
        report["needles"] = {
            str(tokens): needle for tokens, _ids, needle in prompts
        }
        kwargs = dict(
            model=args.model,
            dtype="float16",
            enforce_eager=True,
            max_model_len=max(args.tokens) + args.decode_tokens + 32,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            cpu_offload_gb=args.cpu_offload_gb,
            cpu_offload_params={"experts"},
            enable_prefix_caching=False,
            disable_log_stats=True,
            seed=1234,
            trust_remote_code=True,
            language_model_only=True,
            attention_backend="CUDA_PAGED_ATTN",
            tensor_parallel_size=args.tensor_parallel_size,
        )
        if args.load_format:
            kwargs["load_format"] = args.load_format
        if args.quantization:
            kwargs["quantization"] = args.quantization
        if args.production_quant_config:
            kwargs["hf_overrides"] = {
                "quantization_config": {
                    "quant_method": "w8a16_pascal",
                    "group_size": 64,
                    "gpu_resident_experts": True,
                }
            }
        report["llm_kwargs"] = {k: str(v) for k, v in kwargs.items()}
        load_start = time.time()
        llm = LLM(**kwargs)
        report["load_seconds"] = round(time.time() - load_start, 3)
        install_results = llm.apply_model(
            lambda model: install_worker(
                model,
                args.artifact_dir,
                args.layers,
                prompts[0][2]["target_blocks"],
                args.sample_stride,
            )
        )
        report["install_results"] = install_results
        report["weight_audit"] = llm.apply_model(
            lambda model: audit_worker(model, args.model)
        )
        sampling = SamplingParams(
            temperature=0.0, top_p=1.0, max_tokens=args.decode_tokens, logprobs=4
        )
        report["runs"] = []
        for run_idx, (tokens, ids, needle) in enumerate(prompts):
            if run_idx:
                llm.apply_model(
                    lambda model, blocks=needle["target_blocks"]: reset_worker(
                        model, blocks
                    )
                )
            gen_start = time.time()
            outs = llm.generate(
                [TokensPrompt(prompt_token_ids=ids)], sampling, use_tqdm=False
            )
            completion = outs[0].outputs[0]
            report["runs"].append(
                {
                    "tokens": tokens,
                    "generate_seconds": round(time.time() - gen_start, 3),
                    "completion": {
                        "text": completion.text,
                        "token_ids": list(completion.token_ids),
                        "finish_reason": completion.finish_reason,
                    },
                }
            )
        report["finalize_results"] = llm.apply_model(finalize_worker)
        report["event_summary"] = summarize_events(args.artifact_dir)
        report["versions"] = {
            "vllm": vllm.__version__,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0),
        }
        if report["event_summary"].get("instrumentation_errors") == 0:
            report["status"] = "pass"
    except Exception:
        report["error"] = traceback.format_exc()
    report["elapsed_seconds"] = round(time.time() - started, 3)
    with open(args.json_out + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    os.replace(args.json_out + ".tmp", args.json_out)
    print(json.dumps(report, indent=2)[:8000])
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
