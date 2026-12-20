#!/usr/bin/env python3
"""Calibrated ModelOpt NVFP4 / FP8 quantization for nvidia/Nemotron-Labs-Cascade-3-30B-A3B.

Uses NVIDIA ModelOpt built-in MAMBA_MOE_*_CONSERVATIVE_CFG plus explicit router-gate exclusion
so all 23 Mamba-2 mixers, all 6 Attention layers, all 23 MoE router gates, embeddings, and
lm_head remain in lossless BF16 while all 23 MoE layers (128 routed + 1 shared experts) are
quantized to calibrated NVFP4 (block-16 W4A4) or FP8.
"""
import argparse
import copy
import json
import os
import shutil
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint


def build_calib_samples(tokenizer, num_samples: int, max_len: int):
    samples = []
    # Mix of general text (wikitext) and instruction/coding chat (ultrachat) for balanced expert routing
    try:
        ds_chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for i, row in enumerate(ds_chat):
            if len(samples) >= num_samples:
                break
            msgs = row.get("messages") or []
            if not msgs:
                continue
            text = tokenizer.apply_chat_template(msgs[:4], tokenize=False, add_generation_prompt=False)
            ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids
            if ids.shape[1] >= 128:
                samples.append(ids)
    except Exception as e:
        print(f"ultrachat fallback ({e}), using wikitext")
    if len(samples) < num_samples:
        ds_wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        buf = ""
        for row in ds_wiki:
            if len(samples) >= num_samples:
                break
            buf += row["text"] + "\n"
            if len(buf) >= max_len * 4:
                ids = tokenizer(buf, return_tensors="pt", truncation=True, max_length=max_len).input_ids
                if ids.shape[1] >= 128:
                    samples.append(ids)
                buf = ""
    print(f"Prepared {len(samples)} calibration samples (max_len={max_len})")
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["nvfp4", "fp8"], required=True)
    ap.add_argument("--calib-samples", type=int, default=256)
    ap.add_argument("--calib-len", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading tokenizer & BF16 model from {args.src} (mode={args.mode})...")
    tokenizer = AutoTokenizer.from_pretrained(args.src, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.src,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=False,
    )
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s")

    samples = build_calib_samples(tokenizer, args.calib_samples, args.calib_len)

    if args.mode == "nvfp4":
        qcfg = copy.deepcopy(mtq.MAMBA_MOE_NVFP4_CONSERVATIVE_CFG)
    else:
        qcfg = copy.deepcopy(mtq.MAMBA_MOE_FP8_CONSERVATIVE_CFG)

    # Explicitly keep MoE router gates in BF16
    qcfg["quant_cfg"].append({"quantizer_name": "*mixer.gate*", "enable": False})

    def forward_loop(m):
        with torch.inference_mode():
            for idx, ids in enumerate(samples):
                m(ids.to("cuda:0"))
                if (idx + 1) % 64 == 0:
                    print(f"  calib {idx + 1}/{len(samples)} ({time.time() - t0:.1f}s)", flush=True)

    print("Running ModelOpt PTQ calibration...")
    model = mtq.quantize(model, qcfg, forward_loop=forward_loop)
    mtq.print_quant_summary(model)

    os.makedirs(args.dst, exist_ok=True)
    print(f"Exporting HF checkpoint to {args.dst}...")
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=args.dst)

    # Copy tokenizer & template assets, omit .py files and strip auto_map for zero trust_remote_code
    for fname in [
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]:
        src_f = os.path.join(args.src, fname)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(args.dst, fname))

    # Clean config.json: remove auto_map and any .py files if exported
    for pyf in os.listdir(args.dst):
        if pyf.endswith(".py"):
            os.remove(os.path.join(args.dst, pyf))
    cfg_path = os.path.join(args.dst, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        cfg.pop("auto_map", None)
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

    print(f"Done in {time.time() - t0:.1f}s -> {args.dst}")


if __name__ == "__main__":
    main()
