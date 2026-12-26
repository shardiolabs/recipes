#!/usr/bin/env python3
"""Losslessly convert BAAI/bge-m3 pytorch_model.bin -> model.safetensors and verify bit-exact parity.

Usage:
    python3 convert_bge_m3_safetensors.py --out-dir /workspace/bge-m3-safetensors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

UPSTREAM_REPO = "BAAI/bge-m3"
UPSTREAM_REV = "5617a9f61b028005a4858fdac845db406aefb181"

KEEP_FILES = [
    "config.json",
    "1_Pooling/config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--force", action="store_true", help="Overwrite an existing output directory")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        if not args.force:
            raise SystemExit(f"Refusing to overwrite existing directory {out_dir}; pass --force.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    snap = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=["pytorch_model.bin", *KEEP_FILES],
        )
    )

    for rel in KEEP_FILES:
        src = snap / rel
        if src.exists():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    bin_path = snap / "pytorch_model.bin"
    state = torch.load(bin_path, map_location="cpu", weights_only=True)
    assert isinstance(state, dict), f"Unexpected checkpoint type: {type(state)}"

    # Clone any tensors sharing underlying storage so safetensors serializes cleanly.
    seen_ptrs: set[int] = set()
    clean_state: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        t = v.contiguous()
        ptr = t.data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
        seen_ptrs.add(t.data_ptr())
        clean_state[k] = t

    st_path = out_dir / "model.safetensors"
    save_file(clean_state, str(st_path), metadata={"format": "pt"})

    # Bit-exact verification against original state_dict
    reloaded = load_file(str(st_path), device="cpu")
    assert set(reloaded.keys()) == set(state.keys()), "Key mismatch"
    max_diff = 0.0
    total_params = 0
    dtypes: dict[str, int] = {}
    for k, orig in state.items():
        got = reloaded[k]
        assert got.shape == orig.shape, f"Shape mismatch on {k}: {got.shape} vs {orig.shape}"
        assert got.dtype == orig.dtype, f"Dtype mismatch on {k}: {got.dtype} vs {orig.dtype}"
        assert torch.equal(got, orig), f"Tensor value mismatch on {k}"
        if orig.dtype.is_floating_point:
            assert torch.equal(got.view(torch.int32), orig.view(torch.int32)), f"Bit-level mismatch on {k}"
        diff = float((got - orig).abs().max().item()) if orig.numel() > 0 else 0.0
        if diff > max_diff:
            max_diff = diff
        total_params += orig.numel()
        dtypes[str(orig.dtype)] = dtypes.get(str(orig.dtype), 0) + 1
    assert max_diff == 0.0, f"Non-zero diff: {max_diff}"

    st_sha = sha256_file(st_path)
    st_bytes = st_path.stat().st_size
    summary = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REV,
        "num_tensors": len(reloaded),
        "total_params": total_params,
        "dtypes": dtypes,
        "max_abs_diff": max_diff,
        "model_safetensors_bytes": st_bytes,
        "model_safetensors_sha256": st_sha,
    }
    print(json.dumps(summary, indent=2))

    readme = f"""---
license: mit
base_model: {UPSTREAM_REPO}
tags:
  - embeddings
  - safetensors
  - sentence-transformers
  - xlm-roberta
pipeline_tag: feature-extraction
---

# BGE-M3 (Safetensors Repack)

Lossless `safetensors` repack of [`{UPSTREAM_REPO}`](https://huggingface.co/{UPSTREAM_REPO}) at pinned revision `{UPSTREAM_REV}` for dense embedding inference engines that require `.safetensors` weights.

## Verification

- **Source:** `{UPSTREAM_REPO}@{UPSTREAM_REV}` (`pytorch_model.bin`, MIT license)
- **Tensors:** `{len(reloaded)}` tensors (`{total_params:,}` parameters, dtypes: `{dtypes}`)
- **Parity:** bit-exact (`max_abs_diff == 0.0` across all `{len(reloaded)}` tensors)
- **Artifact:** `model.safetensors` (`{st_bytes:,}` bytes, SHA-256 `{st_sha}`)

Only the dense encoder weights (`model.safetensors`), tokenizer files, and pooling metadata (`1_Pooling/config.json`, `modules.json`, `sentence_bert_config.json`, `config_sentence_transformers.json`) are included. Sparse (`sparse_linear.pt`) and ColBERT (`colbert_linear.pt`) heads from the upstream repository are omitted.
"""
    (out_dir / "README.md").write_text(readme)


if __name__ == "__main__":
    main()
