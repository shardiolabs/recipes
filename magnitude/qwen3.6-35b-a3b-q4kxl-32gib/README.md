# Qwen3.6-35B-A3B UD-Q4_K_XL on Native Magnitude (32 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) at pinned revision `a483e9e6cbd595906af30beda3187c2663a1118c` (`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, `20.82 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) (native-only; no external Shardio KV integration).

> Part of the [Wave 2 5-Engine + Shardio KV comparison](../../comparisons/wave2-5engines-shardiokv-rtxpro6000/). Decodes at **`270.6–277.2 tok/s`** (`275.44` mean across `322–442`-token completions, **`7/7` passkey**) in **`25,252 MiB`** (`24.66 GiB`) post-workload VRAM — `+35%` faster decode than steady `llama.cpp` (`196.4–210.2 tok/s`) on the identical GGUF file.

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/qwen3.6-35b-a3b-q4kxl-32gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-02)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `14,804–15,263` prompt tokens, `322–442`-token completions, `context_length: 20480`). Raw receipts: [`magnitude-native.json`](bench/magnitude-native.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** |
| **Cold prefill TTFT (avg)** | `1.4801 s` |
| **T4 / T5 return TTFT (uncached)** | `1.3827 s` / `1.3721 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `1.3807 s` (`0` cached) |
| **Decode throughput (`322–442`-tok completions)** | **`270.6–277.2 tok/s`** (`275.44` mean) |
| **GPU VRAM (idle → post-workload)** | `22,648 MiB` → **`25,252 MiB`** (`24.66 GiB`) |
