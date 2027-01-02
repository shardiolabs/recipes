# Qwen3.8-27B UD-Q4_K_XL on Native Magnitude (32 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at pinned revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` (`Qwen3.8-27B-UD-Q4_K_XL.gguf`, `16.45 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) with `affine-k8v4` compressed KV cache (native-only; no external Shardio KV integration).

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). Decodes at **`114.1–164.0 tok/s`** (`139.96 tok/s` mean across `10–11`-token completions) in **`23,832 MiB`** (`23.27 GiB`) post-workload VRAM — **`1.91×` mean** over stock SGLang (`73.47` mean / `73.3–73.8 tok/s`), and **`1.55–2.78×`** across single-turn ranges versus vLLM (`59.0–59.6 tok/s`), TensorFold (`63.7–64.1 tok/s`), llama.cpp (`69.7–70.1 tok/s` steady), and SGLang (`73.3–73.8 tok/s`).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/qwen3.8-27b-q4kxl-32gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `14,806–15,265` prompt tokens, `10–11`-token completions, `context_length: 20480`, `kv_codec: affine-k8v4`). Raw receipts: [`magnitude-q4kxl.json`](bench/magnitude-q4kxl.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** (`100%`) |
| **Cold prefill TTFT (avg)** | `6.8043 s` (`5.8130 s` on `T1`) |
| **T4 / T5 return TTFT (uncached)** | `5.7968 s` / `7.1613 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `5.8102 s` (`0` cached; every turn reported `cached_tokens = 0`) |
| **Decode throughput (`10–11`-tok completions)** | **`114.1–164.0 tok/s`** (`139.96` mean; `114.1 / 155.0` on `T4`/`T5`) |
| **GPU VRAM (idle → post-workload)** | `21,970 MiB` → **`23,832 MiB`** (`23.27 GiB`) |
