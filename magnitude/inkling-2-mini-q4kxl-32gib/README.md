# Inkling-2-Mini UD-Q4_K_XL on Native Magnitude (32 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) at pinned revision `8078d149286eec7193795413b9e0643da6d11fa1` (`Inkling-2-Mini-UD-Q4_K_XL.gguf`, `16.42 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) (native-only; no external Shardio KV integration).

> Part of the [Wave 2 5-Engine + Shardio KV comparison](../../comparisons/wave2-5engines-shardiokv-rtxpro6000/). Achieves **`7/7` (`100%`) passkey recall** with **`1.57–1.67 s`** prefill (`2.1×` faster prefill than `llama.cpp`'s `3.35–3.56 s` on the identical GGUF) and `95.5–96.7 tok/s` decode (`96.14` mean across `330–491`-token completions) in **`23,514 MiB`** (`22.96 GiB`) post-workload VRAM.

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/inkling-2-mini-q4kxl-32gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

> **Sizing note:** Post-workload VRAM reached `23,514 MiB` (`22.96 GiB`), which exceeds Keystone's discrete 5% reserve budget on a `24 GiB` card; this recipe targets `32 GiB+` GPUs (`resources.gpu: 24GiB`).

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-02)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `15,359–15,816` prompt tokens, `330–491`-token completions, `context_length: 20480`). Raw receipts: [`magnitude-native.json`](bench/magnitude-native.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** |
| **Cold prefill TTFT (avg)** | `1.6158 s` |
| **T4 / T5 return TTFT (uncached)** | `1.5821 s` / `1.5896 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `1.5742 s` (`0` cached) |
| **Decode throughput (`330–491`-tok completions)** | **`95.5–96.7 tok/s`** (`96.14` mean) |
| **GPU VRAM (idle → post-workload)** | `20,372 MiB` → **`23,514 MiB`** (`22.96 GiB`) |
