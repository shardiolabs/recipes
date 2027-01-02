# Qwen4-35B-A3B NVFP4 Split GGUF on Native Magnitude (36 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`magnitudedev/Qwen4-35B-A3B-GGUF`](https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF) at pinned revision `8cc98e98b3d032819822cb24e6f1c3053e81af16` (2-shard split NVFP4 GGUF, `40.87 GiB` source files per [`bench/keystone-startup.json`](bench/keystone-startup.json)) with `affine-k8v4` compressed KV cache (native-only; no external Shardio KV integration). Keystone renders repeatable `--model` flags in shard order automatically from the first shard path.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/). Reaches `85.8–166.3 tok/s` (`116.49 tok/s` mean, `139.1–139.9 tok/s` on `T4`/`T5`, `85.8–99.4 tok/s` on cold turns across `10–11`-token completions) in **`26,070 MiB`** (`25.46 GiB`) post-workload VRAM (vs stock vLLM `153.1–160.2 tok/s` and SGLang `148.6–160.5 tok/s`).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/qwen4-35b-a3b-nvfp4-36gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `14,817–15,276` prompt tokens, `10–11`-token completions, `context_length: 20480`, `kv_codec: affine-k8v4`). Raw receipts: [`magnitude-nvfp4.json`](bench/magnitude-nvfp4.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** (`100%`) |
| **Cold prefill TTFT (avg)** | `5.6829 s` (`4.4840 s` on `T1`) |
| **T4 / T5 return TTFT (uncached)** | `4.1673 s` / `4.1893 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `5.9219 s` (`0` cached; every turn reported `cached_tokens = 0`) |
| **Decode throughput (`10–11`-tok completions)** | **`85.8–166.3 tok/s`** (`116.49` mean; `139.1–139.9` on `T4`/`T5`) |
| **GPU VRAM (idle → post-workload)** | `25,320 MiB` → **`26,070 MiB`** (`25.46 GiB`) |
