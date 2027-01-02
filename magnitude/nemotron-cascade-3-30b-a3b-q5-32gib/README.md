# Nemotron-Labs Cascade-3 30B-A3B FiskQ-Q5_0 on Native Magnitude (32 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF`](https://huggingface.co/0xref/Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-GGUF) at pinned revision `d08ccfad63207e0d19780e9dbce4535efb816114` (`Nemotron-Labs-Cascade-3-30B-A3B-FiskQ-Q5_0.gguf`, `20.32 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) with `affine-k8v4` compressed KV cache (native-only; no external Shardio KV integration).

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/nemotron-cascade-3-30b-a3b-q5-32gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `15,269–15,728` prompt tokens, `10–12`-token completions, `context_length: 20480`, `kv_codec: affine-k8v4`). Raw receipts: [`magnitude-q50.json`](bench/magnitude-q50.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** (`100%`) |
| **Cold prefill TTFT (avg)** | `1.0812 s` (`1.1292 s` on `T1`) |
| **T4 / T5 return TTFT (uncached)** | `1.0555 s` / `1.0607 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `1.0504 s` (`0` cached; every turn reported `cached_tokens = 0`) |
| **Decode throughput (`10–12`-tok completions)** | **`165.2–217.3 tok/s`** (`201.20` mean; `201.1–207.2` on `T4`/`T6`) |
| **GPU VRAM (idle → post-workload)** | `23,034 MiB` → **`23,354 MiB`** (`22.81 GiB`) |
