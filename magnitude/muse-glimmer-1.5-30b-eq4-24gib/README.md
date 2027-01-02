# Muse-Glimmer-1.5-30B EQ4 on Native Magnitude (24 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`magnitudedev/Muse-Glimmer-1.5-30B-Magnitude`](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-Magnitude) at pinned revision `ace4b7c9f36463ceee637d2dbf6bca306ad908a6` (`EQ4/Muse-Glimmer-1.5-30B-EQ4.gguf`, `12.99 GiB` on disk) with `affine-k8v4` compressed KV cache.

> Part of the [Wave 1 5-Engine + Shardio KV v0.9.1 comparison](../../comparisons/wave1-5engines-shardiokv-rtxpro6000/).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/muse-glimmer-1.5-30b-eq4-24gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Measured through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across five tenants (`12,022–12,024` prompt tokens, `context_length: 16384`, `kv_codec: affine-k8v4`). Raw receipt: [`magnitude-eq4-native.json`](bench/magnitude-eq4-native.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`7/7`** (`100%`) |
| **Cold prefill TTFT (avg)** | `4.8959 s` (`3.9915 s` on `T1`) |
| **T4 / T5 return TTFT (no external cache)** | `4.0830 s` / `9.1943 s` (`0` cached) |
| **T6 Cross-salt TTFT** | `4.0767 s` (`0` cached) |
| **Decode throughput** | `32.0–36.8 tok/s` |
| **GPU VRAM (idle → post-workload)** | `15,574 MiB` → **`16,086 MiB`** (`15.71 GiB`) |
