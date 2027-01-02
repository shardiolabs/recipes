# Nemotron-3.5-Lightning-30B-A3B Q4_0 on Native Magnitude (24 GiB GPU)

Native **Keystone `>= 0.9.0`** (`engine: magnitude`, ADR 0061) recipe serving [`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) at pinned revision `75d8aba6a80eb9481ae3802f39ed8abb06d6e2e0` (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf`, `17.60 GiB` source file per [`bench/keystone-startup.json`](bench/keystone-startup.json)) (native-only; no external Shardio KV integration).

> Part of the [Wave 2 5-Engine + Shardio KV comparison](../../comparisons/wave2-5engines-shardiokv-rtxpro6000/). Decodes at **`206.8–210.8 tok/s`** (`208.93` mean across `373–512`-token completions) with **`2.10–2.14 s`** prefill in **`20,200 MiB`** (`19.73 GiB`) post-workload VRAM — outperforming same-host `llama.cpp` on both decode (`183.1–186.2 tok/s`) and prefill (`3.47–3.61 s`).

## Prerequisites (Keystone >= 0.9.0)

Build or install [`magnitude-engine`](https://github.com/magnitudedev/magnitude) (`0.1.0+1691bf50` or newer) with its sibling `runtime/` directory containing a matched `libnvrtc.so.<major>` and `libnvrtc-builtins.so.<major>.<minor>` pair, then register it with Keystone:

```bash
keystone engine add /path/to/magnitude-prefix --name magnitude
```

Deploy directly from this recipe:

```bash
keystone deploy model --file magnitude/nemotron-3.5-lightning-30b-a3b-q4-24gib/deployment.yaml --activate --wait
```

> **First-run NVRTC kernel autotuning:** On the first start for a given GPU and build fingerprint, `magnitude-engine --worker` runs NVRTC kernel autotuning and caches compiled kernels inside Keystone's private version-scoped kernel directory (`--cache-dir`). Subsequent starts reuse the cached kernels.

> **Sizing note:** The live measurement in [`bench/keystone-startup.json`](bench/keystone-startup.json) reserved `28 GiB` (`30,064,771,072` bytes) of GPU memory on the 96 GiB test host while post-workload VRAM peaked at `20,200 MiB` (`19.73 GiB`). The shipped `deployment.yaml` lowers `resources.gpu` to `22GiB` so the deployment clears Keystone's 5% discrete reserve on `24 GiB` cards (`22 GiB` reservation unmeasured separately).
>
> **Passkey note:** In the Wave 2 run (`max_tokens=512`, thinking active by default), `TENANT-B`/`E1`/`E2` completed in `373–490` tokens (`4/4` passkey) while `TENANT-A` hit the `512`-token cap mid-answer after printing `ALPHA` (`4/7` overall). Clients requesting short answers on reasoning-enabled turns should supply `max_tokens >= 1024`.

## Measured Live Results (RTX PRO 6000 Blackwell WS 96 GiB, 2027-01-01)

Single-stream (`C1`) measurement through Keystone `v0.9.0` + `magnitude-engine 0.1.0+1691bf50` across four distinct tenant prompts (`7` turns, `18,744–19,307` prompt tokens, `373–512`-token completions, `context_length: 20480`). Raw receipts: [`magnitude-native.json`](bench/magnitude-native.json), [`keystone-startup.json`](bench/keystone-startup.json).

| Metric | Measured Result |
| :--- | ---: |
| **Passkey recall** | **`4/7`** |
| **Cold prefill TTFT (avg)** | `2.1231 s` |
| **T4 / T5 return TTFT (uncached)** | `2.1253 s` / `2.1261 s` (`0` cached) |
| **T6 repeat turn TTFT (uncached)** | `2.1298 s` (`0` cached) |
| **Decode throughput (`373–512`-tok completions)** | **`206.8–210.8 tok/s`** (`208.93` mean) |
| **GPU VRAM (idle → post-workload)** | `19,882 MiB` → **`20,200 MiB`** (`19.73 GiB`) |
