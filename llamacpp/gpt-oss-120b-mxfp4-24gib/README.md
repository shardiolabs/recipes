# GPT-OSS-120B Native MXFP4 on llama.cpp 1.2.0-dev, 24 GiB MoE-cache (4×32k)

Measured through Keystone 0.6.0 on a single NVIDIA RTX PRO 4000 Blackwell (24 GiB GDDR7). Serves the **lossless official native MXFP4** 117B MoE checkpoint ([`ggml-org/gpt-oss-120b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF), `59.03 GiB`) on a single 24 GiB discrete GPU using dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 16384 --moe-cache-cpu-share 0`), keeping all attention/trunk weights, **four 32,768-token `q8_0` KV slots**, and `16 GiB` of hot routed experts resident in **21.1 GiB** VRAM while cold experts stream from host RAM. Hits **30.1–32.4 tok/s** single-stream decode across `0.5k–16k` (**29.2 tok/s** at `30k`) with zero quantization degradation relative to the official MXFP4 weights (`GSM8K 240/250`, `Tools 30/30` established on the identical checkpoint in [vllm/gpt-oss-120b-mxfp4-80gib](../../vllm/gpt-oss-120b-mxfp4-80gib/)).

| | |
|---|---|
| Target hardware | Single 24 GiB discrete GPU (RTX 3090 / RTX 4090 / RTX PRO 4000 Blackwell) + 68 GiB host RAM |
| Measured on | 1x NVIDIA RTX PRO 4000 Blackwell (24 GiB), AMD EPYC 7663, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 615.71.09, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`ggml-org/gpt-oss-120b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF) at `f59990363fbbb67f01bce03e5e7bf0929e3e320b` (`gpt-oss-120b-MXFP4.gguf`, `59.03 GiB`) |
| Context & KV cache | `32,768` tokens/slot × `4` slots (`131,072` total KV), `q8_0` KV cache, `--flash-attn on` |
| MoE LRU cache | `--cpu-moe --moe-cache-mib 16384 --moe-cache-cpu-share 0` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gpt-oss-120b-mxfp4-24gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gpt-oss-120b-mxfp4-24gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gpt-oss-120b-mxfp4-24gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gpt-oss-120b-mxfp4-24gib
```

## Plain MoE-cache vs. EAGLE-3 on 24 GiB

We benchmarked both the default plain MoE-cache manifest ([deployment.yaml](deployment.yaml), `4×32k`, `--moe-cache-mib 16384`) and an interactive EAGLE-3 speculative variant ([deployment-eagle3.yaml](deployment-eagle3.yaml), `1×32k`, `eagle3-gpt-oss-120b-Q8_0.gguf`, `--spec-draft-n-max 3`, `--moe-cache-mib 15360`) on the same RTX PRO 4000 Blackwell:

| Manifest | Context decode (`0.5k / 2k / 8k / 16k / 30k`) | C1 agg / per-stream | Acceptance / $\tau$ | Peak VRAM | Recommendation |
|---|---|---|---|---:|---|
| **[deployment.yaml](deployment.yaml) (plain MoE-cache, `4×32k`)** | **30.1 / 30.4 / 30.5 / 32.4 / 29.2 tok/s** | **25.0 / 27.5 tok/s** | — | 21.1 GiB | **Default (faster C1 + 4× KV slots; C2–C4 agg drops to 18.5–20.1 tok/s under MoE-cache contention)** |
| [deployment-eagle3.yaml](deployment-eagle3.yaml) (EAGLE-3, `1×32k`) | 25.9 / 25.3 / 26.2 / 24.7 / 26.4 tok/s | 16.9 / 18.3 tok/s | 47.0% / 2.40 | 19.2 GiB | Comparison only (slower under MoE offload) |

**Why plain MoE-cache wins on 24 GiB:** With only ~27% of routed experts cached in VRAM (`16 GiB` of `59 GiB`), verifying 1+3 (up to 4) candidate positions per EAGLE-3 step (`--spec-draft-n-max 3`) activates the union of experts across all candidate positions, multiplying PCIe expert misses faster than the `2.40×` token acceptance compensates. Plain autoregressive MoE-cache keeps the working expert set smaller per step and delivers **+11% to +31% higher context decode** and **+48% higher C1 aggregate throughput** while also supporting 4 concurrent `32k` slots.

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment gpt-oss-120b-mxfp4-24gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gpt-oss-120b-mxfp4-24gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **30.1 / 30.4 / 30.5 / 32.4 / 29.2** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **198 / 217 / 262 / 268 / 265** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 2.57 / 9.45 / 30.4 / 60.4 / 114 s |
| Concurrency aggregate median (1 / 2 / 3 / 4 streams, 5 rounds, 512 tok) | **25.0 / 18.8 / 20.1 / 18.5** tokens/s |
| Per-stream decode median (1 / 2 / 3 / 4 streams) | **27.5 / 10.0 / 7.06 / 4.83** tokens/s |
| TTFT p50 (1 / 2 / 3 / 4 streams) | 1.77 / 3.24 / 4.26 / 4.62 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **21.1 GiB** |

Full `shardiolabs-bench 0.3.2` output:
- Plain MoE-cache ([deployment.yaml](deployment.yaml)): [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).
- EAGLE-3 comparison ([deployment-eagle3.yaml](deployment-eagle3.yaml)): [bench-eagle3/summary.md](bench-eagle3/summary.md) · [bench-eagle3/report.html](bench-eagle3/report.html) · [bench-eagle3/results.json](bench-eagle3/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**5/6 PASS** on both manifests — `prefix_cache` fails turn-2 answer extraction after exhausting the 64-token budget inside reasoning despite 99.7% cached prompt tokens):

| Manifest | Thinking on | Thinking off (`reasoning_effort_low`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`) | pass | pass | fail (turn-2 answer exhausted 64-token budget inside reasoning despite 99.71% cached prompt tokens) | pass at `28k` target | [JSON](bench/contract/deployment.json) |
| [deployment-eagle3.yaml](deployment-eagle3.yaml) | pass | pass | pass | pass | fail (turn-2 answer exhausted 64-token budget inside reasoning despite 99.73% cached prompt tokens) | pass at `28k` target | [JSON](bench-eagle3/contract/deployment.json) |

## Accuracy

Because this recipe serves the exact native MXFP4 weights (`ggml-org/gpt-oss-120b-GGUF`) with no additional weight quantization, accuracy matches the official MXFP4 checkpoint benchmarked in [vllm/gpt-oss-120b-mxfp4-80gib](../../vllm/gpt-oss-120b-mxfp4-80gib/): **GSM8K 240/250 (96.0%)** and **Tools 30/30 (100.0%)**.
