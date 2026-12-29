# GLM-5.3-Flash Maya-XS IQ1_S on llama.cpp 1.2.0-dev, 80 GiB All-GPU (4×64k)

Measured through Keystone 0.6.0 on a single NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e). Keeps all 321B parameters of [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) (`Maya-XS` `IQ1_S`, 2 shards, ~58.6 GiB) plus **four 65,536-token `q8_0` KV slots** (`262,144` total context tokens) **100% GPU-resident** at **70.9 GiB** peak VRAM (`72,571 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 73GiB` clears Keystone 0.6.0's 8% standalone reserve of `73.6 GiB`), achieving **59.8–54.6 tok/s** single-stream decode across `0.5k–60k` prompts and **125 tok/s** aggregate across 4 concurrent streams (**8.5× faster single-stream** and **24× faster multi-stream** than the offloaded [64 GiB `UD-Q2_K_XL` `-cmoe` recipe](../glm-5.3-flash-q2kxl-64gib/) on the same GPU) while scoring **241/250 (96.4%)** on GSM8K and **30/30 (100%)** on tool calling.

| | |
|---|---|
| Target hardware | Single 80 GiB discrete GPU (A100-80GB / H100-80GB / RTX PRO 6000 96GB) + 8 GiB host RAM |
| Measured on | 1x NVIDIA A100-SXM4-80GB (SM80 Ampere, 80 GiB HBM2e), AMD EPYC 7742, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 595.112.13, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) at `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` (`Maya-XS`, 2 pinned shards) |
| Context & KV cache | `65,536` tokens/slot × `4` slots (`262,144` total KV), `q8_0` KV cache, `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-glm-5.3-flash-maya-xs-80gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/glm-5.3-flash-maya-xs-80gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/glm-5.3-flash-maya-xs-80gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-glm-5.3-flash-maya-xs-80gib
```

## Sizing and comparison notes

- **100% All-GPU inside 80 GiB:** Because GLM-5.3-Flash uses MLA (Multi-head Latent Attention), four full `64k` `q8_0` KV slots add very little VRAM overhead on top of the `Maya-XS` weights, landing at **70.9 GiB** (`72,405 MiB` at startup, `72,571 MiB` post-benchmark) with zero CPU/NVMe expert offload.
- **Speedup vs. offloaded `UD-Q2_K_XL` on A100-80GB:** Compared to [llamacpp/glm-5.3-flash-q2kxl-64gib](../glm-5.3-flash-q2kxl-64gib/) (`6.43–7.85 tok/s` single-stream, `5.12 tok/s` C2 aggregate, `32k` context), `Maya-XS` runs **59.8–54.6 tok/s** across `0.5k–60k`, scales cleanly to **88.9 tok/s (C2)** and **125 tok/s (C4)** aggregate, and doubles per-request context to `64k`.
- **Warm ready time:** `27 s` once weights are in the host model store (`timing.txt`).

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment glm-53-flash-maya-xs-80gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"glm-53-flash-maya-xs-80gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 27 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k prompt | **59.8 / 58.6 / 58.0 / 57.9 / 56.6 / 54.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k | **630 / 716 / 787 / 747 / 679 / 684** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k | 0.810 / 2.85 / 10.3 / 21.4 / 44.5 / 88.7 s |
| Concurrency aggregate median (1 / 2 / 4 streams, 3 rounds, 512 tok) | **57.3 / 88.9 / 125** tokens/s |
| Per-stream decode median (1 / 2 / 4 streams) | **59.3 / 47.1 / 33.3** tokens/s |
| TTFT p50 (1 / 2 / 4 streams) | 0.322 / 0.655 / 1.12 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **70.9 GiB** (`72,571 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 contract checks PASS**, **0/4** optional replay probes — `stop_clipping` returned empty reference content):

| Manifest | Thinking on | Thinking off (`always_on`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`, clean reasoning separation, no tag leak) | pass (always-on reasoning; `399`, no tag leak) | pass | pass | pass (**99.73%** cached tokens; 10.27 → 0.36 s, **28.82×** speedup) | pass at 54,120 tokens (`56k` target, TTFT 78.7 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **241/250 (96.4%)**, 2 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
