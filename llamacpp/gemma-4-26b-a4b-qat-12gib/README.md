# Gemma 4 26B-A4B QAT Q4_0 on llama.cpp, 12 GiB (1×32k MoE-cache)

Measured through published Keystone `0.6.0` on a physical **12 GB NVIDIA GeForce RTX 3060** using stock `llama.cpp` `1.2.0-dev` (`d5805a3`) with dynamic GPU MoE LRU caching (`--cpu-moe --moe-cache-mib 7680 --moe-cache-cpu-share 0`).

Upgrades the 12 GiB recipe from static layer offloading (`--n-cpu-moe 10`, `41.5–40.5 tok/s` context / `23.4 tok/s` C1 measured on an RTX 4090 Laptop under a 12 GiB cap) to dynamic MoE GPU caching: fits the untouched official Google QAT `Q4_0` checkpoint and a full `1×32,768` `q8_0` KV cache in **`10.1 GiB` peak VRAM** (`0.60 GiB` less than static), raising decode to **`66.2 / 68.4 / 65.1 / 59.2 / 52.4 tok/s`** across `0.5k–30k` context and **`55.3 tok/s` C1 aggregate (`58.9` per stream — `2.36×` higher aggregate vs. `23.4` static on RTX 4090 Laptop, `1.3–1.6×` context decode)** on a real 12 GB consumer card with zero quantization loss.

Other small-card tiers using the same pinned QAT checkpoint: [16 GiB 1×32k](../gemma-4-26b-a4b-qat-16gib/) · [16 GiB 8×16k](../gemma-4-26b-a4b-qat-16gib-8x16k/) · [12 GiB 8×16k](../gemma-4-26b-a4b-qat-12gib-8x16k/) · [8 GiB 1×32k](../gemma-4-26b-a4b-qat-8gib/) · [8 GiB 8×16k](../gemma-4-26b-a4b-qat-8gib-8x16k/) · [side-by-side comparison](../../comparisons/gemma-4-26b-a4b-llamacpp-small-cards/).

| | |
|---|---|
| Hardware | 1× NVIDIA GeForce RTX 3060 12 GB (SM86), x86_64 |
| Engine | `llama.cpp` `llama-server` `1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) at `d1c082be9cf3c8a514acf63b8761f4b41935842e` (`gemma-4-26B_q4_0-it.gguf`, `13.45 GiB`) |
| Context & KV | `1×32,768` tokens, `q8_0` KV cache, `--flash-attn on` |
| MoE cache | `--cpu-moe --moe-cache-mib 7680 --moe-cache-cpu-share 0` (`resources: {gpu: 10.5GiB, ram: 20GiB}`) |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 (`shardiolabs-bench 0.3.2` & `--replay-probes` contract; benchmarked under alias `gemma4-26b-12gib-moecache`); accuracy inherited from identical QAT `Q4_0` checkpoint |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-gemma-4-26b-a4b-qat-12gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/gemma-4-26b-a4b-qat-12gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/gemma-4-26b-a4b-qat-12gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-gemma-4-26b-a4b-qat-12gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/gemma-4-26b-a4b-qat-12gib/deployment.yaml
keystone start deployment gemma4-26b-12gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"gemma4-26b-12gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0 (RTX 3060 12 GB)

All benchmarks use `temperature: 0` with `--reasoning off` (matching Gemma 4's source template default).

| Metric | Value |
|---|---|
| Decode, `0.5k / 2k / 8k / 16k / 30k` prompt | **66.2 / 68.4 / 65.1 / 59.2 / 52.4** tokens/s *(vs. 41.5–40.5 static `--n-cpu-moe 10`)* |
| Prompt processing, `0.5k / 2k / 8k / 16k / 30k` | 611 / 719 / 879 / 932 / 950 tokens/s |
| TTFT, `0.5k / 2k / 8k / 16k / 30k` | 0.804 / 2.81 / 9.10 / 17.2 / 31.8 s |
| Concurrency C1 (512 tok, 5 rounds) | **55.3** tok/s aggregate (**58.9** tok/s per stream — **`2.46×`** vs. `23.4` static aggregate; TTFT p50 `0.643 s`, p95 `0.743 s`) |
| Peak GPU VRAM (`nvidia-smi`) | **10.1 GiB** (`10,355 MiB`, `0.60 GiB` lower than static) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract & accuracy

Checked 2026-12-24 through Keystone `0.6.0` with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`): `thinking_off`, `tool_call`, `json_schema`, `prefix_cache` (`99.65% / 99.60%` cached, **`25.33×`** TTFT speedup `11.86 → 0.47 s`), `28k` `long_context_retrieval` (`37.7 s`), `stop_clipping`, `branched_prefix_replay`, and `long_context_coherence` all PASS. (`thinking_on` records off-by-default under `--reasoning off`; pass `chat_template_kwargs: {"enable_thinking": true}` to enable reasoning per request.) Raw: [bench/contract/deployment.json](bench/contract/deployment.json).

Uses the identical pinned `gemma-4-26B_q4_0-it.gguf` checkpoint, `q8_0` KV cache, and `--reasoning off` policy quality-gated in [gemma-4-26b-a4b-qat-16gib](../gemma-4-26b-a4b-qat-16gib/#accuracy): **GSM8K 242/250 (96.8%, 0 truncated)**, **Tools 30/30**, **HumanEval 160/164 (97.6%, 1 truncated)**.
