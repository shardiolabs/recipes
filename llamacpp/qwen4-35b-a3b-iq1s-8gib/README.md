# Qwen4-35B-A3B UD-IQ1_S on llama.cpp, 8 GiB (fast 1×32k)

Measured through published Keystone 0.5.7 on a 16 GB RTX 4090 Laptop GPU with **8,186 MiB** pinned in a separate CUDA process (`cudaMalloc`), leaving **7,455 MiB (7.28 GiB)** of free physical VRAM before launch. Decode speed reflects this laptop's CPU RAM and GPU memory bandwidth rather than a specific physical 8 GB card's; the memory cap enforces the 8 GiB fit with ~1.0 GiB headroom for display/OS overhead on an 8 GB GPU.

Switching from static layer offloading (`--n-cpu-moe 16`, `40.5–42.9 tok/s`) to stock llama.cpp's dynamic MoE GPU LRU cache (`--cpu-moe --moe-cache-mib 4608 --moe-cache-cpu-share 0`) raises single-stream decode to **102.3–105.2 tok/s** across `0.5k–30k` context (**~2.5× faster**, **6.99 GiB** peak VRAM).

For **8 concurrent streams** under the same 8 GiB cap, see the companion [8×16k C8 recipe](../qwen4-35b-a3b-iq1s-8gib-8x16k/) (`159.2 tok/s` C8 aggregate, `6.90 GiB` peak).

> **Quality note for coding, science, and agentic workloads:** While `UD-IQ1_S` scores `243/250` on GSM8K and `29/30` on single-turn Tools, independent 5-benchmark evaluations ([Benjamin Marie / *The Kaitchup*, Dec 2026](https://kaitchup.substack.com/p/qwen4-35b-a3b-quantization-guide)) show `UD-IQ1_S` dropping steeply on hard reasoning/coding/long-horizon agentic tasks (`52.4` vs. `73.2` BF16) and generating `2.31×` as many thinking tokens (confirmed on our pinned `MMLU-Pro-140` at `99/140 = 70.7%`, `24` truncated, `mean 1,453.0` tok, [artifact](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy/mmlu_pro.json)). For single-stream 8 GiB hosts with `28 GiB` RAM prefer [llamacpp/qwen4-35b-a3b-gsq-iq3xxs-8gib](../qwen4-35b-a3b-gsq-iq3xxs-8gib/) (`GSQ-RCO IQ3_XXS`, `73.8` Kaitchup, `80.7%` MMLU-Pro-140, `6.96 GiB` peak VRAM), or on `20 GiB` RAM hosts (matching this recipe's RAM footprint) prefer [llamacpp/qwen4-35b-a3b-dondon-q2ks-8gib](../qwen4-35b-a3b-dondon-q2ks-8gib/) (`dondon Q2_K_S`, `72.4` Kaitchup, `75.0%` MMLU-Pro-140, `6.90 GiB` peak VRAM).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (8,186 MiB pinned externally → 7.28 GiB free VRAM before launch), 61 GiB RAM, x86_64 |
| System | Ubuntu 26.04.1, NVIDIA driver 620.70.10, CUDA 13.5 |
| Engine | llama.cpp `llama-server` `1.2.0-dev`, commit `5c9cd37` (`b13639`), `-DGGML_CUDA=ON` |
| Model | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at `400b9113d44de8dfb8541a690aebbeaf8f597d3b`, `UD-IQ1_S`: two shards (19.81 GiB total), the second (10.73 GiB) holding only the PLE table |
| Keystone | `0.5.7` (official `keystone-0.5.7-linux-x86_64.tar.gz`), `keystone start standalone` |
| Measured | 2026-12-23 (capped `shardiolabs-bench` & `--replay-probes` contract), 2026-12-07–08 (`UD-IQ1_S` Q8 KV accuracy) |

Fitting `UD-IQ1_S` with a full **32,768-token window** inside **6.99 GiB** of VRAM while sustaining >100 tok/s single-stream decode combines three settings:

1. `--override-tensor per_layer_token_embd.weight=CPU` keeps the 10.73 GiB PLE shard in host RAM.
2. `kv_cache_dtype: q8_0` halves KV cache VRAM (`q4_0` KV is unsupported by llama.cpp's Qwen4 FlashAttention kernels).
3. `--cpu-moe --moe-cache-mib 4608 --moe-cache-cpu-share 0` keeps routed MoE experts in host RAM and caches hot experts dynamically in a 4,608 MiB GPU LRU pool, while attention weights, shared experts, routers, compute buffers, and the 32k Q8 KV cache stay on the GPU. Host RAM reservation is `20GiB`.

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen4-35b-a3b-iq1s-8gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen4-35b-a3b-iq1s-8gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen4-35b-a3b-iq1s-8gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen4-35b-a3b-iq1s-8gib
```

## Run it

The manifest pins both shards at the commit above, so no manual download is needed: the host
downloads and verifies them into its model store (`~/models/sources`) on the first start.

```bash
keystone engine add /home/me/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file llamacpp/qwen4-35b-a3b-iq1s-8gib/deployment.yaml
keystone start deployment qwen4-35b-a3b-8gib --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b-a3b-8gib","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.5.7 (under 7.28 GiB free-VRAM cap)

| | |
|---|---|
| Decode, 0.5k / 2k / 8k / 16k / 30k prompt | **102.8 / 102.4 / 102.3 / 105.2 / 104.0** tokens/s (ranges: 99.0–107.0 / 100.1–106.7 / 100.6–106.0 / 103.1–106.2 / 103.1–105.2) |
| Prompt processing, 0.5k / 2k / 8k / 16k / 30k | 1,231 / 1,688 / 2,071 / 2,112 / 2,126 tokens/s |
| Time to first token, 0.5k / 2k / 8k / 16k / 30k | 0.420 / 1.21 / 3.93 / 7.58 / 14.22 s |
| One stream, 512 tokens (3 code prompts, `prompts-workloads.json`) | **97.8** tokens/s aggregate (95.0–99.2; **103.0** tokens/s per stream; TTFT p50 0.261 s, p95 0.272 s) |
| Peak GPU memory (`llama-server`) | **6.99 GiB** (against the 7 GiB GPU and 20 GiB RAM reserved under the 7.28 GiB ceiling) |
| Concurrency | 1 request at a time (`max_concurrent_requests: 1`, 32,768-token context) |
| Previous static `--n-cpu-moe 16` baseline (Keystone 0.2.3) | 40.5–42.9 tokens/s across 0.5k–30k (37.0 C1, 6.81 GiB) |

Full `shardiolabs-bench` output (3 runs per context point, 128 output tokens; 3 rounds at 1 stream, 512 output tokens, `temperature: 0`, thinking on): [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Single-stream decode speed by prompt length under the 8 GiB cap](bench/charts/context-decode_tps.png)

![Time to first token by prompt length under the 8 GiB cap](bench/charts/context-ttft_s.png)

## Concurrent alternative under 8 GiB

If you need multiple concurrent users on an 8 GB card, use [llamacpp/qwen4-35b-a3b-iq1s-8gib-8x16k](../qwen4-35b-a3b-iq1s-8gib-8x16k/) (`8×16k`, `--cpu-moe --moe-cache-mib 2560`, **87.6 tok/s C1 → 159.2 tok/s C8**, **6.90 GiB** peak VRAM).

## Serving contract

Checked 2026-12-23 through Keystone 0.5.7 with [verify_chat_contract.py](../../tools/chat-contract/) (`--prefix-cache-tokens 8192 --retrieval-tokens 28000 --replay-probes`) under the same 7.28 GiB free-VRAM cap.

| Manifest | Thinking on | Thinking off | Tool call | JSON schema | Cached prompt tokens, turn 2 / 3 | TTFT, cold → cached | Retrieval | Branched replay | 28k coherence | Raw |
|---|---|---|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass | pass | pass | pass | 99.7% / 99.8% | 5.51 → 0.20 s | pass at 27,849 tokens (TTFT 17.6 s) | pass (`exact_match`) | pass (`182` words, 4-gram `1.0`) | [JSON](bench/contract/deployment.json) |

- **Tool calling:** `--jinja`. A `get_weather` call returned `finish_reason: tool_calls` with valid JSON arguments.
- **Reasoning separation:** `--reasoning-format auto`. Thinking is on by default and arrives in `reasoning_content`; `content` holds only the answer.
- **Thinking off:** send `chat_template_kwargs: {"enable_thinking": false}` per request. `reasoning_content` is then empty and no thinking tags reach `content`.
- **Structured output:** a strict `json_schema` `response_format` returned a matching object.
- **Prefix caching & branched replay:** turns 2 and 3 hit `99.7% / 99.8%` on an 8.1k-token shared prefix, and truncating a divergent branch back to the shared prefix produced exact greedy parity (`exact_match: true`).
- **Optional probes (`3/4` pass):** `stop_clipping`, `branched_prefix_replay`, and `long_context_coherence` pass; `prestream_error_survival` fails as expected on `llama-server`, which clamps `temperature: -5.0` to greedy and returns HTTP 200 instead of 400.
- With thinking off, `UD-IQ1_S` answered `19 * 21` with `401` (correct: 399); with thinking on it answered `17 * 23` correctly. Keep thinking on for arithmetic at this quant.

## Sampling

The manifest sets no sampler flags, so llama.cpp defaults apply unless the request overrides
them. Recommended per-request sampling for this model: `temperature: 1.0`, `top_p: 0.95`,
`top_k: 20`. The measurements on this page use `temperature: 0`.

## Accuracy

This recipe serves the exact same `UD-IQ1_S` GGUF checkpoint (`400b9113`) and `kv_cache_dtype: q8_0` setting evaluated in the [12 GiB recipe](../qwen4-35b-a3b-iq1s-12gib/#accuracy), differing only in MoE expert placement (`--cpu-moe --moe-cache-mib 4608`). Scores below are inherited from the 12 GiB evaluation on `llama.cpp 8b8662c` (not re-measured on `5c9cd37` / `--moe-cache-mib`; `temperature: 0`, 2,048-token cap):

- **Q8_0 KV (`UD-IQ1_S`, C8):** GSM8K **243/250 (97.2%)**, tool-call checks **29/30** ([12 GiB accuracy JSON](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy-q8_0.json)).
- **F16 KV (`UD-IQ1_S`, C1):** GSM8K **244/250 (97.6%)**, tool-call checks **29/30** ([12 GiB F16 JSON](../qwen4-35b-a3b-iq1s-12gib/bench/accuracy.json)).
