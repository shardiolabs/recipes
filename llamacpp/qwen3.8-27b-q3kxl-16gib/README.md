# Qwen3.8-27B UD-Q3_K_XL + MTP on llama.cpp 1.2.0-dev, 16 GiB All-GPU (1×32k)

Measured through Keystone 0.6.0 on a single NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7). Keeps all 64 dense layers of [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (`UD-Q3_K_XL`), the native **MTP `Q4_0`** speculative drafter (`--spec-type draft-mtp --spec-draft-n-max 2`), and a full `32,768`-token `q8_0` KV slot **100% GPU-resident** at **14.3 GiB** VRAM (`14,654 MiB` post-benchmark `nvidia-smi`; `resources.gpu: 14.5GiB` clears Keystone 0.6.0's 8% standalone reserve of `14.7 GiB`; `7 s` warm start). Delivers **66.4–41.6 tok/s** decode across `0.5k–30k` prompts (**48.1 tok/s** C1 aggregate / **50.5 tok/s** per-stream, **65.9% MTP acceptance**, **$\tau = 2.31$**), passes **6/6 serving contract checks + 3/4 probes** (`99.73%` prefix cache, `17.03×` TTFT speedup, `28k` retrieval PASS), and scores **240/250 (96.0%)** on GSM8K and **30/30 (100.0%)** on Tools-30.

For 12 GiB consumer GPUs, see [llamacpp/qwen3.8-27b-q2kxl-12gib](../qwen3.8-27b-q2kxl-12gib/) (`10.2 GiB` VRAM, `19.7–15.6 tok/s`, `GSM8K 239/250`, `Tools 29/30`).

| | |
|---|---|
| Target hardware | Single 16 GiB consumer GPU (RTX 4060 Ti 16GB / RTX 4080 / RTX 5060 Ti 16GB / RTX 5080) + 8 GiB host RAM |
| Measured on | 1x NVIDIA GeForce RTX 5060 Ti (16 GiB), AMD EPYC 7763, x86_64 |
| System | Ubuntu 24.04.5 LTS, NVIDIA driver 620.70.06, CUDA 13.2 |
| Engine | Native `engine: llamacpp`, `llama.cpp 1.2.0-dev` (commit `d5805a3`, `-DGGML_CUDA=ON`) |
| Model | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at `4af51b3542f775b0a8e4b310bfb3f17e01c306c9` (`Qwen3.8-27B-UD-Q3_K_XL.gguf`) |
| Drafter | `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (same repo & revision; `--spec-type draft-mtp --spec-draft-n-max 2`) |
| Context & KV cache | `32,768` tokens/slot × `1` slot, `q8_0` KV cache, `--flash-attn on` |
| Keystone | `0.6.0`, `keystone start standalone` |
| Measured | 2026-12-24 |

## Quickstart (Keystone bundle)

Run the guided bundle flow (Keystone `0.7.0+`) to import `shardio/llamacpp-qwen3.8-27b-q3kxl-16gib`, plan against your host, optionally build/install and register the engine with separate confirmations, and deploy:

```bash
keystone bundle setup https://github.com/shardiolabs/recipes.git --path llamacpp/qwen3.8-27b-q3kxl-16gib
```

If you already have a compatible `llamacpp` engine registered in Keystone, you can also deploy directly from the raw URL:

```bash
keystone deploy model \
  --url https://raw.githubusercontent.com/shardiolabs/recipes/main/llamacpp/qwen3.8-27b-q3kxl-16gib/deployment.yaml \
  --activate --wait
```

Or register the engine registry once and set up by ID:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-llamacpp --path llamacpp
keystone bundle setup shardio-llamacpp/shardio/llamacpp-qwen3.8-27b-q3kxl-16gib
```

## Run it

```bash
keystone engine add /path/to/llama.cpp/build/bin/llama-server --name llamacpp
keystone deploy model --file deployment.yaml
keystone start deployment qwen38-27b-q3kxl-16gib-mtp --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"qwen38-27b-q3kxl-16gib-mtp","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":256,"temperature":0}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 3-round medians (512 output tokens).

| | |
|---|---|
| Ready time, warm *(after checkpoint download)* | 7 s |
| Decode median, 0.5k / 2k / 8k / 16k / 30k prompt | **66.4 / 56.5 / 52.6 / 45.7 / 41.6** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k | **622 / 879 / 1,002 / 982 / 921** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k | 0.810 / 2.32 / 7.96 / 16.3 / 32.7 s |
| Concurrency aggregate median (1 stream, 3 rounds, 512 tok) | **48.1** tokens/s (**50.5** per stream) |
| MTP draft acceptance / $\tau$ (1 stream) | **65.9% ($\tau=2.31$)** |
| TTFT p50 (1 stream) | 0.459 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **14.3 GiB** (`14,654 MiB` post-benchmark `nvidia-smi`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract

Checked 2026-12-24 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (**6/6 PASS**, 3/4 probes PASS):

| Manifest | Thinking on | Thinking off (`enable_thinking`) | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | pass (`391`) | pass (`399`, `reasoning_len=0`) | pass | pass | pass (**99.73%** cached tokens; 8.04 → 0.47 s, **17.03×** speedup) | pass at 27,838 tokens (`28k` target, TTFT 29.9 s) | [JSON](bench/contract/deployment.json) |

## Accuracy

Run through Keystone 0.6.0 (`temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **240/250 (96.0%)**, 4 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **30/30 (100.0%)**, 30/30 valid JSON, 30/30 right function, 30/30 required args, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
