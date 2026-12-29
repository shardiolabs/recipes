# Hy4.1-Flash INT4 + DFly2.1 on vLLM (1× H200 141 GB, 131k, C8)

Measured through Keystone 0.6.0 on a single NVIDIA H200 SXM (141 GB / 140.4 GiB HBM3e, SM90 Hopper) with 2.0 TiB host RAM. Serves the full 220B-total / ~12B-active multimodal **Hy4.1-Flash** LatentMoE + 63.5B Engram + SigLIP2 ViT + **DFly2.1 speculative drafter** ([`tencent/Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4)) on a **single GPU (`TP=1`)** by offloading the 127 GB Engram table to host CPU RAM (`EngramConfig(cpu_offload=True)`, `+130.9 GiB` host RAM) while keeping all `93.23 GiB` of INT4/FP8 backbone weights, **`1,180,053` KV cache tokens (`9.00× 131k` concurrency)**, and FULL `DFly2.1` CUDA graphs (`k=7`, up to `C8`) in **`125.79 GiB`** peak VRAM (`128,807 MiB` `nvidia-smi`). Delivers **176 → 202 → 146 tok/s** single-stream decode across `0.5k–110k` prompts (**`17,181 tok/s`** prefill / **`6.45 s` TTFT** at `110k`), **`479 tok/s`** aggregate at `C8` (`76.3 tok/s` per stream), **GSM8K-250 239/250 (95.6%)**, and **Tools-30 28/30 (93.3%)**.

| | |
|---|---|
| Target hardware | Single 141 GB (140.4 GiB) H200 SXM (or B200/B300) + `>=180 GiB` host RAM *(for CPU-offloaded Engram)* |
| Measured on | 1× NVIDIA H200 (`143,771 MiB` HBM3e), Intel Xeon Platinum 8570 (224 vCPUs), 2.0 TiB RAM, x86_64 |
| System | Ubuntu 22.04 LTS (kernel `5.15.0-202-generic`), NVIDIA driver `595.112.07`, CUDA 13.0 runtime |
| Engine | `vllm 0.1.dev28226+gfb3ddf7fb.d20261222.cu130` (`vllm/vllm-openai:hy41-flash` image wrapped in `/opt/vllm-ks` venv) |
| Model | [`tencent/Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4) at `511b3709fccd1889fbc2f5abb8b957fbdbaf1872` (`200.60 GiB` on disk, Tencent Hy License) |
| Speculative decoding | Bundled **DFly2.1** (`--speculative-config '{"num_speculative_tokens":7,"method":"dfly"}'`, FULL CUDA graphs up to 8 requests; `166,047 / 508,641` = `32.6%` accept rate across `72,663` drafts, `~3.29` mean tokens/step) |
| Topology & KV cache | `TP=1`, `131,072` context, `8` concurrent streams, `24 GiB` KV cache (`1,180,053` tokens = `9.00× 131k`), `--attention-backend FLASHMLA_SPARSE`, multimodal vision ON (`--limit-mm-per-prompt '{"image":4,"video":0}'`) |
| Parsers | `reasoning_parser: hy_v4`, `tool_call_parser: hy_v4` |
| Keystone | `0.6.0`, `keystone start standalone --trust-remote-code true` |
| Measured | 2026-12-26 |

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-hy4.1-flash-int4-1xh200`) marked `outside_keystone`: Requires the vllm/vllm-openai:hy41-flash dev build wrapped into a venv; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-hy4.1-flash-int4-1xh200
```

## Compatibility and sizing notes

- **Single-GPU `TP=1` fit via CPU-offloaded Engram:** `vllm/vllm-openai:hy41-flash` defaults to `EngramConfig(cpu_offload=True)`, keeping the 127 GB Engram tables in host RAM (`+130.9 GiB` RAM) and only `93.23 GiB` of INT4/FP8 weights + `24 GiB` KV + CUDA graphs on GPU (`123,289 MiB` startup → `128,807 MiB` / `125.79 GiB` post-benchmark VRAM).
- **Required engine environment variables:**
  - `VLLM_DISABLED_KERNELS=CutlassW4A8LinearKernel` — required on Hopper (`H200`) to avoid image-input kernel hangs.
  - `VLLM_DEEP_GEMM_WARMUP=skip` — skips the ~20-minute 6,668-kernel DeepGEMM upfront warmup, cutting warm startup to `~336 s` (`5m 36s`) and compiling DeepGEMM kernels on first hit per prefill bucket. Run one short warmup pass across prompt lengths before latency-sensitive serving if you skip upfront warmup.
- **Wrapping the system-installed container vLLM for Keystone `0.6.0`:** Create a `--system-site-packages` venv (`/opt/vllm-ks`), copy (`cp -a`, not symlink) `vllm` and `vllm*.dist-info` from `/usr/local/lib/python3.12/dist-packages/` into `/opt/vllm-ks/lib/python3.12/site-packages/`, and copy `/usr/local/bin/vllm` to `/opt/vllm-ks/bin/vllm` with shebang `#!/opt/vllm-ks/bin/python3`.
- **Thinking-off syntax on vLLM:** Pass `"chat_template_kwargs": {"reasoning_effort": "no_think"}` rather than top-level `"reasoning_effort": "no_think"` (vLLM validates top-level `reasoning_effort` strictly against OpenAI's `'none'|'minimal'|'low'|'medium'|'high'|'xhigh'|'max'` enum).

## Run it

```bash
keystone engine add /opt/vllm-ks --name vllm \
  --env VLLM_DISABLED_KERNELS=CutlassW4A8LinearKernel \
  --env VLLM_DEEP_GEMM_WARMUP=skip \
  --approve-option=--speculative-config \
  --approve-option=--attention-backend \
  --approve-option=--limit-mm-per-prompt \
  --approve-option=--enable-expert-parallel \
  --approve-option=--enable-prefix-caching \
  --approve-option=--enable-prompt-tokens-details
keystone deploy model --file deployment.yaml
keystone start deployment hy41-flash-int4-vllm-1xh200 --wait
```

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/chat/completions -H @- \
  -H 'content-type: application/json' \
  -d '{"model":"hy41-flash-int4-vllm-1xh200","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"reasoning_effort":"no_think"}}' <<< "Authorization: Bearer $KEY"
```

## Measured through Keystone 0.6.0

All benchmarks use `temperature: 0`. Context rows report 3-request medians (128 output tokens); concurrency rows report 5-round medians (512 output tokens).

| | |
|---|---|
| Warm ready time *(cached weights, `VLLM_DEEP_GEMM_WARMUP=skip`)* | `336 s` (`5m 36s`, measured on warm restart) |
| Decode median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k prompt | **176 / 164 / 180 / 173 / 169 / 202 / 146** tokens/s |
| Prompt processing median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | **828 / 3,225 / 11,869 / 16,601 / 17,106 / 17,175 / 17,181** tokens/s |
| Time to first token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 0.614 / 0.630 / 0.672 / 0.961 / 1.76 / 3.52 / **6.45** s |
| Time per output token median, 0.5k / 2k / 8k / 16k / 30k / 60k / 110k | 5.67 / 6.08 / 5.55 / 5.79 / 5.93 / 4.96 / 6.85 ms |
| Concurrency aggregate median (1 / 2 / 4 / **8** streams, 5 rounds, 512 tok) | **135 / 220 / 332 / 479** tokens/s |
| Per-stream decode median (1 / 2 / 4 / **8** streams) | **140 / 133 / 101 / 76.3** tokens/s |
| TTFT p50 (1 / 2 / 4 / 8 streams) | 0.147 / 0.286 / 0.341 / 0.538 s |
| Peak sampled GPU VRAM (`bench/results.json`) | **125 GiB** (`123,289 MiB` startup → `128,807 MiB` / `125.79 GiB` post-benchmark `nvidia-smi`, `+130.9 GiB` host RAM) |
| DFly2.1 speculation *(observed from vLLM `/metrics` after the run; `results.json` leaves `draft_acceptance: null` for `dfly`)* | `166,047` accepted / `508,641` drafted (**`32.6%`** across `72,663` drafts, `k=7`) |

Full `shardiolabs-bench 0.3.2` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

![Context decode speed](bench/charts/context-decode_tps.png)

## Serving contract & vision verification

Checked 2026-12-26 through Keystone 0.6.0 with [verify_chat_contract.py](../../tools/chat-contract/) (`--thinking-off-mode reasoning_effort_no_think --prefix-cache-tokens 8192 --retrieval-tokens 110000 --replay-probes --tool-probes`): **4/6** core checks pass (`1` unsupported), **4/9** probes pass.

| Manifest | Thinking on | Thinking off | Tool call | JSON schema | Prefix cache (cold → cached) | Retrieval | Raw |
|---|---|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | **pass** (`391`, `58` reasoning tok, zero tag leak) | unsupported via top-level `reasoning_effort: "no_think"` (HTTP 400 enum validation; use `chat_template_kwargs: {"reasoning_effort": "no_think"}`, verified `0` reasoning tok / `56 ms` TTFT in smoke test) | **pass** (`get_weather`, `hy_v4`) | **pass** (`{"name":"Capybara","score":95,"tags":["fast","calm"]}`) | fail on answer needle (`turn2_answer_has_needle: false` inside default thinking budget), **98.5%** cached (`8,192/8,317`, `0.81 → 0.28 s`, **2.94×** TTFT speedup) | **pass** at `111,716` tokens (`ORBIT-9481-COBALT`, **`9.14 s`** TTFT) | [JSON](bench/contract/deployment.json) |

Optional probes (`4/9` pass): `tool_string_json_preservation`, `tool_stream_parallel`, `tool_zero_arg`, and `tool_multiturn_roundtrip` pass; `stop_clipping`, `prestream_error_survival`, `tool_choice_none`, `branched_prefix_replay`, and `long_context_coherence` fail.

### Multimodal vision (`--limit-mm-per-prompt '{"image":4,"video":0}'`)

Verified through Keystone's `/v1/chat/completions` endpoint ([bench/contract/vision.json](bench/contract/vision.json)): **3/5 checks PASS**:
- **Contrasting colors:** PASS (`Red` in `0.259 s`, `Blue` in `0.163 s`, `111` prompt tokens)
- **Multi-image order:** PASS (`red, blue` and `blue, red` in order)
- **Image + tool calling:** PASS (`record_color({"color": "red"})`, `finish_reason: "tool_calls"`)
- **Single-turn digit OCR (`no_think`):** FAIL (`7352` exact, transposed `4271` → `2471`)
- **Mixed multimodal multi-turn:** FAIL (`4231` instead of `4271`)

## Accuracy

Run through Keystone 0.6.0 (`C8`, `temperature: 0`, `max_tokens: 4096`) using the repo's pinned [GSM8K-250 and Tools-30 suites](../../tools/chat-accuracy/):

- **GSM8K-250:** **239/250 (95.6%)**, 5 truncated, 0 errors ([bench/accuracy/gsm8k.json](bench/accuracy/gsm8k.json)).
- **Tools-30:** **28/30 (93.3%)**, 28/28 valid JSON, 28/28 right function, 28/28 required args, 1 markup leak, 0 truncated, 0 errors ([bench/accuracy/tools.json](bench/accuracy/tools.json)).
