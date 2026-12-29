# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) MXFP4 + MTP-3 on vLLM (96 GiB GPU)

Single-GPU `96 GiB` deployment of **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active, native MXFP4 + embedded 3-token MTP)** — [**OpenEvals Local LLM Leaderboard**](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) **#5 (`75.35` index: `71.2` DeepSWE, `79.5` Terminal-Bench 2.1)**, the highest-scoring single-GPU (`<128 GB`) model on the leaderboard — on Mistral's [`Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) vLLM fork through published **Keystone `0.6.0`**.

On an **RTX PRO 6000 Blackwell Workstation Edition (`96 GB`, SM120)** using a 2-line SM120 Humming MXFP4 dispatch patch ([`sm120-humming.patch`](sm120-humming.patch)), the full 95B MXFP4 model + 3-token MTP head + `fp8_ds_mla` KV cache loads in **`58.9 GiB` (`63.3 GB`) weights / `73.29–74.17 GiB` sampled VRAM** (`71.45 GiB` idle `nvidia-smi`, `85 s` observed warm start) at `131,072` context and `C8`, delivering **`112–133 tok/s`** single-stream decode across `0.5k–60k` (`126` @ `0.5k`, `133` @ `1k`, `112` @ `16k`, `121` @ `60k`), **`13,352 tok/s` prefill at `60k` (`4.54 s` TTFT)**, **`98.8` C1 / `410 tok/s` C8 aggregate** (`84.6 tok/s/stream`), **`245/250` (`98.0%`) GSM8K-250**, and **`30/30` (`100%`) Tools-30**.

> [!NOTE]
> **SM120 (RTX PRO 6000 / Blackwell Workstation) notes:**
> 1. **2-line Humming MXFP4 dispatch ([`sm120-humming.patch`](sm120-humming.patch)):** Upstream `Mistral5-NemoChonk-Preview` (`16916ca8d`) routes only `SM90` to Humming MXFP4 and sends all other CUDA devices (including `SM120`) to `FlashInferCuteDSLMxfp4Experts`, which only supports `SM100`/`SM103`. Applying [`sm120-humming.patch`](sm120-humming.patch) routes `SM90` and `SM120` CUDA devices through `HummingIndexedExperts` (`CLAMPED_RELU2_NO_MUL` MXFP4 MoE), unlocking SM120 cleanly. On `H200` (`SM90`) or `B200`/`B300` (`SM100`/`SM103`), no patch is needed (untested; on `80 GiB` `H100`, lower `resources.gpu` / `engine_config.memory.request` below `80GiB` as this manifest declares `86GiB`).
> 2. **`runai-model-streamer` required even on single GPU:** `fp8_scales.py` calls `runai_utils.list_safetensors`, so install `.[runai]` (or `pip install runai-model-streamer`).
> 3. **CUDA `>= 12.9` `nvcc` for `deep_gemm`:** The sparse-attention indexer (`fp8_fp4_mqa_logits`) requires `nvcc >= 12.9`. On hosts with CUDA `12.8` system toolkits, point `DG_JIT_NVCC_COMPILER` at the `nvidia-cuda-nvcc` (`13.0.88`) bundled in the vLLM venv.
> 4. **Text-only (`language_model_only: true`):** Disables the Pixtral vision encoder so precompiled `_vllm_fa2_C` vision warmup does not require a newer driver PTX toolchain than `580.65.06` (CUDA `13.0`), and keeps VRAM under `74.2 GiB`.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-nemochonk-nano-95b-a7b-mxfp4-96gib`) marked `outside_keystone`: Requires the Mistral5-NemoChonk-Preview vLLM branch build and optional SM120 patch; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-nemochonk-nano-95b-a7b-mxfp4-96gib
```

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Keystone | `0.6.0` (published `keystone-0.6.0-linux-x86_64.tar.gz`, `keystone start standalone`) |
| Engine | `vLLM` (`mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, precompiled wheel `5443de9e975463966b139b7d0432f074b3f0cfc2`, `humming-kernels 0.1.20`, `mistral_common 2.0.0rc1`) + [`sm120-humming.patch`](sm120-humming.patch) |
| Checkpoint | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` (`58.9 GiB` / `63.3 GB` MXFP4, Mistral 5 Ecosystem Open-Weight License) |
| Hardware measured | 1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB`, SM120, driver `580.65.06`, Ubuntu 24.04.3); `73.29–74.17 GiB` sampled VRAM (`71.45 GiB` idle `nvidia-smi`) |
| Context & concurrency | `131,072` context, `max_concurrent_requests: 8`, `fp8_ds_mla` KV cache, `language_model_only: true`, embedded MTP `num_speculative_tokens: 3` |
| Measured | `2026-12-25` |

## Quickstart

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview && git checkout 16916ca8d880553d3fa46e40715654c1b6d2f2c3
git apply /path/to/vllm/nemochonk-nano-95b-a7b-mxfp4-96gib/sm120-humming.patch  # SM120 GPUs only

python3 -m venv --system-site-packages /path/to/venv-nemochonk
source /path/to/venv-nemochonk/bin/activate
pip install -r requirements/build/cuda.txt
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  pip install -e '.[runai]' --no-build-isolation

# Note: registering as --name vllm replaces any existing stock vllm engine on this host;
# use a dedicated host/profile or re-register stock vllm when switching back.
keystone engine add /path/to/venv-nemochonk/bin/vllm --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-option=--tokenizer-mode \
  --approve-option=--config-format --approve-option=--load-format \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 \
  --env DG_JIT_NVCC_COMPILER=/path/to/venv-nemochonk/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc

keystone deploy model --file vllm/nemochonk-nano-95b-a7b-mxfp4-96gib/deployment.yaml --activate --wait
```

## Measured through Keystone 0.6.0

| Metric | Value |
|---|---|
| Context sweep decode (`0.5k / 1k / 2k / 4k / 8k / 16k / 30k / 60k`) | **`126 / 133 / 124 / 123 / 122 / 112 / 118 / 121 tok/s`** |
| Context sweep prefill (`0.5k / 2k / 8k / 16k / 30k / 60k`) | `817 / 2,703 / 7,632 / 10,068 / 12,076 / 13,352 tok/s` (**`2.50 s`** @ 30k, **`4.54 s`** @ 60k) |
| Workloads (`prompts-workloads.json`) `C1 / C2 / C4 / C8` aggregate | **`98.8 / 162 / 267 / 410 tok/s`** (`111 / 105 / 93.6 / 84.6 tok/s/stream`) |
| Peak GPU VRAM | **`74.17 GiB`** (`73.29 GiB` min sampled in `results.json`; `71.45 GiB` idle `nvidia-smi` and `85 s` warm start observed manually) |

Full `shardiolabs-bench` output: [bench/summary.md](bench/summary.md) · [bench/report.html](bench/report.html) · [bench/data.csv](bench/data.csv) · [bench/results.json](bench/results.json).

![Context decode speed](bench/charts/context-decode_tps.png)

![Concurrency aggregate throughput](bench/charts/concurrency-aggregate_tps.png)

## Serving Contract & Accuracy

- **Serving contract ([`bench/contract/deployment.json`](bench/contract/deployment.json)):** **`5/6` core checks PASS** (`thinking_on`, `thinking_off` with `reasoning_effort_low` answering `399`, `tool_call`, `json_schema`, and `12k` retrieval `ORBIT-9481-COBALT` in `1.35 s` TTFT PASS; `prefix_cache` failed because turn-2 answer lacked the needle and `cached_tokens` was not reported in usage, though `2.60×` TTFT speedup `1.66 s → 0.64 s` was inferred). **`6/9` probes PASS** (`stop_clipping` + all **`5/5` coding-agent tool probes PASS**; failed probes: `prestream_error_survival` returned HTTP 200 on invalid temperature, and `branched_prefix_replay` + `long_context_coherence` returned empty content after reasoning consumed the tight token budget).
- **GSM8K-250 ([`bench/accuracy/gsm8k.json`](bench/accuracy/gsm8k.json)):** **`245/250` (`98.0%`)**, `1` truncated, `0` errors.
- **Tools-30 ([`bench/accuracy/tools.json`](bench/accuracy/tools.json)):** **`30/30` (`100.0%`)**, `0` markup leaks, `0` errors.
