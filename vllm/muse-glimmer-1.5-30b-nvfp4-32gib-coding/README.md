# Muse-Glimmer-1.5-30B NVFP4 + DFlash-2 on vLLM — Coding-Agent Tool-Calling Recipe (32 GiB Blackwell)

Coding-agent hardened `32 GiB` Blackwell deployment of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache 2.0) on **vLLM** (`0.36.0rc1.dev494+g3f8ad8ccd` / `vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`) with **DFlash-2 speculative decoding**, **`nvfp4_swa_fp8` KV cache**, vLLM's **unified `muse` state-machine parser**, and a **coding-agent hardened [`chat_template.jinja`](chat_template.jinja)**.

On a single NVIDIA GeForce RTX 5090 `32 GB`, switching from legacy `muse_glimmer` (`Python` frontend) to the unified `muse` parser + [`chat_template.jinja`](chat_template.jinja) lifts our 24-case coding-agent tool-calling stress suite from **`17/24` (`70.8%`) → `23/24` (`95.8%`)** (`100%` across every parser and template failure class) while reducing average latency per tool turn (`0.234 s → 0.221 s`) and cutting parallel-call planning overhead (`1.422 s` / `335` reasoning tokens → `0.626 s` / `112` reasoning tokens).

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/vllm-muse-glimmer-1.5-30b-nvfp4-32gib-coding`) marked `outside_keystone`: Requires the vLLM muse-glimmer container/dev build plus local chat template and drafter paths; follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-vllm --path vllm
keystone bundle show shardio-vllm/shardio/vllm-muse-glimmer-1.5-30b-nvfp4-32gib-coding
```

## What This Recipe Fixes vs Stock Muse-Glimmer

| Layer | Stock Failure Mode | Fix in This Recipe | Measured Result (RTX 5090) |
|---|---|---|---|
| **Tool & reasoning parser** | Python `muse_glimmer` sets `_preserve_string_parameters = False`, coercing `"type": "string"` JSON (`package.json`, `tsconfig.json`), numeric strings (`"90210"`), booleans (`"true"`), and JSON arrays into dicts/ints/bools/lists. | Uses vLLM's unified `muse` parser (`reasoning_parser: muse`, `tool_call_parser: muse` via `vllm/parser/muse.py` / Rust `muse.rs`), which preserves string schemas via `ParameterTypesCache`, surfaces `to=commentary`, normalizes doubled bare names, and counts `reasoning_tokens`. | String-typed JSON/scalar args: **`0/4 → 4/4`** (`0/5 → 5/5` incl. JSON-array string); extended tool probes: **`4/5 → 5/5`** |
| **Chat template `esc()`** | Official `chat_template.jinja` rewrites every `<\|` → `< \|`, `<image>` → `< image>`, and `<video>` → `< video>` inside `<tool_output>`, causing `edit_file` to pass corrupted `old_string` values on LLM/HTML/multimodal codebases. | [`chat_template.jinja`](chat_template.jinja) escapes **only Muse's 10 actual special control tokens** (`<\|start\|>`, `<\|message\|>`, `<\|eom\|>`, `<\|eot\|>`, `<\|begin_of_text\|>`, `<\|end_of_text\|>`, `<\|patch\|>`, `<\|image\|>`, `<\|video\|>`, `<\|finetune_right_pad\|>`), leaving `<\|thought\|>`, `<\|channel\|>`, `<image>`, and `<video>` intact. | Special-token `edit_file` round-trip: **`FAIL → PASS`** (exact `old_string` match) |
| **Few-shot tool style & Turn-1 overhead** | Official template hardcodes dotted `example_tool_name_1.example_function_name_1` examples even when only bare OpenAI functions (`read`, `bash`, `edit`, `grep`) are declared. | Dynamically matches few-shot examples to bare function names (`example_function_name_1`) when no `namespace` tools are present. | Parallel streaming probe dropped from `1.236 s` (`243` reasoning tok) on the same Rust frontend (`1.422 s` / `335` tok on Python baseline) to **`0.626 s`** (`112` reasoning tok) |
| **Client compatibility** | Official template ignores `tool_choice: "none"` and `parallel_tool_calls: false`, crashes with Jinja `TemplateError` on `reasoning_effort: "none"` / `"minimal"`, retains stale `reasoning_content` across prior user turns, and omits `<\|eot\|>` on thinking-only truncated turns. | Honors `tool_choice: "none"` and `parallel_tool_calls: false`, maps `none`/`minimal` effort safely to `low`, strips stale reasoning prior to the latest `user` message, and closes thinking-only turns cleanly. | `reasoning_effort: "none"` returns **HTTP `200`** cleanly (`"42"`) instead of HTTP `400` |

## Exact Pins & Hardware

| Field | Value |
|---|---|
| Engine | `vLLM` `0.36.0rc1.dev494+g3f8ad8ccd` (`vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`), CUDA `13.0` image on CUDA `13.2` host, SM120 |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` (`16.21 GiB`, Apache 2.0) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43` (`1.74 GiB`, Apache 2.0) |
| Parsers & template | `reasoning_parser: muse`, `tool_call_parser: muse`, `--chat-template chat_template.jinja` |
| Hardware measured | 1× NVIDIA GeForce RTX 5090 `32 GB` (`281,382` GPU KV tokens = `2.15×` at `131,072` ctx in `7.57 GiB` `nvfp4_swa_fp8`, `gpu_memory_utilization=0.88`) |
| Measured | `2026-12-21` |

## Quickstart

### Keystone deployment

```bash
# 1. Download the pinned DFlash-2 assistant drafter
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir /home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. Register vLLM with approvals for --speculative-config and --chat-template
keystone engine add /path/to/vllm-muse --name vllm --deep-park disabled \
  --approve-option=--speculative-config --approve-path /home/me/drafters \
  --approve-option=--chat-template --approve-path /home/me/recipes/vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding \
  --env MAX_JOBS=8 --env FLASHINFER_NVCC_THREADS=1 \
  --env VLLM_ENGINE_READY_TIMEOUT_S=900 --env VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0

# 3. Update /home/me paths in deployment.yaml, then deploy
keystone deploy model \
  --file vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/deployment.yaml --activate --wait
```

### Direct `vllm serve` (Docker / container)

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --served-model-name muse-glimmer-coding \
  --kv-cache-dtype nvfp4_swa_fp8 \
  --language-model-only \
  --max-model-len 131072 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice \
  --reasoning-parser muse \
  --tool-call-parser muse \
  --chat-template vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/chat_template.jinja \
  --speculative-config '{"method":"dflash","model":"/home/me/drafters/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15}'
```

### Recommended Coding-Agent Client Sampling

- **Interactive coding sessions:** `temperature: 1.0` (or `0.6` for lower variance), `top_p: 0.95`, `top_k: 64`, `repetition_penalty: 1.0`. Never set `repetition_penalty > 1.0` — Muse-Glimmer copies code verbatim from `to=self` into `<atem:parameter>` blocks, so repetition penalties mutate paths, identifiers, and tags.
- **Reasoning effort:** `low` or `medium` for fast repository reads and searches; `high` for code edits and test verification.

## Measured Verification Results

Verified live on 1× NVIDIA GeForce RTX 5090 `32 GB` (`2026-12-21`, `temperature=0`, `reasoning_effort=low`). Raw JSON artifacts live in [bench/contract.json](bench/contract.json), [bench/coding_tools.json](bench/coding_tools.json), and [bench/tools.json](bench/tools.json).

| Suite | Result | Notes |
|---|---:|---|
| **Canonical Tools-30** (`eval_accuracy.py --tasks tools`) | **30 / 30 (`100%`)** | `0` errors, `0` truncations, `0` markup leaks |
| **Extended Tool Probes** (`verify_chat_contract.py --tool-probes`) | **5 / 5 (`100%`)** | String-JSON `package.json`, streaming parallel calls (`0.626 s`), 0-arg tool, multi-turn round-trip, `tool_choice="none"` |
| **Coding-Agent Stress Suite** (`eval_coding_tools.py`, 24 cases) | **23 / 24 (`95.8%`)** | `100%` on string-JSON/scalars (`4/4`), streaming parallel (`4/4`), commentary + `reasoning_tokens` (`4/4`), edge/multi-turn (`4/4`), complex code/schema (`4/4`); `0.221 s` avg latency (`bare_turn1_edit` chose to `read` `src/settings.py` first) |
| **`reasoning_effort: "none"` compatibility** | **HTTP `200`** | Mapped cleanly to `low` (`"42"`); official template raises Jinja `TemplateError` |

See the full four-configuration Before vs After study and charts in [comparisons/muse-glimmer-1.5-30b-tool-calling-rtx5090](../../comparisons/muse-glimmer-1.5-30b-tool-calling-rtx5090/).
