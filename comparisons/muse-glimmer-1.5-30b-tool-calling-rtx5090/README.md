# Muse-Glimmer-1.5-30B Tool Calling — Before vs After Verification (RTX 5090)

Live controlled ablation of **Muse-Glimmer-1.5-30B NVFP4** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0abc62ea899ac715f7d9ad29517b203604` + DFlash-2 assistant @ `29586efd3008f8df8f0c6fd573ec283e3cd85e43`, `nvfp4_swa_fp8` KV cache, `--language-model-only`) on **1× NVIDIA GeForce RTX 5090 32 GB** (`vllm 0.36.0rc1.dev494+g3f8ad8ccd`, `vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`, `2026-12-21`).

**Key takeaway:** Standard tool benchmarks (`get_weather` contract and canonical **Tools-30**) scored **`100%` (`30/30`) on every configuration** — hiding severe coding-agent failures. Switching from legacy Python `muse_glimmer` to vLLM's unified **`muse`** parser and pairing it with our hardened coding-agent [`chat_template.jinja`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/chat_template.jinja) lifts our 24-case coding-agent tool suite from **`17/24` (`70.8%`) → `23/24` (`95.8%`)** (**`100%` of every parser and template failure class eliminated**) while **reducing** average tool-turn latency (`0.234 s → 0.221 s`) and cutting parallel-call planning overhead by **`56%`** (`1.422 s` / `335` reasoning tokens → `0.626 s` / `112` reasoning tokens).

![Muse-Glimmer-1.5-30B Tool Calling Before vs After (Dark)](charts/before-after-dark.png)

## 1. Headline Before vs After Matrix (Live RTX 5090)

All four runs used the identical NVFP4 checkpoint, DFlash-2 drafter (`15` speculative tokens), `nvfp4_swa_fp8` KV cache (`281,382` tokens), and deterministic `temperature=0, reasoning_effort=low` evaluation settings.

| Run | Frontend & Parser | Chat Template | 24-Case Coding Suite | String-Typed JSON/Scalars | Special-Token `edit_file` | Extended Probes (`--tool-probes`) | Canonical Tools-30 | Avg Latency / Case | Parallel Stream Probe |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| **BEFORE** (`run2`) | Python (`VLLM_USE_RUST_FRONTEND=0`) · `muse_glimmer` | Official | **17 / 24 (`70.8%`)** | **0 / 5 (`0%`)** | **FAIL** (`< \|thought\|>`) | **4 / 5** | 30 / 30 (`100%`) | `0.234 s` | `1.422 s` (`335` r-tok) |
| **Parser Fix** (`run3`) | Python (`VLLM_USE_RUST_FRONTEND=0`) · **`muse`** | Official | **22 / 24 (`91.7%`)** | **5 / 5 (`100%`)** | **FAIL** (`< \|thought\|>`) | **5 / 5** | 30 / 30 (`100%`) | `0.244 s` | `0.848 s` (`176` r-tok) |
| **Rust Default** (`run1`) | Rust (`frontend=rust`) · `muse.rs` | Official | **22 / 24 (`91.7%`)** | **5 / 5 (`100%`)** | **FAIL** (`< \|thought\|>`) | **5 / 5** | 30 / 30 (`100%`) | `0.230 s` | `1.236 s` (`243` r-tok) |
| **AFTER (New Recipe)** (`run4`) | Rust (`frontend=rust`) · **`muse`** | **Hardened coding** | **23 / 24 (`95.8%`)*** | **5 / 5 (`100%`)** | **PASS** (exact match) | **5 / 5** | 30 / 30 (`100%`) | **`0.221 s`** | **`0.626 s`** (`112` r-tok) |

*\*The single remaining non-pass across all four runs (`bare_turn1_edit`) is not a parser or template bug: when asked to edit `src/settings.py` without having read it first, the model responsibly emitted a valid `read(path="src/settings.py")` call. Across all 23 parser- and template-sensitive targets, **Run 4 achieved `23/23` (`100%`)**, and `reasoning_effort: "none"` returned **HTTP `200`** (`"42"`) instead of raising a Jinja `TemplateError`.*

![Muse-Glimmer-1.5-30B Tool Calling Category Breakdown (Dark)](charts/category-breakdown-dark.png)

## 2. Three Concrete Failure Modes Proven Live

### Failure Mode 1 — String-Typed JSON & Scalar Coercion (`0/5 → 5/5`)
In vLLM's Python frontend (`VLLM_USE_RUST_FRONTEND=0`, including `0.36.0rc1.dev494+g3f8ad8ccd`), `MuseGlimmerToolParser` still hardcodes `_preserve_string_parameters = False`. Every ATEM `<atem:parameter>` value is passed through `json.loads()` without checking the tool's JSON Schema:

| Case | Schema Type | BEFORE (`Python muse_glimmer`) | AFTER (Unified `muse`) |
|---|---|---|---|
| `write_file("package.json", ...)` | `"string"` | **FAIL** — coerced to Python `dict` | **PASS** — preserved as `str` |
| `write_file("tsconfig.json", ...)` (stream) | `"string"` | **FAIL** — coerced to Python `dict` | **PASS** — preserved as `str` |
| `lookup_postal_code("90210", "US")` | `"string"` | **FAIL** — coerced to `int` `90210` | **PASS** — preserved as `"90210"` |
| `set_env_var("FEATURE_FLAG", "true")` | `"string"` | **FAIL** — coerced to `bool` `True` | **PASS** — preserved as `"true"` |
| `set_env_var("ALLOWED_ORIGINS", '["..."]')` | `"string"` | **FAIL** — coerced to `list` | **PASS** — preserved as JSON `str` |

**Important vLLM frontend discovery:** On `vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`, vLLM auto-selects `frontend=rust` by default, which routes `muse_glimmer` through Rust `muse.rs` (avoiding `_preserve_string_parameters = False`), whereas Python frontend deployments (`VLLM_USE_RUST_FRONTEND=0` or older vLLM builds such as `1bd35fc70`) execute the legacy Python `MuseGlimmerToolParser`. Explicitly configuring `reasoning_parser: muse` and `tool_call_parser: muse` fixes **both** Python and Rust frontends uniformly (and on `1bd35fc70`, also fixes dropped `to=commentary`, parallel-call `rfind` drops, and `reasoning_tokens: 0`).

### Failure Mode 2 — Destructive `esc()` in Official `chat_template.jinja` (`FAIL → PASS`)
The official `chat_template.jinja` replaces **every** `<|` with `< |`, `<image>` with `< image>`, and `<video>` with `< video>` across all `user` prompts, `<tool_output>` tool results, and assistant messages. When a coding agent reads a file containing `TAGS = ("<|thought|>", "<image>")` and calls `edit_file`:

- **Official template (`run1`, `run2`, `run3`):** Model receives `TAGS = ("< |thought|>", "< image>")` and emits:
  ```json
  {"old_string": "TAGS = (\"< |thought|>\", \"< image>\")", "new_string": "TAGS = (\"< |thought|>\", \"< image>\", \"< |channel|>\")"}
  ```
  → **Guaranteed `old_string not found` edit failure** in real coding harnesses.
- **Hardened coding template (`run4`, [`chat_template.jinja`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/chat_template.jinja)):** Escapes **only Muse's 10 actual special control tokens** (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<|begin_of_text|>`, `<|end_of_text|>`, `<|patch|>`, `<|image|>`, `<|video|>`, `<|finetune_right_pad|>`). Model emits exact untouched strings:
  ```json
  {"old_string": "TAGS = (\"<|thought|>\", \"<image>\")", "new_string": "TAGS = (\"<|thought|>\", \"<image>\", \"<|channel|>\")"}
  ```

### Failure Mode 3 — Dotted Few-Shot Examples & Client Compatibility
- **Lower reasoning overhead on bare tools:** Replacing hardcoded `example_tool_name_1.example_function_name_1` examples with bare `example_function_name_1` when no `namespace` tools are declared reduced the `tool_stream_parallel` probe from `1.236 s` (`243` reasoning tokens) to **`0.626 s`** (`112` reasoning tokens) on the same Rust frontend (`run1` → `run4`) — and from `1.422 s` (`335` reasoning tokens) end-to-end vs the Python `muse_glimmer` baseline (`run2` → `run4`), with `0.221 s` average latency across the 24-case suite.
- **Client compatibility:** Mapping `reasoning_effort: "none"` / `"minimal"` to `"low"` returned **HTTP `200`** (`"42"`) in Run 4 instead of crashing with Jinja `TemplateError`; honoring `tool_choice: "none"` and stripping stale `reasoning_content` prior to the latest `user` message protects the 2,048-token sliding-window layers across long sessions.

## 3. Cross-Engine Action Summary

| Engine | Root Cause | Action |
|---|---|---|
| **vLLM** | Legacy Python `muse_glimmer` (`_preserve_string_parameters = False`, pre-1.5 `to=commentary` drop, `rfind` parallel drop) + official template `esc()` | Deploy the new coding-agent recipe [`vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/) (`reasoning_parser: muse`, `tool_call_parser: muse`, hardened `chat_template.jinja`). |
| **`llama.cpp`** | At `b4db4ebf8`, `common/chat.cpp` routes 1.5 (`to=commentary`) to `muse-spark.cpp` → HTTP 500 `unparsed peg-native output` (`#35250`, `#35402`). | Cherry-pick `5e6424ef90` (PR `#35283`, unified token-aware `common/parsers/muse.cpp`) onto the `b4db4ebf8` + `#35154` build; A/B test `--spec-draft-n-max 6` / no drafter if `#35393` appears. |
| **SGLang** | `MuseGlimmerDetector` at `fcc3f24381` silently drops unregistered/doubled bare tool names, unconditionally `json.loads()` string params, and can swallow 0-arg calls on omitted `<\|eom\|>`. | Set `SGLANG_FORWARD_UNKNOWN_TOOLS=1` immediately; patch `muse_glimmer_detector.py` / `reasoning_parser.py` for schema-aware string preservation, head-prefix normalization, and header-terminated reasoning. |

## 4. Reproduction & Raw Artifacts

- **New coding-agent recipe:** [`vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/`](../../vllm/muse-glimmer-1.5-30b-nvfp4-32gib-coding/)
- **Reproducible 24-case stress script:** [`eval_coding_tools.py`](eval_coding_tools.py)
- **Extended contract harness:** `tools/chat-contract/verify_chat_contract.py --tool-probes`
- **Raw live RTX 5090 JSON outputs:** [`results/`](results/) (`run1_rust_muse_glimmer/`, `run2_python_muse_glimmer/`, `run3_python_muse/`, `run4_muse_hardened_tpl/`)
- **Branded X charts (1600×900 dark & light):** [`charts/before-after-dark.png`](charts/before-after-dark.png), [`charts/before-after-light.png`](charts/before-after-light.png), [`charts/category-breakdown-dark.png`](charts/category-breakdown-dark.png), [`charts/category-breakdown-light.png`](charts/category-breakdown-light.png) (regenerable via `uv run --with matplotlib --with pillow --with numpy python3 make_charts.py`).
