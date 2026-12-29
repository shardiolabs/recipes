# Qwen4-35B-A3B EXLR8 (`k4-small`) on Tessera (`--bounded-kv merge` + `--recall-store memory`) — 1× NVIDIA DGX Spark GB10

[manifest.yaml](manifest.yaml) · [deployment.yaml](deployment.yaml) · [keystone-tessera-serve](keystone-tessera-serve) · [GB10 4-arm recall comparison](../../comparisons/long-context-recall-gb10/)

Experimental Keystone **custom engine** (Keystone custom-engine manifest mechanism, registered via `keystone engine add --custom`) recipe running [Kindling AI's Tessera](https://github.com/kindlingai/tessera) (`tessera-serve`, MIT, commit `9c903dded972b8a03fbeb6649f80803c1c56ffc7`) with `--bounded-kv merge` and `--recall-store memory` on **1× NVIDIA DGX Spark GB10** (128 GB unified memory, ARM64, SM121).

> **Note on checkpoints:** Tessera's `qwen4_exp` loader refused `RadixArk/Qwen4-35B-A3B-NVFP4` (`expected NVFP4 matrix` on unpacked per-expert `layers.0.mlp.experts.{0..255}.*` tensors). This recipe uses the native Tessera EXLR8 v2 checkpoint `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1db144d0748bc8a427abed487f0b56e9d0081715` (`k4-small` manifest: uniform 4.00 bpw K4 trellis experts + INT8 dense + 10.56 GB NF4 host PLE, ~29 GB download). Because the upstream Hugging Face repo bundles multiple quantization manifests, `deployment.yaml` references the local subset directory (`Qwen4-35B-A3B-exlr8-k4-small`) downloaded at the pinned revision below.

## Quickstart (Keystone bundle)

This recipe is packaged as a discovery bundle (`shardio/custom-qwen4-35b-a3b-tessera-bounded-kv-gb10`) marked `outside_keystone`: Uses a custom Keystone engine adapter (register via manifest.yaml and `keystone engine add --custom`); follow README.md. You can inspect its metadata and requirements from a Keystone registry:

```bash
keystone registry add https://github.com/shardiolabs/recipes.git --name shardio-custom --path custom
keystone bundle show shardio-custom/shardio/custom-qwen4-35b-a3b-tessera-bounded-kv-gb10
```

## Measured on 1× GB10 through Keystone 0.6.0

Measured on `2026-12-25 UTC` (`2026-12-24` local) on an ARM64 DGX Spark GB10 (128 GB unified memory) while another workload's llama.cpp engine (`26.5 GiB`) was resident and idle (`0%` GPU utilization). Raw benchmark JSONs are in [comparisons/long-context-recall-gb10/bench/](../../comparisons/long-context-recall-gb10/bench/).

| Metric | Value | Notes |
|---|---|---|
| Global KV cache frame | **51.2 MiB** | `Merge c_max=2624 (S=64 P=0 M=1024 W=512 H=1024, bias=1, pool=sysmem)` + QSA dense-frame override (`2048 -> 2624`) |
| Peak memory (`22k -> 251k` tokens) | **18.33 GiB GPU / 19.59 GiB RSS** | Completely flat across `22k -> 251k` real tokens (`18,757–18,771 MiB` GPU, `20,057 MiB` RSS in `arm3-merge-recall.json`) |
| Prefill throughput (`24k -> 251k`) | **2,396–2,475 tok/s** | Constant across length (`104.7 s` TTFT at `250.8k` real tokens; includes `~0.9k` injected recall tokens) |
| Loopback & auth | **Operator-verified** | Verified outside `bench/` via `ss -ltnp` (`127.0.0.1:<leased_port>`) and `/proc/<pid>/cmdline` (zero key exposed; passed via `0600` `--api-key-file`) |
| Chat contract (`verify_chat_contract.py`) | **4/6 core + 1/2 probes** | Passed: `thinking_on`, `thinking_off`, `tool_call`, `long_context_retrieval` (`28.3k`), `stop_clipping`. Failed: `json_schema` (`--guided` omitted in `manifest.yaml`; add `--guided` to enable), `prefix_cache` (`0%` at `8192`-token prefix; disabled under `--bounded-kv`), `prestream_error_survival` (accepts `temperature: -5.0` as HTTP 200) |
| Multi-turn recall (`22k -> 235k` tokens) | **23/24 substring hits** (`0` stale in `22k–171k`) | `4/4` at `22k`, `43k`, `118k`, `171k`, `235k`; `3/4` at `86k`. **Caveat:** the `235k` turn looped on self-corrections, emitted a wrong `build_sha` (`941240d`), and hit `finish_reason: "length"` (256 tokens; strict stale check beyond the 400-char preview is not verifiable from that JSON); the `118k` turn also self-corrected (`ENG-8945` -> `ENG-8295`) |
| Multi-needle interior NIAH (4 needles, `24k -> 251k`) | **6/24 (25.0%)** | `1/4` @ `24k`, `1/4` @ `46k`, `0/4` @ `92k`, `0/4` @ `126k`, `2/4` @ `183k`, `2/4` @ `251k` — see [comparison](../../comparisons/long-context-recall-gb10/) for why Keystone's opt-in router recall (Keystone PR #530 / ADR 0058, `budget_tokens: 12000`) scored **24/24 (100%)** on this lexical-anchor benchmark |

## Prerequisites

1. **Build `tessera-serve` (CUDA + guided decoding) on GB10 (ARM64):**

   ```bash
   git clone https://github.com/kindlingai/tessera
   cd tessera
   git checkout 9c903dded972b8a03fbeb6649f80803c1c56ffc7
   cargo build --locked --release -p tessera-serve --bin tessera-serve --features cuda,guided
   ```

   Tessera loads `libcuda.so` and `libnvrtc.so` at runtime and JIT-compiles SM121 kernels on first launch (~166 s cold; ~35–40 s warm).

2. **Download the pinned `k4-small` checkpoint subset (~29 GB):**

   ```bash
   hf download kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 \
     --revision 1db144d0748bc8a427abed487f0b56e9d0081715 \
     --local-dir ~/models/Qwen4-35B-A3B-exlr8-k4-small \
     --include "config.json" --include "generation_config.json" \
     --include "tokenizer_config.json" --include "tiktoken.model" \
     --include "encoding_qwen4.py" --include "tokenizer-compat/*" --include "LICENSE" \
     --include "manifests/exlr8-manifest-k4-small.safetensors" \
     --include "dense/exlr8-dense.safetensors" --include "dense/exlr8-vocab.safetensors" \
     --include "experts/exlr8-layer-*.index.safetensors" \
     --include "experts/exlr8-layer-*.k4.safetensors" \
     --include "ple/small/*"
   ```

3. **Register the custom engine in Keystone:**

   Edit `TESSERA_BIN` in [manifest.yaml](manifest.yaml) to point at your built `tessera-serve` binary, then register [keystone-tessera-serve](keystone-tessera-serve):

   ```bash
   chmod +x custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/keystone-tessera-serve
   keystone engine add \
     --custom /abs/path/to/custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/keystone-tessera-serve \
     --name tessera-bounded-kv \
     --manifest custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/manifest.yaml \
     --yes
   ```

   If you switch from `--recall-store memory` to a disk directory (`--recall-store /path/to/dir`), declare that directory under `isolation_paths` with `access: read_write` in `manifest.yaml` when running with `engine_isolation: files`.

4. **Deploy and start:**

   ```bash
   keystone deploy model --file custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/deployment.yaml
   keystone start deployment qwen4-35b-a3b-tessera-bounded-kv --wait
   ```

## Caveats

- **Single-slot only (`--slots 1`):** Tessera's `--recall-store` keys conversations by rolling message-prefix hash rather than tenant/API key; keep this recipe single-tenant / C1 until multi-tenant isolation is verified upstream.
- **Multi-needle & extreme-length instability:** As measured in [comparisons/long-context-recall-gb10](../../comparisons/long-context-recall-gb10/), bounded-KV + Tessera's default recall window (`--recall-max-chars 2800`, ~0.9k tokens) recovered most single-turn/multi-turn variables up to `171k`, degraded into a looping `finish_reason: "length"` reply at `235k`, and missed multiple simultaneously buried needles (`0/4–2/4`). For multi-tenant concurrency, strict `json_schema`, and higher lexical multi-needle recall at low TTFT, prefer Keystone's opt-in router conversation recall (Keystone PR #530 / ADR 0058).
