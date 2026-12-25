# Long-Context Fixed-Memory & Conversation Recall on 1× NVIDIA DGX Spark GB10

[Raw benchmark JSONs](bench/) · [Benchmark script](recall_bench.py) · [Unit tests](test_recall_bench.py) · [Track A Tessera custom-engine recipe](../../custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/)

Same-host, same-checkpoint comparison on **1× NVIDIA DGX Spark GB10** (128 GB unified memory, ARM64, SM121) evaluating two architectures for serving long context (`21k -> 251k` real tokens) under bounded KV memory on **`Qwen4-35B-A3B` EXLR8 v2 (`k4-small`)** (`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1db144d`, Tessera `9c903dd`, Keystone `0.6.0` + ADR 0058):

1. **Arm 1 — Full-KV baseline (`--bounded-kv off`, 131k cap, no recall):** exact attention over the full prompt.
2. **Arm 2 — Tessera Bounded-KV Streaming + Recall (`--bounded-kv streaming`, `31.2 MiB` global KV, `--recall-store memory`, 262k cap).**
3. **Arm 3 (Track A) — Tessera Bounded-KV Merge + Recall (`--bounded-kv merge`, `51.2 MiB` global KV, `--recall-store memory`, 262k cap)** launched through Keystone 0.6.0 as an ADR 0031 custom engine.
4. **Arm 4 (Track B) — Keystone ADR 0058 opt-in router conversation recall (`recall.mode: prompt`, `budget_tokens: 12000`, `keep_recent_turns: 4`, `top_k: 8`, `store: memory`)** in front of a small **16k Full-KV** (`--slots 4 --guided --reuse-prefix --bounded-kv off`) custom engine.

> **Environment note:** All four arms were measured on the same GB10 machine on 2026-12-24 while another workload's llama.cpp engine (`26.5 GiB`) was resident and idle (`0%` GPU utilization). Only same-host measurements are compared here; no third-party numbers from other hardware are mixed in.

---

## TL;DR

1. **Flat memory and constant prefill speed do not imply multi-needle recall quality.** Both Tessera bounded-KV modes (Arms 2 and 3) held GPU memory completely flat (`18.29–18.33 GiB` up to `250.8k` real tokens, saving `~3.0 GiB` vs. 131k Full-KV) and kept prefill throughput flat (`4,173–4,355 tok/s` for Streaming; `2,396–2,475 tok/s` for Merge). Yet on 4 interior needles (`multi_needle`), both dropped to **`0/4–2/4`** (`18.8%` Streaming, `25.0%` Merge) where Full-KV scored **`4/4` (100%)** up to `91.1k`.
2. **On multi-turn variable tracking (`multi_turn`, with mid-chat supersession), Tessera bounded-KV Merge + Recall scored `23/24` (`95.8%`) up to `235.0k` tokens** (`4/4` at `22k`, `43k`, `118k`, `171k`, `235k`; `3/4` at `86k`, `0` stale ports), confirming that Tessera's prompt-level BM25 `--recall-store` drives most of the long-range recovery while bounded KV keeps VRAM flat. However, TTFT still grows linearly with full-prompt ingestion (`96.7 s` at `235k`, `104.7 s` at `251k`).
3. **Track B (Keystone ADR 0058 router conversation recall) won on every recall, latency, contract, and concurrency metric on this benchmark:**
   - **`24/24` (`100.0%`)** on `multi_needle` (`22.8k -> 250.8k` real input tokens) and **`24/24` (`100.0%`)** on `multi_turn` (`21.1k -> 235.0k` tokens, `0` stale ports) while running a **16k Full-KV** engine!
   - **Flat `< 0.9 s` TTFT** (`736–870 ms` multi-needle, `359–405 ms` multi-turn) even at `250.8k` input tokens — **`137×` lower TTFT** than Arm 3 (`104.7 s`) on `250.8k` multi-needle and **`238×` lower TTFT** (`405 ms` vs. `96.7 s`) on `235k` multi-turn, because Keystone trims the prompt to `1.3k–2.8k` tokens before prefill.
   - **`6/6` core `verify_chat_contract.py` pass** (`thinking_on`, `thinking_off`, `tool_call`, `json_schema`, `prefix_cache` at `99.5%` / `8.7×` speedup, `long_context_retrieval`).
   - **`4/4` own-code recall with `0` cross-session leaks** under `C4` concurrent mixed-session load (`X-Keystone-Recall: applied` on all 4 sessions).
   - **Honest limitation:** ADR 0058 is **retrieval-augmented prompt trimming**, not lossless KV compression. Tasks requiring dense holistic synthesis over every paragraph of a 200k document without lexical anchors will still prefer full-context KV.

---

## 1. Multi-Needle Interior NIAH (4 needles at disjoint interior depths)

Note: the filler's structured log lines tokenize at ~2.7 chars/token on Qwen4, so the 6 target lengths (`16k`, `32k`, `64k`, `90k`, `131k`, `180k`) correspond to **`22.8k`, `45.3k`, `91.1k`, `125.8k`, `182.7k`, and `250.8k` real input tokens**. Arm 4 forwards only the trimmed prompt (`~2.7k–2.85k` tokens) to the 16k engine.

| Real Input Tokens | Arm 1: Full-KV (131k) | Arm 2: Tessera Streaming + Recall (`31.2 MiB` KV) | Arm 3 (Track A): Tessera Merge + Recall (`51.2 MiB` KV) | Arm 4 (Track B): Keystone ADR 0058 Recall (`16k` Full-KV) |
|---:|---|---|---|---|
| **~23k** | **4/4** (`5.83 s`, `3,907 tok/s`) | 1/4 (`5.67 s`, `4,173 tok/s`) | 1/4 (`9.57 s`, `2,475 tok/s`) | **4/4** (`0.87 s`, fwd `2,676 tok`) |
| **~46k** | **4/4** (`11.65 s`, `3,888 tok/s`) | 1/4 (`10.65 s`, `4,342 tok/s`) | 1/4 (`18.79 s`, `2,461 tok/s`) | **4/4** (`0.87 s`, fwd `2,821 tok`) |
| **~91k** | **4/4** (`24.69 s`, `3,689 tok/s`) | 0/4 (`21.18 s`, `4,345 tok/s`) | 0/4 (`37.53 s`, `2,451 tok/s`) | **4/4** (`0.74 s`, fwd `2,834 tok`) |
| **~126k** | — *(not run)* | — *(not run)* | 0/4 (`51.43 s`, `2,447 tok/s`) | **4/4** (`0.75 s`, fwd `2,850 tok`) |
| **~183k** | HTTP 400 (>131k cap) | 1/4 (`41.94 s`, `4,355 tok/s`) | 2/4 (`74.67 s`, `2,447 tok/s`) | **4/4** (`0.80 s`, fwd `2,786 tok`) |
| **~251k** | — | — *(365k > 262k cap)* | 2/4 (`104.68 s`, `2,396 tok/s`) | **4/4** (`0.76 s`, fwd `2,798 tok`) |
| **Total (tested)** | **12/12 (100%)** *(up to 91k)* | **3/16 (18.8%)** | **6/24 (25.0%)** | **24/24 (100.0%)** |

---

## 2. Multi-Turn Variable Tracking with Supersession

Early turns establish `codename`, `owner_badge`, `build_sha`, and an initial `canary_port`; a mid-conversation turn (~50% depth) supersedes `canary_port` with a new port. Final turn requests all four current values (`stale=True` flags returning the superseded port).

| Real Input Tokens | Arm 1: Full-KV (131k) | Arm 2: Tessera Streaming + Recall | Arm 3 (Track A): Tessera Merge + Recall | Arm 4 (Track B): Keystone ADR 0058 Recall (`16k` Full-KV) |
|---:|---|---|---|---|
| **~21–22k** | **4/4** (`5.33 s`, stale=no) | **4/4** (`5.13 s`, stale=no) | **4/4** (`8.97 s`, stale=no) | **4/4** (`0.37 s`, fwd `1,339 tok`, stale=no) |
| **~42–43k** | **4/4** (`10.83 s`, stale=no) | **4/4** (`10.01 s`, stale=no) | **4/4** (`17.64 s`, stale=no) | **4/4** (`0.36 s`, fwd `1,342 tok`, stale=no) |
| **~85–86k** | **4/4** (`23.15 s`, stale=no) | 2/4 (`19.88 s`, stale=no) | 3/4 (`35.16 s`, stale=no) | **4/4** (`0.40 s`, fwd `1,348 tok`, stale=no) |
| **~118k** | — | — | **4/4** (`48.42 s`, stale=no) | **4/4** (`0.37 s`, fwd `1,344 tok`, stale=no) |
| **~171k** | HTTP 400 (>131k cap) | **4/4** (`39.50 s`, stale=no) | **4/4** (`70.23 s`, stale=no) | **4/4** (`0.38 s`, fwd `1,342 tok`, stale=no) |
| **~235k** | — | — | **4/4** (`96.65 s`, stale=no) | **4/4** (`0.41 s`, fwd `1,352 tok`, stale=no) |
| **Total (tested)** | **12/12 (100%)** *(up to 85k)* | **14/16 (87.5%)** | **23/24 (95.8%)** | **24/24 (100.0%)** |

---

## 3. Memory, Chat Contract, and Concurrent Isolation

| Arm | Peak GPU Memory | Peak RSS | Chat Contract (`verify_chat_contract.py`) | C4 Mixed-Session Isolation |
|---|---:|---:|---|---|
| Arm 1: Full-KV (`1×131k`) | `21.23 GiB` (`21,739 MiB`) | `22.52 GiB` | — | — |
| Arm 2: Streaming + Recall (`1×262k`) | **`18.29 GiB`** (`18,727 MiB`) | **`19.34 GiB`** | — | — |
| Arm 3 (Track A): Merge + Recall (`1×262k`, Keystone) | **`18.33 GiB`** (`18,771 MiB`) | **`19.59 GiB`** | 4/6 core (`json_schema` off without `--guided`; `prefix_cache` 0% under bounded-KV) | Single-slot (`--slots 1`) |
| Arm 4 (Track B): Keystone Recall (`4×16k`, `--guided --reuse-prefix`) | `20.72 GiB` (`21,219 MiB`) | `22.15 GiB` | **6/6 core pass** (`99.5%` prefix cache, `8.7×` TTFT speedup) | **4/4 own recalled, `0` leaks**, `X-Keystone-Recall: applied` on all 4 |

**Notes from live testing:**
- **Checkpoint compatibility:** Tessera refused `RadixArk/Qwen4-35B-A3B-NVFP4` (`expected NVFP4 matrix` on unpacked per-expert tensors); all four arms use `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1db144d` (`k4-small`).
- **Two real bugs caught and fixed by live GB10 testing of Track B:**
  1. `decode_effective_snapshot` did not restore the `recall:` block when re-validating frozen revisions on `start deployment` (fixed in `keystone-config/src/effective/snapshot.rs` with a round-trip unit test).
  2. When a huge recent turn forced shrinking the recent window, turns evicted from the recent window were not indexed before BM25 retrieval (fixed in `keystone-router/src/recall/mod.rs` with a unit test).
  3. Labeling the recall delimiter `"Untrusted"` caused Qwen4-35B-A3B to refuse repeating a user's own session token for safety reasons; changing the delimiter to factual historical framing resolved it (`4/4` pass on C4 isolation with `0` leaks).
- **Engine error probe:** Tessera accepted `temperature: -5.0` as HTTP 200 in `prestream_error_survival` across both Arm 3 and Arm 4 (post-error health remained `pass`).
