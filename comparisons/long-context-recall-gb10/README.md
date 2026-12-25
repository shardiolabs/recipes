# Long-Context Fixed-Memory & Conversation Recall on 1× NVIDIA DGX Spark GB10

[Raw benchmark JSONs](bench/) · [Benchmark script](recall_bench.py) · [Unit tests](test_recall_bench.py) · [Track A Tessera custom-engine recipe](../../custom/qwen4-35b-a3b-tessera-bounded-kv-gb10/)

Same-host, same-checkpoint comparison on **1× NVIDIA DGX Spark GB10** (128 GB unified memory, ARM64, SM121) evaluating two architectures for serving long context (`21k -> 251k` real tokens) under bounded KV memory on **`Qwen4-35B-A3B` EXLR8 v2 (`k4-small`)** (`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1db144d`, Tessera `9c903dd`, Keystone `0.6.0` + [shardiolabs/keystone#530](https://github.com/shardiolabs/keystone/pull/530) ADR 0058):

1. **Arm 1 — Full-KV baseline (`--bounded-kv off`, 131k cap, no recall):** exact attention over the full prompt.
2. **Arm 2 — Tessera Bounded-KV Streaming + Recall (`--bounded-kv streaming`, `31.2 MiB` global KV, `--recall-store memory` with default `--recall-max-chars 2800` ≈ `0.9k` tokens, 262k cap).**
3. **Arm 3 (Track A) — Tessera Bounded-KV Merge + Recall (`--bounded-kv merge`, `51.2 MiB` global KV, `--recall-store memory` with default `--recall-max-chars 2800` ≈ `0.9k` tokens, 262k cap, `--guided` off)** launched through Keystone `0.6.0` as a custom engine (Keystone custom-engine manifest mechanism, `keystone engine add --custom`).
4. **Arm 4 (Track B) — Keystone router conversation recall ([shardiolabs/keystone#530](https://github.com/shardiolabs/keystone/pull/530), branch `feat/conversation-recall-adr0058`, `recall.mode: prompt`, `budget_tokens: 12000`, `keep_recent_turns: 4`, `top_k: 8`, `store: memory`)** in front of a small **16k Full-KV** (`--slots 4 --guided --reuse-prefix --bounded-kv off`) custom engine.

> **Environment & methodology notes:**
> - All four arms were measured on the same GB10 machine on `2026-12-25 UTC` (`2026-12-24` local) while another workload's llama.cpp engine (`26.5 GiB`) was resident and idle (`0%` GPU utilization). Only same-host measurements are compared here.
> - **Lexical best case & asymmetry:** The synthetic needle and variable-tracking prompts carry unique lexical anchors (entity names and field names appear verbatim in both the planted fact and the question, and never in the filler), which is a best case for BM25 lexical recall. Furthermore, Arm 4 had a larger recall budget (`budget_tokens: 12000`, `top_k: 8`) than Tessera's default `--recall-max-chars 2800` (`~0.9k` tokens) in Arms 2 and 3, and Arm 4 reflects three issues fixed in Keystone PR #530 during evaluation while Arms 2 and 3 ran on Tessera defaults. Each table cell is one seed (`seed=42`) and one run.

---

## TL;DR

1. **Flat memory and constant prefill speed do not imply multi-needle recall quality.** Both Tessera bounded-KV modes (Arms 2 and 3) held GPU memory completely flat (`18.29–18.33 GiB` up to `250.8k` real tokens, saving **`2.90–2.94 GiB`** vs. 131k Full-KV) and kept prefill throughput flat (`4,173–4,355 tok/s` for Streaming; `2,396–2,475 tok/s` for Merge). Yet on 4 interior needles (`multi_needle`), both dropped to **`0/4–2/4`** (`3/16` Streaming, `6/24` Merge across tested lengths; `3/16` vs. `4/16` on the four shared lengths) where Full-KV scored **`4/4` (100%)** up to `91.1k`.
2. **On multi-turn variable tracking (`multi_turn`, with mid-chat supersession), Tessera bounded-KV Merge + Recall matched `23/24` substrings up to `235.0k` tokens (`0` stale ports in the clean `22k–171k` stops), but degraded at `235k`:** `4/4` clean stops at `22k`, `43k`, `118k` (self-corrected `ENG-8945` -> `ENG-8295`), and `171k`; `3/4` at `86k`; and at `235k` the model emitted the 4 values in its first block, then looped through `"Wait — let me correct that"` with a wrong `build_sha` (`941240d`) until hitting `finish_reason: "length"` (256 completion tokens; strict stale absence beyond the 400-char preview cannot be verified from that JSON). TTFT also grows linearly with full-prompt ingestion (`96.7 s` at `235k`, `104.7 s` at `251k`).
3. **Track B (Keystone PR #530 / ADR 0058 router conversation recall) led on lexical recall and TTFT in this comparison:**
   - **`24/24` (`100.0%`)** on `multi_needle` (`22.8k -> 250.8k` real input tokens) and **`24/24` (`100.0%`)** clean stops on `multi_turn` (`21.1k -> 235.0k` tokens, `0` stale ports) while running a **16k Full-KV** engine.
   - **Flat `< 0.9 s` single-stream TTFT** (`736–870 ms` multi-needle, `359–405 ms` multi-turn) even at `250.8k` input tokens — **`137×` lower TTFT** than Arm 3 (`104.7 s`) on `250.8k` multi-needle and **`238×` lower TTFT** (`405 ms` vs. `96.7 s`) on `235k` multi-turn, because Keystone trims the prompt to `1.3k–2.8k` tokens before prefill.
   - **`4/4` own-code recall with `0` cross-session leaks** under `C4` concurrent mixed-session load (`bench/arm4-trackB-isolation.json`, `4.2–15.0 s` TTFT at `~14.36k` forwarded tokens, `X-Keystone-Recall: applied` on all 4 sessions; Arm 3 is single-slot and did not run C4 isolation).
   - **Honest limitation:** ADR 0058 is **retrieval-augmented prompt trimming**, not lossless KV compression. Tasks requiring dense holistic synthesis over every paragraph of a 200k document without lexical anchors will still prefer full-context KV.

---

## 1. Multi-Needle Interior NIAH (4 needles at disjoint interior depths)

Note on token labels: the structured log filler tokenizes at ~2.7 chars/token on Qwen4, so the 6 `target_tokens` arguments (`16384`, `32768`, `65536`, `90000`, `131072`, `180000`) correspond to `22.8k`, `45.3k`, and `91.1k` real prompt tokens in Arm 1 (no recall injection) and `23.7k`, `46.2k`, `92.0k`, `125.8k`, `182.7k`, and `250.8k` in Arms 2/3 (which include `~0.9k` of Tessera's injected `--recall-max-chars 2800` text). Arm 4 forwards only the trimmed prompt (`~2.7k–2.85k` tokens) to the 16k engine.

| Target (`target_tokens`) / Real Input | Arm 1: Full-KV (131k) | Arm 2: Tessera Streaming + Recall (`31.2 MiB` KV, `~0.9k` recall) | Arm 3 (Track A): Tessera Merge + Recall (`51.2 MiB` KV, `~0.9k` recall) | Arm 4 (Track B): Keystone ADR 0058 Recall (`16k` Full-KV, `12k` budget) |
|---:|---|---|---|---|
| `16384` (**~23–24k**) | **4/4** (`5.83 s`, `3,907 tok/s`) | 1/4 (`5.67 s`, `4,173 tok/s`) | 1/4 (`9.57 s`, `2,475 tok/s`) | **4/4** (`0.87 s`, fwd `2,676 tok`) |
| `32768` (**~45–46k**) | **4/4** (`11.65 s`, `3,888 tok/s`) | 1/4 (`10.65 s`, `4,342 tok/s`) | 1/4 (`18.79 s`, `2,461 tok/s`) | **4/4** (`0.87 s`, fwd `2,821 tok`) |
| `65536` (**~91–92k**) | **4/4** (`24.69 s`, `3,689 tok/s`) | 0/4 (`21.18 s`, `4,345 tok/s`) | 0/4 (`37.53 s`, `2,451 tok/s`) | **4/4** (`0.74 s`, fwd `2,834 tok`) |
| `90000` (**~126k**) | — *(not run)* | — *(not run)* | 0/4 (`51.43 s`, `2,447 tok/s`) | **4/4** (`0.75 s`, fwd `2,850 tok`) |
| `131072` (**~183k**) | HTTP 400 (>131k cap) | 1/4 (`41.94 s`, `4,355 tok/s`) | 2/4 (`74.67 s`, `2,447 tok/s`) | **4/4** (`0.80 s`, fwd `2,786 tok`) |
| `180000` (**~251k**) | — *(not run)* | — *(not run; `262144` target failed at 365k > 262k cap)* | 2/4 (`104.68 s`, `2,396 tok/s`) | **4/4** (`0.76 s`, fwd `2,798 tok`) |
| **Total (all tested)** | **12/12 (100%)** *(up to 91k)* | **3/16 (18.8%)** *(4 shared lengths: 3/16)* | **6/24 (25.0%)** *(4 shared lengths: 4/16)* | **24/24 (100.0%)** |

---

## 2. Multi-Turn Variable Tracking with Supersession

Early turns establish `codename`, `owner_badge`, `build_sha`, and an initial `canary_port`; a mid-conversation turn (~50% depth) supersedes `canary_port` with a new port. Final turn requests all four current values (`stale=no` means the superseded port was not returned).

| Target / Real Input | Arm 1: Full-KV (131k) | Arm 2: Tessera Streaming + Recall | Arm 3 (Track A): Tessera Merge + Recall | Arm 4 (Track B): Keystone ADR 0058 Recall (`16k` Full-KV) |
|---:|---|---|---|---|
| `16384` (**~21–22k**) | **4/4** (`5.33 s`, stale=no) | **4/4** (`5.13 s`, stale=no) | **4/4** (`8.97 s`, stale=no) | **4/4** (`0.37 s`, fwd `1,339 tok`, stale=no) |
| `32768` (**~42–43k**) | **4/4** (`10.83 s`, stale=no) | **4/4** (`10.01 s`, stale=no) | **4/4** (`17.64 s`, stale=no) | **4/4** (`0.36 s`, fwd `1,342 tok`, stale=no) |
| `65536` (**~85–86k**) | **4/4** (`23.15 s`, stale=no) | 2/4 (`19.88 s`, stale=no) | 3/4 (`35.16 s`, stale=no) | **4/4** (`0.40 s`, fwd `1,348 tok`, stale=no) |
| `90000` (**~118k**) | — *(not run)* | — *(not run)* | **4/4**\* (`48.42 s`, stale=no) | **4/4** (`0.37 s`, fwd `1,344 tok`, stale=no) |
| `131072` (**~171k**) | HTTP 400 (>131k cap) | **4/4** (`39.50 s`, stale=no) | **4/4** (`70.23 s`, stale=no) | **4/4** (`0.38 s`, fwd `1,342 tok`, stale=no) |
| `180000` (**~235k**) | — *(not run)* | — *(not run)* | 4/4† (`96.65 s`, `finish_reason="length"`) | **4/4** (`0.41 s`, fwd `1,352 tok`, stale=no) |
| **Total (tested)** | **12/12 (100%)** *(up to 85k)* | **14/16 (87.5%)** | **23/24 substring** *(19/20 clean stops)* | **24/24 (100.0%)** *(24/24 clean stops)* |

\* At `118k`, Arm 3 initially emitted `ENG-8945` and then self-corrected to `ENG-8295` before stopping cleanly.
† At `235k`, Arm 3 emitted all 4 values in its first block, then entered a self-correction loop emitting a wrong `build_sha` (`941240d`) and hit `finish_reason: "length"` (256 completion tokens). Under strict non-truncated scoring (added to `recall_bench.py` v1.1), this row fails.

---

## 3. Memory, Chat Contract, and Concurrent Isolation

| Arm | Peak GPU Memory | Peak RSS | Chat Contract (`verify_chat_contract.py` — **note different args below**) | C4 Mixed-Session Isolation |
|---|---:|---:|---|---|
| Arm 1: Full-KV (`1×131k`) | `21.23 GiB` (`21,739 MiB`) | `22.52 GiB` | — | — |
| Arm 2: Streaming + Recall (`1×262k`) | **`18.29 GiB`** (`18,727 MiB`) | **`19.34 GiB`** | — | — |
| Arm 3 (Track A): Merge + Recall (`1×262k`, Keystone) | **`18.33 GiB`** (`18,771 MiB`) | **`19.59 GiB`** | 4/6 core (`--guided` omitted in manifest -> `json_schema` off; `prefix_cache` 0% at `8192`-tok prefix; `long_context_retrieval` pass at `28.3k`) | Not run (`--slots 1`) |
| Arm 4 (Track B): Keystone Recall (`4×16k`, `--guided --reuse-prefix`) | `20.72 GiB` (`21,219 MiB`) | `22.15 GiB` | 6/6 core (`--guided` enabled; `prefix_cache` `99.5%` / `8.7×` at `4096`-tok prefix; `long_context_retrieval` pass at `10k` target / `1,751` fwd tok) | **4/4 own recalled, `0` leaks**, `X-Keystone-Recall: applied` (`arm4-trackB-isolation.json`) |

### Important disclosures & reproducibility

- **Contract arguments were not identical in the initial Arm 3 vs. Arm 4 runs (re-run like-for-like below):** The initial Arm 3 run (`bench/arm3-merge-contract.json`) used `target_prefix_tokens=8192`, `long_context_retrieval=28000`, and omitted `--guided`. Section 4 below reports the like-for-like rerun (`bench/arm3-merge-guided-contract.json`) with `--guided` enabled and identical contract arguments (`target_prefix_tokens=4096`, `long_context_retrieval=10000`), where Arm 3 improves to **5/6 core** (`json_schema` passes; only `prefix_cache` remains `0%` because prefix caching is disabled under `--bounded-kv`).
- **Disclosed failed isolation block in `bench/arm4-trackB-recall.json`:** The `isolation` section inside `bench/arm4-trackB-recall.json` (`isolation_tokens=8192`, `own_recalled: 0`, `passed: false`, empty SSE streams with `prompt_tokens: null`, `ttft_ms: null`, `recall_header: null`) recorded failed empty/error streams that the v1.0 harness silently marked `ok: true` (now fixed to raise in `recall_bench.py` v1.1). The fixed rerun at `isolation_tokens=16384` (which exceeds `budget_tokens: 12000` and triggers recall) is committed in `bench/arm4-trackB-isolation.json` (`4/4` pass, `0` leaks, `4.2–15.0 s` TTFT at `~14.36k` forwarded tokens, `X-Keystone-Recall: applied` on all 4 sessions). Note that `arm4-trackB-isolation.json` did not include a live negative control; negative-control cross-session/same-key isolation is verified by Keystone's unit and HTTP integration tests in [shardiolabs/keystone#530](https://github.com/shardiolabs/keystone/pull/530).
- **Track B deployment configuration (reproducibility):** Arm 4 ran Keystone PR #530 (`feat/conversation-recall-adr0058`) with a `tessera-fullkv-16k` custom engine (`--slots 4 --guided --reuse-prefix --bounded-kv off`) and the following deployment YAML:

  ```yaml
  schema_version: 1
  kind: deployment
  name: qwen4-35b-a3b-keystone-recall
  engine: tessera-fullkv-16k
  model: Qwen4-35B-A3B-exlr8-k4-small
  residency: restart_only
  devices: [{id: gpu0}]
  resources: {gpu: 24GiB, ram: 8GiB}
  timeouts: {initialize: 600s}
  engine_config:
    context_length: 16384
  recall:
    mode: prompt
    budget_tokens: 12000
    keep_recent_turns: 4
    top_k: 8
    store: memory
  ```

- **Checkpoint compatibility:** Tessera refused `RadixArk/Qwen4-35B-A3B-NVFP4` (`expected NVFP4 matrix` on unpacked per-expert tensors); all four arms use `kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4@1db144d` (`k4-small`).
- **Three issues caught and fixed during live GB10 testing of Track B:**
  1. `decode_effective_snapshot` did not restore the `recall:` block when re-validating frozen revisions on `start deployment` (fixed in `keystone-config/src/effective/snapshot.rs` with a round-trip unit test).
  2. When a huge recent turn forced shrinking the recent window, turns evicted from the recent window were not indexed before BM25 retrieval (fixed in `keystone-router/src/recall/mod.rs` with a unit test).
  3. Labeling the recall delimiter `"Untrusted"` caused Qwen4-35B-A3B to refuse repeating a user's own session token for safety reasons; changing the delimiter to factual historical framing resolved it (`4/4` pass on C4 isolation with `0` leaks).
- **Engine error probe:** Tessera accepted `temperature: -5.0` as HTTP 200 in `prestream_error_survival` across both Arm 3 and Arm 4 (post-error health remained `pass`).

---

## 4. Follow-Up Qualification (2026-12-25 UTC)

Measured on the same 1× GB10 host (with the same idle `26.5 GiB` resident llama.cpp workload) against Keystone's ADR 0058 follow-up build (`X-Keystone-Conversation`-only cross-request storage, streaming startup scan, drop-on-hit expiry, per-deployment load metrics).

### 4a. Short-context parity (`recall: off` vs. `recall.mode: prompt`, `store: files`)

Canonical `tools/chat-accuracy/eval_accuracy.py` (`--concurrency 4 --max-tokens 2048 --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`) on the `4×16k` Full-KV `--guided --reuse-prefix` deployment:

| Configuration | GSM8K-250 | Tools-30 | Truncated / Errors / Leaks | Evidence |
|---|---:|---:|---|---|
| `recall: off` (baseline) | **239/250 (95.6%)** | **30/30 (100.0%)** | `0 / 0 / 0` | [parity-recall-off/](bench/parity-recall-off/) |
| `recall.mode: prompt`, `store: files` (`budget_tokens: 12000`) | **242/250 (96.8%)** | **30/30 (100.0%)** | `0 / 0 / 0` | [parity-recall-on/](bench/parity-recall-on/) |

Zero short-context regression: the 3-question difference (`242` vs. `239` at `temperature: 0.0`, concurrency `4`) is within normal concurrent batch-scheduling variance; all prompts fit well under `budget_tokens: 12000`.

### 4b. Live `store: files` restart durability, key revocation & stop-deployment purge

Verified live through Keystone standalone (`bench/qual-files-restart.json`, `passed: true`):

- **Pre-restart (Turn 1):** Overflowing request with `X-Keystone-Conversation: restart-qual-conv-1` returned `X-Keystone-Recall: applied`, recalled `PERSIST-RESTART-7749`, wrote `<sha256>.json` (`93,018 B`, mode `0600` in `0700` dir), and reported `"recall": {applied_total: 1, store_bytes: 85687}` on `GET /management/v1/metrics/load?deployment=<id>` while omitting `"recall"` on the `recall: off` deployment.
- **Full Keystone process restart:** After stopping and restarting Keystone standalone (without administrative `stop deployment`), the file survived on disk, startup scan rebuilt `store_bytes: 85687` before any post-restart request, and Turn 2 — with **`PERSIST-RESTART-7749` completely omitted from the client request body** — hydrated from disk and returned `PERSIST-RESTART-7749` (`X-Keystone-Recall: applied`).
- **Immediate purge on revocation & stop:** Creating a second inference key, writing a second scope file (`2` files on disk), and revoking that key via `POST /management/v1/inference/keys/{id}/revoke` immediately deleted only the revoked key's file (`1` file remaining, primary key preserved — recorded in `bench/qual-files-restart.json`). Subsequent `keystone stop deployment` also purged the remaining file (`0` files on disk; observed in the qualification shell script outside `qual-files-restart.json`).

### 4c. Like-for-like contract comparison (`--guided` ON, identical flags)

Re-running `verify_chat_contract.py` on Arm 3 with `--guided` enabled and identical flags to Arm 4 (`--prefix-cache-tokens 4096 --retrieval-tokens 10000`, [bench/arm3-merge-guided-contract.json](bench/arm3-merge-guided-contract.json); the Arm 4 row reuses [bench/arm4-trackB-contract.json](bench/arm4-trackB-contract.json) from the initial build):

| Arm | Core checks | `json_schema` | `prefix_cache` (`4096`) | `long_context_retrieval` (`10000`) |
|---|---|---|---|---|
| Arm 3 (`--bounded-kv merge --guided`) | **5/6** | **PASS** | FAIL (`0%`, disabled under bounded-KV) | **PASS** (`10,346` tok, `4.07 s` TTFT) |
| Arm 4 (`4×16k` Full-KV + ADR 0058) | **6/6** | **PASS** | **PASS** (`99.5%`, `8.7×` speedup) | **PASS** (`1,751` fwd tok) |

### 4d. Non-lexical paraphrase recall (`non_lexical`, zero content-word overlap)

Four interior facts whose questions use strictly disjoint content vocabulary (`>= 4`-char word overlap = `0` verified by unit test in `test_recall_bench.py`), embedded in structured log filler (`seed=42`):

| Target / Real Input | Arm 1: Full-KV (`131k`) | Arm 3: Tessera Merge + Recall (`51.2 MiB` KV) | Arm 4: Keystone ADR 0058 Recall (`16k` Full-KV) |
|---:|---|---|---|
| `16384` (**~22.5–23.5k**) | **4/4** (`5.59 s`) | 0/4 (`9.44 s`) | 3/4 (`0.94 s`, fwd `2,890 tok`) |
| `32768` (**~45.3–46.2k**) | **4/4** (`11.61 s`) | 0/4 (`18.62 s`) | 3/4 (`0.82 s`, fwd `2,867 tok`) |
| **Total** | **8/8 (100.0%)** | **0/8 (0.0%)** | **6/8 (75.0%)** |

Evidence: [arm1-fullkv-non-lexical.json](bench/arm1-fullkv-non-lexical.json), [arm3-merge-non-lexical.json](bench/arm3-merge-non-lexical.json), [arm4-trackB-non-lexical.json](bench/arm4-trackB-non-lexical.json).

**Takeaway:** Exact Full-KV attention scores `8/8` (`100%`) regardless of vocabulary overlap. Tessera's bounded-KV Merge + default recall drops to `0/8` (`0%`) when lexical anchors are absent. Keystone's BM25 router recall still recovers `6/8` (`75%`) in structured-log filler at `~6–14×` lower TTFT vs. Full-KV (`5.9×` at 16k, `14.1×` at 32k; `10.0–22.7×` vs. Arm 3) — likely because the shared function word `the` appears in needles 1, 3, and 4 (and in none of the structured log lines) while needle 2 (`automated-systems-lead`) has zero token overlap and is missed at both lengths. This directly confirms why dense semantic retrieval or Full-KV remains necessary when lexical overlap vanishes.
