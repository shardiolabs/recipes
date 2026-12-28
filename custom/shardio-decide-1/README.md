# Shardio Decide 1 & Shardio Decide 1 Flash on `shardio-decide` 0.1.0 (custom engine), 16–80 GiB GPUs

| | |
|---|---|
| Hardware | 16–80 GiB NVIDIA GPUs (Shardio Decide 1 measured on `1× H200`; Shardio Decide 1 Flash measured on `1× H100 SXM`; 16–48 GiB discrete cards and DGX Spark not yet measured) |
| Engine | Bundled `shardio_decide_model.py` (Apache-2.0, shipped inside each Hugging Face checkpoint) run via Python 3.12 as a Keystone custom engine (`api: decisions`, `POST /v1/systemone`) |
| Models | [`shardiolabs/shardio-decide-1`](https://huggingface.co/shardiolabs/shardio-decide-1) (`5405694309b51f824bdfba1c590bd6e7b3e03271`, BF16, 48.6 GiB backbone) · [`shardiolabs/shardio-decide-1-FP8`](https://huggingface.co/shardiolabs/shardio-decide-1-FP8) (`f3fc7ca86e28744c6332372213293a032367b50e`, FineGrainedFP8, 25.9 GiB backbone) · [`shardiolabs/shardio-decide-1-flash`](https://huggingface.co/shardiolabs/shardio-decide-1-flash) (`6471a73f4aa7c193bffb5bcd5042cacc273b6ede`, BF16, 15.6 GiB backbone) · [`shardiolabs/shardio-decide-1-flash-FP8`](https://huggingface.co/shardiolabs/shardio-decide-1-flash-FP8) (`04ff6fc178b866674e5b5431e777cd86a7a33836`, FineGrainedFP8, 9.2 GiB backbone) |
| Keystone | `0.5.3` (`keystone start standalone`), ADR 0030 (`api: decisions`) + ADR 0031 (`custom_engine`) |
| Verified | 2026-12-28 |

Shardio Decide 1 (`Qwen/Qwen3.8-27B` backbone) and Shardio Decide 1 Flash (`Qwen/Qwen3.5-9B` backbone) are Apache-2.0 text decision models (`inputs: ["text"]`). Given a text `state` and typed `questions` (`noul`, `choice`, `score`), one HTTP request returns structured answers and probabilities with zero generated tokens (`output_tokens: 0`). For longer multi-question documents, the server caches the shared input prefix and scores each question against it (`passes > 1`).

Version 1 runs as a Keystone custom engine (`shardio-decide`, not built-in SGLang or llama.cpp). One manifest ([`manifest.yaml`](manifest.yaml)) serves all four BF16 and FineGrainedFP8 checkpoints with per-launch `SHARDIO_DECIDE_API_KEY` authentication, loopback enforcement, `/health` idle tracking (`in_flight`), static CUDA graphs (`--cuda-graphs`, 64–2,048 tokens), and Keystone's ADR 0030 readiness and wake-canary checks.

| Manifest | Model | Format | Backbone weights | Target GPU tier | Reserved GPU / RAM |
|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | Shardio Decide 1 | BF16 | `48.6 GiB` | 80+ GiB | `56GiB` / `8GiB` |
| [deployment-fp8.yaml](deployment-fp8.yaml) | Shardio Decide 1 FP8 | FineGrainedFP8 (`128×128` E4M3) | `25.9 GiB` | 32–48 GiB | `30GiB` / `8GiB` |
| [deployment-flash.yaml](deployment-flash.yaml) | Shardio Decide 1 Flash | BF16 | `15.6 GiB` | 24 GiB | `20GiB` / `6GiB` |
| [deployment-flash-fp8.yaml](deployment-flash-fp8.yaml) | Shardio Decide 1 Flash FP8 | FineGrainedFP8 (`128×128` E4M3) | `9.2 GiB` | 16 GiB | `12GiB` / `6GiB` |

## Run it

Custom engines with `api: decisions` require Keystone 0.5.0 or later (`0.5.3` tested below).

### 1. Clone recipes and install runtime dependencies

Each Hugging Face repository bundles the standalone Apache-2.0 inference server (`shardio_decide_model.py`), so only public PyPI dependencies are required:

```bash
git clone https://github.com/shardiolabs/recipes.git
cd recipes

uv venv --python 3.12 ~/shardio-decide-venv
uv pip install --python ~/shardio-decide-venv/bin/python \
  torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/shardio-decide-venv/bin/python \
  "transformers>=5.3,<6" "accelerate>=1.0" "fastapi>=0.115" "uvicorn>=0.34"
```

### 2. Register the custom engine in Keystone

```bash
keystone engine add --custom ~/shardio-decide-venv/bin/python \
  --name shardio-decide \
  --manifest custom/shardio-decide-1/manifest.yaml --yes
```

```text
Registered shardio-decide (custom 0.1.0)

  Executable     /home/me/shardio-decide-venv/bin/python
  Arguments      {model_dir}/shardio_decide_model.py --host {host} --port {port} --model {model_dir} --served-name {served_name} --device auto --dtype bf16 --cuda-graphs
  API            decisions
  Environment    SHARDIO_DECIDE_API_KEY (manifest), TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR (manifest)
  Idle signal    /health json in_flight
  Engine key     per-launch
  Deep park      disabled
  Published      yes
```

### 3. Deploy and start a variant

```bash
keystone deploy model --file custom/shardio-decide-1/deployment-fp8.yaml
keystone start deployment shardio-decide-1-fp8 --wait
```

### 4. Send a decision request

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/systemone \
  -H @- -H 'Content-Type: application/json' \
  -d '{
    "model": "shardio-decide-1-fp8",
    "state": "Invoice #88412 from Meridian Supply Co. Amount: $14,200. PO number: missing. Policy: invoices above $5,000 require a PO; missing POs must be returned to the vendor.",
    "questions": {
      "has_po": {
        "type": "noul",
        "instructions": "Does the invoice include a purchase order number?"
      },
      "queue": {
        "type": "choice",
        "instructions": "Select the next accounts-payable queue.",
        "criteria": {
          "auto_pay": "Matches PO and under $5,000",
          "finance_review": "Has valid PO and exceeds $5,000",
          "return_to_vendor": "Missing required PO or documentation"
        }
      },
      "risk": {
        "type": "score",
        "instructions": "Rate policy-exception severity.",
        "criteria": ["none", "minor", "blocking"]
      }
    }
  }' <<< "Authorization: Bearer $KEY" | python3 -m json.tool
```

Chat completion requests against a decisions deployment are refused before reaching the engine:

```text
{"code":"api_mismatch","message":"model shardio-decide-1-fp8 serves the decisions API, which /v1/chat/completions does not answer; send its requests to POST /v1/systemone"}
HTTP 400
```

## Numbers

### Evaluation and warm-probe latency (measured directly on `shardio-decide --cuda-graphs`)

Six-suite scores are self-evaluated on H200/H100 GPUs using Artificial Analysis Decision Index v2.1 weights (`aa_v21_proxy`, not an official AA submission). Paired 95% CIs use 5,000 item-weighted cluster draws (`seed=42`). Latencies below are 30-repeat warm HTTP probe p50 / p95 (`max_drift: 0.0` across repeats); longer requests take more (for example, `115.2` / `235.0 ms` BF16 and `126.9` / `245.6 ms` FP8 on 100-row single-question `When2Call`, and `150.6` / `283.9 ms` BF16 and `162.0` / `300.8 ms` FP8 on 120-request multi-question `Typed Decisions` on Shardio Decide 1). FP8 reduces backbone weight storage (`-46.6%` on Shardio Decide 1, `-41.2%` on Shardio Decide 1 Flash) and ran slower than BF16 under our current Triton W8A8 serving kernel.

| Model | Backbone weights | Measured GPU | Six-suite score | 95% CI vs `GLiDE-9B` | Warm-probe HTTP p50 / p95 | Question-level 5-fold CV ECE | When2Call Full (`n=3,652`) |
|---|---:|---|---:|---|---:|---:|---|
| **Shardio Decide 1** | `48.6 GiB` | `1× H200` | `81.78` | `+8.92 [+6.19, +11.42]` | `37.5 ms` / `40.5 ms` | `0.0113` | `92.03%` (`ECE 0.0166`) |
| **Shardio Decide 1 FP8** | `25.9 GiB` | `1× H200` | `81.62` | `+8.76 [+5.98, +11.29]` | `54.0 ms` / `56.3 ms` | `0.0120` | `92.00%` (`ECE 0.0175`)\* |
| **Shardio Decide 1 Flash** | `15.6 GiB` | `1× H100 SXM` | `76.55` | `+3.69 [+1.07, +6.26]` | `21.5 ms` / `22.9 ms` | `0.0161` | `89.84%` (`ECE 0.0118`) |
| **Shardio Decide 1 Flash FP8** | `9.2 GiB` | `1× H100 SXM` | `75.88` | `+3.02 [+0.29, +5.68]` | `26.5 ms` / `27.4 ms` | `0.0122` | `90.22%` (`ECE 0.0283`)\* |

*\*FP8 When2Call Full (`n=3,652`) evaluated on `1× NVIDIA RTX PRO 6000 Blackwell`.*

### Keystone integration verification

Verified live on Keystone `0.5.3` (`keystone start standalone`, 2026-12-22) using [`manifest.yaml`](manifest.yaml) verbatim with a synthetic smoke checkpoint:

- All four deployment files pass `keystone validate config --file`.
- `keystone engine add --custom` registers `shardio-decide` with `API: decisions`, `Engine key: per-launch` (`SHARDIO_DECIDE_API_KEY`), `Idle signal: /health json in_flight`, and `Published: yes`.
- Cold start passes Keystone's ADR 0030 §3 fixed decision probe; `POST /v1/systemone` returns HTTP `200` with `choice`, `noul`, and `score` answers and `usage.output_tokens: 0`; `POST /v1/chat/completions` returns HTTP `400 api_mismatch`; `keystone stop deployment` followed by warm restart passes Keystone's ADR 0030 §4 wake-canary check.

## Notes

- **One manifest for BF16 and FineGrainedFP8.** `shardio-decide` detects `quantization_config` in `config.json` and loads FineGrainedFP8 weights through its Triton W8A8 blockwise FP8 kernel when quantized, or BF16 otherwise.
- **No parking.** Decision deployments use `residency: restart_only`; Keystone stops the engine when it needs the GPU memory and restarts it on the next request.
- **Text-only in v1.** Requests carrying `images` or `files` return HTTP `400` (`input_unsupported`).
