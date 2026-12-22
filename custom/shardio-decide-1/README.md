# Shardio Decide 1 & Decide 1 Flash on `shardio-decide` 0.1.0 (custom engine), 16–80 GiB GPUs

| | |
|---|---|
| Hardware | 16–80 GiB NVIDIA GPUs (Hopper H100/H200 measured for model latency and accuracy; Blackwell/Ada/Ampere supported for BF16, Hopper/Blackwell recommended for FineGrainedFP8) |
| Engine | [`shardio-decide`](https://github.com/shardioai/decide) `0.1.0` in a Python 3.12 virtual environment, run as a Keystone custom engine (`api: decisions`, `POST /v1/systemone`) |
| Models | [`shardiolabs/shardio-decide-1`](https://huggingface.co/shardiolabs/shardio-decide-1) (`9092e92139205578989a946b8d2c2a2474c1422d`, 27B BF16, 48.6 GB) · [`shardiolabs/shardio-decide-1-FP8`](https://huggingface.co/shardiolabs/shardio-decide-1-FP8) (`95575baa8f8cf065e291dd00ec5408a24a217c71`, 27B FineGrainedFP8, 25.9 GB) · [`shardiolabs/shardio-decide-1-flash`](https://huggingface.co/shardiolabs/shardio-decide-1-flash) (`5ed8f31f1c06bd6ccad4ece4aa296c02f0944ff5`, 9B BF16, 15.6 GB) · [`shardiolabs/shardio-decide-1-flash-FP8`](https://huggingface.co/shardiolabs/shardio-decide-1-flash-FP8) (`709f610c685890a96d2ab077ca09629d368355e1`, 9B FineGrainedFP8, 9.2 GB) |
| Keystone | `0.5.3` (`keystone start standalone`), ADR 0030 (`api: decisions`) + ADR 0031 (`custom_engine`) |
| Verified | 2026-12-22 |

Shardio Decide 1 (27B, Qwen3.8-27B backbone) and Shardio Decide 1 Flash (9B, Qwen3.5-9B backbone) are Apache-2.0 non-generative System One decision models. Given a state and typed questions (`noul`, `choice`, `score`), they return calibrated float64 probabilities in a single forward pass with zero output tokens (`POST /v1/systemone`).

Because Decide 1 pairs its backbone with custom latent think tokens, suffix-bidirectional ballot attention, permutation-equivariant Set-Transformer heads (`decision_heads.pt`), and length-aware calibration (`calibration.json`), it runs behind its own `shardio-decide` server as a Keystone custom engine. One manifest ([`manifest.yaml`](manifest.yaml)) serves all four checkpoints (BF16 and FineGrainedFP8 auto-detected from `config.json`) with per-launch bearer authentication (`SHARDIO_DECIDE_API_KEY`), loopback enforcement, `/health` idle detection (`in_flight`), static CUDA graphs (`--cuda-graphs`), and Keystone's ADR 0030 readiness and wake-canary probes.

| Manifest | Model | Format | Weights | GPU tier | Reserved GPU / RAM |
|---|---|---|---|---|---|
| [deployment.yaml](deployment.yaml) | Shardio Decide 1 (27B) | BF16 | 48.6 GB | 80+ GiB | `56GiB` / `8GiB` |
| [deployment-fp8.yaml](deployment-fp8.yaml) | Shardio Decide 1 FP8 (27B) | FineGrainedFP8 (`128×128` E4M3) | 25.9 GB | 32–48 GiB | `30GiB` / `8GiB` |
| [deployment-flash.yaml](deployment-flash.yaml) | Shardio Decide 1 Flash (9B) | BF16 | 15.6 GB | 24 GiB | `20GiB` / `6GiB` |
| [deployment-flash-fp8.yaml](deployment-flash-fp8.yaml) | Shardio Decide 1 Flash FP8 (9B) | FineGrainedFP8 (`128×128` E4M3) | 9.2 GB | 16 GiB | `12GiB` / `6GiB` |

## Run it

Custom engines with `api: decisions` require Keystone 0.5.0 or later (0.5.3 tested below).

### 1. Install `shardio-decide` in a virtual environment

```bash
uv venv --python 3.12 ~/shardio-decide-venv
uv pip install --python ~/shardio-decide-venv/bin/python \
  torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/shardio-decide-venv/bin/python \
  "git+https://github.com/shardioai/decide.git"
```

### 2. Register the custom engine in Keystone

The manifest ([`manifest.yaml`](manifest.yaml)) enables per-launch bearer authentication via `SHARDIO_DECIDE_API_KEY` (keeping secrets out of process arguments), sets `TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1` for the built-in Triton W8A8 FP8 kernel, passes `--device auto --dtype bf16 --cuda-graphs`, and wires Keystone's idle signal to `/health`'s `in_flight` counter:

```yaml
kind: custom_engine
schema_version: 1
api: decisions
version: "0.1.0"
args:
  - --host
  - "{host}"
  - --port
  - "{port}"
  - --model
  - "{model_dir}"
  - --served-name
  - "{served_name}"
  - --device
  - auto
  - --dtype
  - bf16
  - --cuda-graphs
env:
  SHARDIO_DECIDE_API_KEY: "{api_key}"
  TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR: "1"
health: /health
idle:
  url: /health
  json: [in_flight]
```

Register it once on the host:

```bash
keystone engine add --custom ~/shardio-decide-venv/bin/shardio-decide \
  --name shardio-decide \
  --manifest custom/shardio-decide-1/manifest.yaml --yes
```

```text
Registered shardio-decide (custom 0.1.0)

  Executable     /home/me/shardio-decide-venv/bin/shardio-decide
  Arguments      --host {host} --port {port} --model {model_dir} --served-name {served_name} --device auto --dtype bf16 --cuda-graphs
  API            decisions
  Environment    SHARDIO_DECIDE_API_KEY (manifest), TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR (manifest)
  Idle signal    /health json in_flight
  Engine key     per-launch
  Deep park      disabled
  Published      yes
```

### 3. Deploy and start a variant

Pick the deployment file matching your GPU VRAM tier (example: 27B FP8 on a 32–48 GiB GPU, or `deployment.yaml` for 27B BF16 on 80+ GiB, `deployment-flash.yaml` for 9B BF16 on 24 GiB, `deployment-flash-fp8.yaml` for 9B FP8 on 16 GiB):

```bash
keystone deploy model --file custom/shardio-decide-1/deployment-fp8.yaml
keystone start deployment shardio-decide-1-fp8 --wait
```

Keystone downloads and verifies the pinned Hugging Face revision into its model store on the first start, launches `shardio-decide` on loopback with a per-launch `SHARDIO_DECIDE_API_KEY`, waits for `/health`, and proves readiness with its ADR 0030 §3 fixed decision probe.

### 4. Send a decision request

```bash
KEY=$(sed -n 's/^api_key: //p' ~/.local/state/keystone/identity/credentials)
curl -s http://127.0.0.1:8443/v1/systemone \
  -H @- -H 'Content-Type: application/json' \
  -d '{
    "model": "shardio-decide-1-fp8",
    "state": "The ticket says: my card was charged twice for one order.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {
          "billing": "charges, refunds, invoices",
          "shipping": "deliveries and tracking",
          "technical": "bugs and errors"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Is the customer losing money right now?"
      },
      "severity": {
        "type": "score",
        "instructions": "Rate urgency",
        "criteria": ["low", "medium", "high"]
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

### Hopper serving and benchmark summary (measured directly on `shardio-decide --cuda-graphs`)

All four checkpoints were evaluated on Hopper GPUs (H200 for 27B BF16, H100 SXM for 27B FP8 and 9B Flash BF16/FP8) with `0.000000` max probability drift across 30 warm HTTP cycles and `0.0%` canonical choice-order flip rate. Local Artificial Analysis Decision Index v2.1 runs are labeled `aa_v21_proxy` (`official_aa_score: false`).

| Model | Weights | `aa_v21_proxy` | 95% CI vs GLiDE-9B | HTTP p50 / p95 (`--cuda-graphs`) | S4 OOF ECE | When2Call Full | LongBench v2 |
|---|---|---|---|---|---|---|---|
| **Shardio Decide 1 (27B BF16)** | 48.6 GB | **81.78** | `+8.83 [+6.08, +11.36]` | **37.5 ms** / 38.7 ms (H200) | `0.0113` | 92.03% (`ECE 0.0166`) | 48.33% (`ECE 0.2405`) |
| **Shardio Decide 1 FP8 (27B E4M3)** | 25.9 GB (`1.87×`) | **81.62** | `+8.70 [+5.92, +11.28]` | **54.0 ms** / 56.1 ms (H100) | `0.0120` | 95.00% dev | 48.33% (`ECE 0.2022`) |
| **Shardio Decide 1 Flash (9B BF16)** | 15.6 GB | **76.55** | `+3.78 [+1.15, +6.43]` | **21.5 ms** / 22.8 ms (H100) | `0.0161` | 89.84% (`ECE 0.0118`) | 30.00% (`ECE 0.2999`) |
| **Shardio Decide 1 Flash FP8 (9B E4M3)** | 9.2 GB (`1.70×`) | **75.88** | `+3.09 [+0.36, +5.80]` | **26.5 ms** / 27.6 ms (H100) | `0.0122` | 92.00% dev | 30.00% (`ECE 0.3021`) |

### Keystone integration verification

Verified live on Keystone `0.5.3` (`keystone start standalone`, 2026-12-22) using [`manifest.yaml`](manifest.yaml) verbatim:

- All four deployment files (`deployment.yaml`, `deployment-fp8.yaml`, `deployment-flash.yaml`, `deployment-flash-fp8.yaml`) pass `keystone validate config --file`.
- `keystone engine add --custom` registers `shardio-decide` with `API: decisions`, `Engine key: per-launch` (`SHARDIO_DECIDE_API_KEY`), `Idle signal: /health json in_flight`, and `Published: yes`.
- Cold start (`keystone start deployment ... --wait`) passes Keystone's ADR 0030 §3 fixed decision probe; `POST /v1/systemone` returns HTTP `200` with `choice`, `noul`, and `score` answers, `usage.output_tokens: 0`, and Keystone router latency metrics; `POST /v1/chat/completions` returns HTTP `400 api_mismatch`; `keystone stop deployment` followed by warm restart passes Keystone's ADR 0030 §4 wake-canary probability repeatability check.

## Notes

- **One manifest for BF16 and FineGrainedFP8.** `shardio-decide` inspects `config.json` and automatically loads FineGrainedFP8 weights through its CUDA-graph-safe Triton W8A8 blockwise FP8 kernel when quantized, or BF16 otherwise.
- **No parking.** Decision deployments use `residency: restart_only`; Keystone stops the engine when it needs the GPU memory and restarts it on the next request.
- **Text-only in v1.** Requests carrying `images` or `files` return HTTP `400` (`input_unsupported`).
