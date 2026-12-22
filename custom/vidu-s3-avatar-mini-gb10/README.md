# Vidu-S3 Avatar Mini on 1× NVIDIA DGX Spark GB10 (custom engine, `api: videos`)

Asynchronous audio-and-image-driven talking-avatar video generation served
through Keystone's `api: videos` custom-engine contract (`POST /v1/videos`,
`GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}`)
and usable from both the HTTP API and the Keystone Web UI Playground.

## Hardware and software

| Item | Value |
|---|---|
| Hardware | 1× NVIDIA DGX Spark GB10 (128 GB unified memory, `aarch64`, SM121) |
| Model | `Shengshu-AI/Vidu-S3-Avatar-Mini` (quantized `int8` backbone + avatar refiner + `Wan2.2_VAE` + text encoder + `wav2vec`) |
| Attention backend | PyTorch `sdpa` (`VIDU_ATTENTION_BACKEND=sdpa`) |
| Engine adapter | `keystone-vidu-s3-serve` (`0.1.0`, stdlib-only Python 3 HTTP wrapper around `engine.apps.offline_inference avatar --variant mini`) |
| Keystone | `0.5.0`+ (live qualification measured on `0.4.0-dev`, 2026-12-15; `api: videos` contract unchanged in `0.5.x`) |
| Inputs declared | `text`, `image`, `audio` (`max_concurrent_jobs: 1`) |

## Prerequisites

1. **Install Vidu-S3 in its own virtual environment** (outside Keystone) from
   the upstream `Vidu-S3` repository, with PyTorch (`cu130` on GB10) and its
   Python requirements installed.
2. **Download the model root** into your Keystone model store (for example
   `~/models/Vidu-S3-Avatar-Mini/`). The upstream Vidu-S3 weights on Hugging
   Face are license-gated: accept the model license on Hugging Face before
   downloading the `avatar-mini/backbone/quantized`,
   `refiner/avatar/quantized`, and `local/{text_encoder,video_vae,wav2vec}`
   directories.
3. **Make the adapter executable and edit `manifest.yaml`** so `VIDU_REPO_DIR`
   points to your `Vidu-S3` checkout and `VIDU_PYTHON` points to that
   environment's `bin/python` (and optionally set `VIDU_HF_HOME` and
   `VIDU_OFFLINE: "1"` for offline runs):

   ```bash
   chmod +x keystone-vidu-s3-serve
   ```

## Register and deploy

Register the custom engine profile on the host (or standalone box):

```bash
keystone engine add --custom "$(pwd)/keystone-vidu-s3-serve" \
  --name vidu-s3-mini \
  --manifest "$(pwd)/manifest.yaml" \
  --yes
```

Keystone fingerprints `keystone-vidu-s3-serve` and records the manifest's
`api: videos`, `inputs: [text, image, audio]`, `max_concurrent_jobs: 1`,
`/health`, `/idle`, and per-launch `VIDEO_API_KEY` environment binding.

Deploy and start the model:

```bash
keystone deploy model --file deployment.yaml
keystone start deployment vidu-avatar-mini --wait
```

## Try it

### From the Keystone Web UI

Open **Playground** in the Web UI (`keystone open ui`) and pick
`vidu-avatar-mini (videos)`. Attach a portrait image and a WAV audio clip,
enter an optional prompt and duration in seconds, and click **Generate**. The
page polls progress, plays the finished MP4 inline once staged, and lets you
download or delete the artifact (or cancel an active render).

### Over HTTP (`curl`)

Submit a multipart job with a reference portrait image, an audio track, and a
prompt:

```bash
JOB_ID=$(curl -fsS -X POST http://127.0.0.1:8443/v1/videos \
  -H "Authorization: Bearer $KEYSTONE_API_KEY" \
  -F model=vidu-avatar-mini \
  -F prompt="A presenter speaking calmly to the camera in a studio." \
  -F seconds=2 \
  -F image=@portrait.png \
  -F audio=@speech.wav \
  | jq -r .id)
```

Poll status until `completed`:

```bash
curl -fsS "http://127.0.0.1:8443/v1/videos/${JOB_ID}" \
  -H "Authorization: Bearer $KEYSTONE_API_KEY"
```

Download the staged MP4 (still works after the video deployment is stopped or
evicted, until the artifact TTL expires) and delete it when done:

```bash
curl -fsS "http://127.0.0.1:8443/v1/videos/${JOB_ID}/content" \
  -H "Authorization: Bearer $KEYSTONE_API_KEY" \
  -o avatar.mp4

curl -fsS -X DELETE "http://127.0.0.1:8443/v1/videos/${JOB_ID}" \
  -H "Authorization: Bearer $KEYSTONE_API_KEY"
```

## Measured results on 1× GB10 (128 GB unified)

### Live qualification through Keystone (2026-12-15, `0.4.0-dev`)

| Check | Measured result |
|---|---|
| Model discovery (`GET /v1/models`) | Reports `api: videos`, `inputs: [text, image, audio]` |
| Unsupported input rejection | `video` upload rejected `400 input_unsupported` before launch |
| Default-closed callbacks | `callback_url` rejected `400 video_callback_disabled` |
| API mismatch refusal | Chat request to video deployment rejected `400 api_mismatch` |
| End-to-end 2 s avatar render | `306.3 s` wall time; `1,006,546` bytes (`h264` + `aac`, `2.04 s` duration); `409 video_not_ready` while `in_progress` |
| Staged artifact isolation | Private directory `0700`, file `0600`; different API key gets `404 video_not_found` |
| GPU reclamation + post-stop download | Video deployment stopped cleanly, GPU reclaimed by a `12.45 GiB` vLLM chat model (`0.14 s` reply), and `GET /v1/videos/{id}/content` served the identical SHA-256 MP4 afterwards |
| Mid-render cancellation (`DELETE /v1/videos/{id}`) | Job transitioned to `cancelled`; GPU worker (`2,494 MiB`) terminated with `0` lingering GPU processes |

### Longer-clip standalone stage profile on 1× GB10 (2026-12-09)

Measured directly on the same GB10 for a `16.0 s`, `512` resolution `int8`
quantized clip (`735.4 s` total after process-group init):

| Stage | Wall time | Peak allocated | Peak reserved |
|---|---:|---:|---:|
| `prepare_inputs` | `117.0 s` | `17.48 GiB` | `17.62 GiB` |
| `encode_pixels` | `1.1 s` | `2.49 GiB` | `2.92 GiB` |
| `backbone` | `179.6 s` | `25.02 GiB` | `26.16 GiB` |
| `refiner_decode_feedback` | `429.7 s` | `15.16 GiB` | `22.46 GiB` |

Notes:
- The 16 s stage breakdown above is a standalone runtime measurement, not a
  Keystone live qualification run.
- Because `deployment.yaml` sets `resources: {gpu: 32GiB, ram: 16GiB}` and
  `request_deadline: 15m`, increase `request_deadline` if you render
  clips longer than ~16 seconds on a GB10.
- Server-side artifact TTL, storage quotas, and optional completion callbacks
  are configured under `video_artifacts` and `video_callbacks` in the server
  or standalone role document.
