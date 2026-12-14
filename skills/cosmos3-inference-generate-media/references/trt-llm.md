# TensorRT-LLM — distilled from the cookbook notebook

Scope: the TensorRT-LLM VisualGen server flow of `run_with_trt_llm.ipynb` — Cosmos3-Nano, Cosmos3-Super and Cosmos3-Edge text-to-image, text-to-video and image-to-video with or without synchronized audio, and video-to-video — plus the README's "Run with TensorRT-LLM" Quickstart and Notebook walkthrough; the cells this notebook shares with the other backend notebooks are held by payloads.md and are referenced here by section.

## Cosmos3 Generator Audiovisual with TensorRT-LLM

SPDX licence header: see payloads.md § 2.1.

This notebook calls already-running TensorRT-LLM VisualGen servers with direct `curl` requests from Python.

The examples are split into Cosmos3-Nano, Cosmos3-Super, and Cosmos3-Edge sections. Each section is self-contained, so you can run just one. The notebook covers TensorRT-LLM's stable server flow for text-to-image, text-to-video and image-to-video with or without synchronized audio, and video-to-video generation.

`Cosmos3-Edge` is the compact single-GPU checkpoint. TensorRT-LLM serves it for text-to-image, text-to-video, image-to-video, and action forward/inverse dynamics (the action skills cover the latter): Edge has no audio tower, and video-to-video is validated for Nano and Super only.

## 1. Prerequisites

Use a running TensorRT-LLM server with Cosmos3 VisualGen audio and video-to-video support, and set endpoint environment variables before the setup cell if you are not using the local default. Text-to-image uses `/v1/images/generations`; video generation uses `/v1/videos/sync`. Image-to-video uploads multipart `image_reference`, while video-to-video uploads multipart `video_reference`.

Install the `ffmpeg` CLI in the server environment. This notebook explicitly requests browser-compatible MP4, so TensorRT-LLM returns an actionable error if the encoder is unavailable; `ffmpeg` also muxes synchronized audio.

Guardrail prerequisite: see payloads.md § 2.3 (`run_with_trt_llm.ipynb` row).

Endpoint environment variables and their local defaults (`COSMOS3_TRTLLM_BASE_URL`, `COSMOS3_TRTLLM_NANO_BASE_URL`, `COSMOS3_TRTLLM_SUPER_BASE_URL`, `COSMOS3_TRTLLM_EDGE_BASE_URL`, `COSMOS3_TRTLLM_API_KEY`): see payloads.md § 4.5 (`run_with_trt_llm.ipynb` export block).

## 2. Start the Server

Run the TensorRT-LLM VisualGen server before running the request cells. The config YAMLs below come from TensorRT-LLM's Cosmos3 support. To build a checkout from source, follow NVIDIA's [Build from Source](https://nvidia.github.io/TensorRT-LLM/installation/build-from-source.html) guide and then run the commands below from that checkout. Install `ffmpeg` in that environment before serving (`apt-get update && apt-get install -y ffmpeg` on Ubuntu/Debian images).

Skill note (not in the notebook): the stable PyPI `tensorrt-llm` 1.2.x has no VisualGen (`trtllm-serve` rejects `--visual_gen_args`, and Edge fails in the generic LLM loader with KeyError/ValueError `cosmos3_edge`), so `pip install tensorrt-llm` is not a route. The prebuilt-wheel route verified by the skill's eval runs is `tensorrt_llm==1.3.0rc27` — the first release that contains the pinned commit bca6761 — with `torch==2.13.0+cu130` and `torchvision==0.28.0+cu130`, from `https://pypi.nvidia.com` plus the cu130 torch index: `uv pip install --no-config --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 "tensorrt_llm==1.3.0rc27" "torch==2.13.0+cu130" "torchvision==0.28.0+cu130"` (PyPI hosts only sdists of tensorrt_llm, so both flags are required; the rc27 binaries are built against torch 2.13). Do not use 1.3.0rc26 for the image route — its `/v1/images/generations` returns HTTP 500 (see the skill note after the Edge block). Outside the devel container a pip-installed wheel also needs system OpenMPI (`apt-get update && apt-get install -y libopenmpi-dev openmpi-bin ffmpeg`), a seeded venv (`uv venv … --python 3.12 --seed --managed-python --allow-existing --no-config`, so `pip` exists), its CUDA-13 libraries from the cu130 torch index (never symlink `.so.12` to `.so.13`) and a `CUDA_HOME` — point it at the venv's `nvidia/cu13` when no toolkit is installed: `export CUDA_HOME="$(python -c 'import nvidia,os;print(os.path.join(nvidia.__path__[0],"cu13"))')"`; the upstream TensorRT-LLM [Installing on Linux via pip](https://nvidia.github.io/TensorRT-LLM/installation/linux.html) page documents the `libopenmpi-dev` and cu130 torch steps. The upstream `TRTLLM_USE_PRECOMPILED=1 pip install -e .` shortcut does not work for the pinned commit bca6761 (it resolves the unpublished `1.3.0rc26+bca6761ab8`; a wheel path or URL belongs in `TRTLLM_PRECOMPILED_LOCATION`; and the published rc26 binaries lack `trtllm::silu_and_mul_fp8_quantize_1x128_packed_ue8m0`, which the pinned Python needs) — install a complete wheel ≥ 1.3.0rc27 or do the full devel-container build, and keep the checkout only for `examples/visual_gen/configs`. Full recipe: § 7.2 below (Route A, the wheel; § 7.4 is the source build).

### Cosmos3-Nano

From inside the TensorRT-LLM checkout — the directory that contains `examples/` — with TensorRT-LLM installed in the active environment:

```bash
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD}"

trtllm-serve nvidia/Cosmos3-Nano \
  --visual_gen_args "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-nano-1gpu.yaml" \
  --port 8000
```

Skill note (not in the notebook; measured by the skill's eval runs on one H100 80 GB, 2026-10-21/23 — not a notebook figure): the shipped `cosmos3-nano-1gpu.yaml` fits one 80 GB GPU as is — about 50–52 GB peak (50,623–52,147 MiB in `nvidia-smi`) after the default 720x1280x189 warm-up, `/health` ready in ~110–180 s (the long end includes the Hugging Face weight download), and a 1280x720 35-step text-to-image request takes ~6 s. Memory for this pipeline is controlled by the `--visual_gen_args` YAML, not by `trtllm-serve`'s LLM flags (`--max_batch_size`, KV-cache fraction). For text-to-image-only serving on smaller GPUs, copy the YAML, keep `attention_config` VANILLA and `cfg_size=ulysses_size=1`, and restrict the warm-up with `compilation_config: {resolutions: [[192, 320]], num_frames: [1]}` — one eval run sampled 37,705 MiB peak against 52,147 MiB with the default warm-up for the same 1280x720 request (not a controlled benchmark); a `[[720, 1280]]` x 1 warm-up is the natural variant but was not exercised.

### Cosmos3-Super

`Cosmos3-Super` uses the four-GPU config from TensorRT-LLM. The config sets `cfg_size=2`, `ulysses_size=2`, and `parallel_vae_size=4`, so launch exactly four processes.

```bash
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD}"

torchrun --nproc_per_node=4 -m tensorrt_llm.commands.serve \
  nvidia/Cosmos3-Super \
  --visual_gen_args "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-super-4gpu.yaml" \
  --port 8000
```

### Cosmos3-Edge

`Cosmos3-Edge` is the compact 4B Nemotron-dense checkpoint and fits on a single GPU. Its 480p-native generation defaults — 832x480 with 121 frames, 50 UniPC steps on the checkpoint-declared native flow schedule, guidance 5.0, flow shift 3.0 — are read from the checkpoint, so Edge needs no config override:

```bash
trtllm-serve nvidia/Cosmos3-Edge --port 8000
```

TensorRT-LLM serves Edge for text-to-image, text-to-video, and image-to-video. Text-to-image goes to `/v1/images/generations` with `output_type="image"`; the two video modes go to `/v1/videos/sync`. Edge has no audio tower, so `enable_audio` is unavailable. Action forward and inverse dynamics also run on Edge through `/v1/videos/sync` (see the action skills). Requests outside the model card's validated envelope (256p/480p, 50-150 frames, 12-30 FPS) still run and log an advisory line.

#### Cosmos3-Edge-FP8 (static FP8, single GPU)

`nvidia/Cosmos3-Edge-FP8` is a separate Hugging Face repository, not an `fp8` revision of `nvidia/Cosmos3-Edge`. Pass its ID to `trtllm-serve` and do not set `--revision`. It is the same static ModelOpt FP8 recipe on the Edge Nemotron-dense backbone, has no audio tower, and serves text-to-image, text-to-video, image-to-video, and action forward/inverse dynamics. Its `diffusion_step_policy` runs W8A16 on the first three and last three denoising steps and W8A8 in between; the reasoner stays W8A16. Sampling stays on the Edge defaults above. The checkpoint's `quantization_metadata.json` records the calibration sampler, which is not the inference recipe.

Skill note (not in the notebook; verified on `release:1.4.0rc4`, single RTX PRO 6000 Blackwell): `trtllm-serve nvidia/Cosmos3-Edge-FP8 --port 8000` without a VisualGen flag starts the LLM path, and `/v1/images/generations` returns 404. Adding `--enable_visual_gen` reaches VisualGen, but the default torch.compile warm-up then fails with a Triton `NameError: tldevice is not defined` in the static-FP8 quantization kernel. Pass a `--visual_gen_args` YAML that turns compile off:

```bash
cat > "$PWD/cosmos3-edge-fp8-1gpu.yaml" <<'EOF'
torch_compile_config:
  enable: false
EOF

trtllm-serve nvidia/Cosmos3-Edge-FP8 \
  --visual_gen_args "$PWD/cosmos3-edge-fp8-1gpu.yaml" \
  --port 8000
```

**Docker form for one GPU** (skill adaptation). Run this from the calling skill with
`SKILL_DIR` set to its absolute path. Select an allocated GPU by UUID or index
with `COSMOS3_GPU` (default `0`). The shared launcher probes MPI inside the
`release:1.4.0rc4` container before loading the model. On hosts where Open MPI
hangs at UCX initialization it retries the probe with `OMPI_MCA_pml=ob1` only
in that container. Each probe has a 30-second timeout and a five-second kill
grace period. A second failure stops startup. The VisualGen route still needs
`--host 0.0.0.0` inside Docker and the YAML below. The smoke run uses
`TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1` as described under Guardrails.

```bash
set -euo pipefail
COSMOS3_SERVER_DIR=$(mktemp -d)
export COSMOS3_SERVER_DIR
COSMOS3_SERVER="$SKILL_DIR/../cosmos3-inference-generate-media/scripts/docker_server.py"
python3 "$COSMOS3_SERVER" trt-single \
  --runtime nvidia --gpus "device=${COSMOS3_GPU:-0}" --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HOME=/root/.cache/huggingface -e HF_TOKEN \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
  -e TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -- nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc4 \
  bash -lc 'set -e
    printf "torch_compile_config:\\n  enable: false\\n" > /tmp/cosmos3-edge-fp8-1gpu.yaml
    exec trtllm-serve nvidia/Cosmos3-Edge-FP8 --host 0.0.0.0 --port 8000 \
      --visual_gen_args /tmp/cosmos3-edge-fp8-1gpu.yaml'
COSMOS3_TRTLLM_BASE_URL=$(cat "$COSMOS3_SERVER_DIR/url")
export COSMOS3_TRTLLM_BASE_URL COSMOS3_TRTLLM_EDGE_BASE_URL="$COSMOS3_TRTLLM_BASE_URL"
```

The launcher writes the YAML inside the container and waits up to 30 minutes for HTTP 200 on `/health` at the Docker-assigned
loopback port. Use the exports above for both Generate Media and Action clients.
In a new shell restore `COSMOS3_SERVER_DIR` from the printed directory and repeat
the URL exports. After the request, even on failure, run
`python3 "$SKILL_DIR/../cosmos3-inference-generate-media/scripts/docker_server.py" stop`.
In a single launch-and-request script use `trap 'python3 "$COSMOS3_SERVER" stop' EXIT`
after startup. The launcher retains `server.log` in the private directory and checks
removal of the recorded container ID.

Send the Edge requests above to this server (`COSMOS3_TRTLLM_EDGE_BASE_URL`). Measured on that container (warm server, 50 steps, guidance 5.0 for video and 4.0 for text-to-image): text-to-image 640x640 in 1.3 s; text-to-video 832x480, 121 frames, H.264 at 24 fps in about 28 s; image-to-video in about 30 s, both with guardrails off. The outputs decode as expected (checked with `ffprobe -count_frames`): the PNG is 640x640 RGB, and both video modes are H.264, 832x480, 24 fps, 121 frames. The Hub-ID server (`nvidia/Cosmos3-Edge-FP8`, revision 9a55df14) returned a text-to-image PNG of the same size (557,608 bytes) as the local-checkout server, so both serve the same weights. Not measured on H100.

Guardrails (skill note; same container, `release:1.4.0rc4` does not ship `cosmos_guardrail`): with the command above and no further setup the server exits at startup with `Cosmos Guardrail is not installed`. Pick one of the two mechanisms the message names. To keep guardrails on, install the package first, as the message says (`pip install cosmos_guardrail==0.3.2 && pip uninstall -y opencv-python && pip install opencv-python-headless==5.0.0.93`; it needs access to the gated `nvidia/Cosmos-1.0-Guardrail` repository, see payloads.md § 2.3). Verified that way with `use_guardrails: true`: text-to-image 10.2 s (the first request, which loads the guardrail models), text-to-video 35.2 s and image-to-video 39.2 s. To run without them, start the server with `TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1`; you are then responsible for deploying the model without guardrails. Verified: the server then answered text-to-image requests with `use_guardrails` set to `true` and to `false`.

TensorRT-LLM exposes `/health` when the server is ready. This notebook sends Cosmos3 model-specific controls through `extra_params`, so use a TensorRT-LLM release that includes the Cosmos3 VisualGen API schema.

> Skill note (not in the notebook): that release is tensorrt_llm 1.3.0rc27 or later (tested: 1.3.0rc27 with torch 2.13.0+cu130; 1.4.0rc1 also served t2i). Cosmos3-Edge-FP8 (static FP8) additionally needs a release that contains its FP8 path, merged after v1.4.0rc3: `release:1.4.0rc4` is verified for it (see the Cosmos3-Edge-FP8 subsection); the rc27 wheel route is not verified for it. 1.2.x has no VisualGen module; 1.3.0rc26 — the version string of the pinned checkout — returns HTTP 500 on `/v1/images/generations` (NameError `get_steady_clock_now_in_seconds`; a 200 on `/health` does not exercise the image route); 1.3.0rc29 and the 1.4.0rc* line require torch 2.14, a different pairing from this stack's torch 2.13.0+cu130 — do not float to them (1.4.0rc1 served Nano t2i but is unverified for Edge and the distilled students). Complete a `/v1/images/generations` smoke request (HTTP 200 plus a decoded PNG) before trusting readiness.

## 3. Configure Paths and Endpoints

This setup cell only configures repo/output paths and TensorRT-LLM endpoint settings.

Paths: a plain `OUT=outputs` replaces the notebook's `find_repo_root()` / `COSMOS3_AUDIOVISUAL_ROOT` / `COSMOS3_AUDIOVISUAL_OUTPUT_ROOT` plumbing — see payloads.md § 4.1 (its configuration block sets `COSMOS3_AUDIOVISUAL_OUTPUT_ROOT` to `OUT`, so `create_payload` runs unchanged). Endpoints and API key (`DEFAULT_TRTLLM_BASE_URL`; `TRTLLM_ENDPOINTS` for `Cosmos3-Nano`, `Cosmos3-Super`, `Cosmos3-Edge`; `os.environ.setdefault("COSMOS3_TRTLLM_API_KEY", "tensorrt_llm")`): see payloads.md § 4.5 (`run_with_trt_llm.ipynb` block).

## 4. Verify Endpoint Configuration

`api_root_url`, `server_root_url` and `health_url`: see payloads.md § 4.5. The two route helpers of this notebook:

```python
def video_api_url(base_url: str) -> str:
    return f"{api_root_url(base_url)}/videos/sync"


def image_api_url(base_url: str) -> str:
    return f"{api_root_url(base_url)}/images/generations"
```

## 5. Preview Available Inputs

See payloads.md § 3 (asset catalogue; § 3.5 holds this cell's preview rules, including its `assets/videos` listing).

## 6. Define Asset Sets, Payload Helpers, Request Helpers, and Viewer Helpers

The cell defines, in this order:

1. the imports — below;
2. `api_root_url`, `server_root_url`, `health_url`, `video_api_url`, `image_api_url` — a second, identical copy of § 4 (kept once, above);
3. `IMAGE_EXTENSIONS` — see payloads.md § 9.1;
4. `FIXED_SAMPLING`, `EDGE_VIDEO_SAMPLING`, `EDGE_T2I_SAMPLING`, with their comments — see payloads.md § 6.1 (`run_with_trt_llm.ipynb` block);
5. `TRTLLM_EXTRA_PARAMS` — see payloads.md § 6.3;
6. `ASSET_SETS`, with its comment — see payloads.md § 8.7 (`run_with_trt_llm.ipynb` block) and the use-case table below;
7. `asset_path`, `compact_json_file` — see payloads.md § 9.1;
8. `payload_dimensions` — see payloads.md § 7 (`run_with_trt_llm.ipynb` block);
9. `resolve_payload_path` — see payloads.md § 9.1;
10. `create_payload` — see payloads.md § 9.2 (`run_with_trt_llm.ipynb` block);
11. `check_trtllm_server` — see payloads.md § 9.3;
12. `build_trtllm_video_body`, `build_trtllm_image_body` — below;
13. `_auth_headers` — see payloads.md § 9.3;
14. `_require_mp4_response`, `post_video`, `post_image`, `run_trtllm_payload` — below;
15. `display_video`, `view_run` — Jupyter viewer helpers, not migrated; the output discovery rule of `view_run` is in payloads.md § 4.2.

```python
import base64
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def build_trtllm_video_body(payload: dict) -> dict:
    height, width = payload_dimensions(payload)
    body = {
        "prompt": payload["prompt"],
        "size": f"{width}x{height}",
        "seconds": payload.get("seconds", payload["num_frames"] / payload["fps"]),
        "fps": payload["fps"],
        "num_frames": payload["num_frames"],
        "max_sequence_length": payload["max_sequence_length"],
        "seed": payload["seed"],
        "format": "mp4",
        "response_format": "file",
    }
    if payload.get("num_steps") is not None:
        body["num_inference_steps"] = payload["num_steps"]
    if payload.get("guidance") is not None:
        body["guidance_scale"] = payload["guidance"]
    if payload.get("negative_prompt") is not None:
        body["negative_prompt"] = payload["negative_prompt"]
    body["extra_params"] = payload["extra_params"]
    return body


def build_trtllm_image_body(payload: dict) -> dict:
    if not isinstance(payload["prompt"], str):
        raise TypeError("Use compact_json_file(prompt_path) for the text-to-image prompt")
    height, width = payload_dimensions(payload)
    body = {
        "prompt": payload["prompt"],
        "size": f"{width}x{height}",
        "format": "png",
        "response_format": "b64_json",
        "max_sequence_length": payload["max_sequence_length"],
        "seed": payload["seed"],
        "extra_params": payload["extra_params"],
    }
    if payload.get("num_steps") is not None:
        body["num_inference_steps"] = payload["num_steps"]
    if payload.get("guidance") is not None:
        body["guidance_scale"] = payload["guidance"]
    if payload.get("negative_prompt") is not None:
        body["negative_prompt"] = payload["negative_prompt"]
    return body


# _auth_headers: see payloads.md § 9.3


def _require_mp4_response(header_text: str, content_path: Path) -> None:
    if "video/mp4" not in header_text.lower():
        raise RuntimeError(f"Expected video/mp4 response, got headers:\n{header_text}")
    head = content_path.read_bytes()[:16]
    if len(head) < 12 or head[4:8] != b"ftyp":
        raise RuntimeError("TensorRT-LLM returned a non-MP4 payload")


def post_video(*, payload_path: Path, payload: dict, output_stem: Path, model: str) -> Path:
    url = video_api_url(TRTLLM_ENDPOINTS[model])
    tmp_path = Path(f"{output_stem}.tmp")
    header_path = Path(f"{output_stem}.headers.txt")
    error_path = Path(f"{output_stem}.error.txt")
    for path in [tmp_path, header_path, error_path]:
        if path.exists():
            path.unlink()

    body = build_trtllm_video_body(payload)
    cmd = [
        "curl",
        "-sS",
        "--fail-with-body",
        "-X",
        "POST",
        url,
        "-D",
        str(header_path),
        "-H",
        "Accept: video/mp4",
    ]
    cmd += _auth_headers()

    if payload["model_mode"] in {"image2video", "video2video"}:
        form_body = dict(body)
        if "extra_params" in form_body:
            form_body["extra_params"] = json.dumps(form_body["extra_params"], separators=(",", ":"))
        for key, value in form_body.items():
            cmd += ["--form-string", f"{key}={value}"]
        if payload["model_mode"] == "image2video":
            reference_path = resolve_payload_path(payload_path, payload["vision_path"])
            reference_type = "image/jpeg"
            reference_field = "image_reference"
        else:
            reference_path = resolve_payload_path(payload_path, payload["video_path"])
            reference_type = "video/mp4"
            reference_field = "video_reference"
        cmd += ["-F", f"{reference_field}=@{reference_path};type={reference_type}"]
    else:
        cmd += ["-H", "Content-Type: application/json"]
        cmd += ["-d", json.dumps(body, separators=(",", ":"))]

    cmd += ["-o", str(tmp_path)]
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        error_path.write_text((result.stdout or "") + (result.stderr or ""))
        raise RuntimeError(f"TensorRT-LLM request failed with exit code {result.returncode}; see {error_path}")

    header_text = header_path.read_text() if header_path.exists() else ""
    _require_mp4_response(header_text, tmp_path)
    output_path = output_stem.with_suffix(".mp4")
    if output_path.exists():
        output_path.unlink()
    tmp_path.replace(output_path)
    return output_path


def post_image(*, payload: dict, output_stem: Path, model: str) -> Path:
    url = image_api_url(TRTLLM_ENDPOINTS[model])
    response_path = Path(f"{output_stem}.response.json")
    error_path = Path(f"{output_stem}.error.txt")
    for path in [response_path, error_path]:
        if path.exists():
            path.unlink()

    cmd = [
        "curl",
        "-sS",
        "--fail-with-body",
        "-X",
        "POST",
        url,
        "-H",
        "Content-Type: application/json",
        "-d",
        json.dumps(build_trtllm_image_body(payload), separators=(",", ":")),
        "-o",
        str(response_path),
    ]
    cmd += _auth_headers()
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        server_body = response_path.read_text() if response_path.exists() else ""
        error_path.write_text(server_body + (result.stdout or "") + (result.stderr or ""))
        raise RuntimeError(f"TensorRT-LLM request failed with exit code {result.returncode}; see {error_path}")

    response = json.loads(response_path.read_text())
    try:
        image_bytes = base64.b64decode(response["data"][0]["b64_json"], validate=True)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Unexpected TensorRT-LLM image response: {response}") from exc
    if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("TensorRT-LLM returned a non-PNG image payload")
    output_path = output_stem.with_suffix(".png")
    output_path.write_bytes(image_bytes)
    return output_path


def run_trtllm_payload(payload_path: Path, output_dir: str | Path, *, model: str) -> Path:
    payload_path = Path(payload_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(payload_path.read_text())
    output_stem = output_dir / payload["name"]
    endpoint = (
        image_api_url(TRTLLM_ENDPOINTS[model])
        if payload["model_mode"] == "text2image"
        else video_api_url(TRTLLM_ENDPOINTS[model])
    )
    print("endpoint:", endpoint)
    print("payload:", payload_path)
    print("output stem:", output_stem)
    if payload["model_mode"] == "image2video":
        print("input image:", resolve_payload_path(payload_path, payload["vision_path"]))
    if payload["model_mode"] == "video2video":
        print("input video:", resolve_payload_path(payload_path, payload["video_path"]))
    t0 = time.time()
    if payload["model_mode"] == "text2image":
        output_path = post_image(payload=payload, output_stem=output_stem, model=model)
    else:
        output_path = post_video(payload_path=payload_path, payload=payload, output_stem=output_stem, model=model)
    print(f"wrote {output_path} in {time.time() - t0:.1f}s")
    return output_path
```

Workflow sentence that closes the cell: see payloads.md § 11 (`run_with_trt_llm.ipynb` bullet).

## Use cases (collapsed Create Payload / Run / View Results cells)

Every use case ran the same three cells with its own key (the notebook names the variables `<use_case>_payload`, `<use_case>_output`, `<use_case>_model`); shown for `t2i_nano`:

```python
# Create Payload
t2i_nano_payload, t2i_nano_output, t2i_nano_model = create_payload("t2i_nano")

# Run
check_trtllm_server(t2i_nano_model)
run_trtllm_payload(t2i_nano_payload, t2i_nano_output, model=t2i_nano_model)

# View Results: view_run(t2i_nano_output) — Jupyter viewer, not migrated; its output discovery rule is in payloads.md § 4.2
```

The table lists every spec exactly as `ASSET_SETS` defines it (verbatim in payloads.md § 8.7). What `create_payload` adds on top (`TRTLLM_EXTRA_PARAMS`, `enable_audio`, `output_type` for `text2image`, the per-mode negative prompt, the `sampling` tables): see payloads.md § 6.1–6.3, § 3.3 and § 9.2 (`run_with_trt_llm.ipynb` block); payload field → request field: see payloads.md § 10; output naming and the exported `COSMOS3_TRT_LLM_*` variables: see payloads.md § 4.2 and § 4.3.

| Use case     | Notebook section                    | `model`         | `mode`        | `prompt`                                                   | `image` / `video`                                                  | `negative_prompt`                                     | `enable_audio` | `sampling` (absent → `FIXED_SAMPLING`) | `extra_params`                                                                                           | Output (`<OUT>/trt_llm/<use_case>/`) |
| ------------ | ----------------------------------- | --------------- | ------------- | ---------------------------------------------------------- | ------------------------------------------------------------------ | ----------------------------------------------------- | -------------- | -------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `t2i_nano`   | Nano: Text to Image                 | `Cosmos3-Nano`  | `text2image`  | `assets/prompts/text2image/robot_draping.json`             | —                                                                  | —                                                     | —              | —                                      | —                                                                                                        | `t2i_nano.png`                       |
| `t2v_nano`   | Nano: Text to Video Without Audio   | `Cosmos3-Nano`  | `text2video`  | `assets/prompts/text2video/robot_kitchen.json`             | —                                                                  | —                                                     | —              | —                                      | —                                                                                                        | `t2v_nano.mp4`                       |
| `t2av_nano`  | Nano: Text to Video with Audio      | `Cosmos3-Nano`  | `text2video`  | `assets/prompts/text2video/robot_pouring_water_audio.json` | —                                                                  | —                                                     | `True`         | —                                      | —                                                                                                        | `t2av_nano.mp4`                      |
| `i2v_nano`   | Nano: Image to Video Without Audio  | `Cosmos3-Nano`  | `image2video` | `assets/prompts/image2video/humanoid_robot.json`           | `assets/images/image2video/humanoid_robot.jpg`                     | —                                                     | —              | —                                      | —                                                                                                        | `i2v_nano.mp4`                       |
| `i2av_nano`  | Nano: Image to Video with Audio     | `Cosmos3-Nano`  | `image2video` | `assets/prompts/image2video/coastal_road_audio.json`       | `assets/images/image2video/coastal_road_audio.jpg`                 | —                                                     | `True`         | —                                      | —                                                                                                        | `i2av_nano.mp4`                      |
| `v2v_nano`   | Nano: Video to Video                | `Cosmos3-Nano`  | `video2video` | `assets/prompts/image2video/car_driving.json`              | `assets/videos/car_driving_plain.mp4` (not vendored in this skill) | `assets/negative_prompts/image2video/neg_prompt.json` | —              | —                                      | `{"use_system_prompt": True, "condition_video_latent_indexes": [0, 1], "condition_video_keep": "first"}` | `v2v_nano.mp4`                       |
| `t2i_super`  | Super: Text to Image                | `Cosmos3-Super` | `text2image`  | `assets/prompts/text2image/robot_draping.json`             | —                                                                  | —                                                     | —              | —                                      | —                                                                                                        | `t2i_super.png`                      |
| `t2v_super`  | Super: Text to Video Without Audio  | `Cosmos3-Super` | `text2video`  | `assets/prompts/text2video/robot_kitchen.json`             | —                                                                  | —                                                     | —              | —                                      | —                                                                                                        | `t2v_super.mp4`                      |
| `t2av_super` | Super: Text to Video with Audio     | `Cosmos3-Super` | `text2video`  | `assets/prompts/text2video/robot_pouring_water_audio.json` | —                                                                  | —                                                     | `True`         | —                                      | —                                                                                                        | `t2av_super.mp4`                     |
| `i2v_super`  | Super: Image to Video Without Audio | `Cosmos3-Super` | `image2video` | `assets/prompts/image2video/humanoid_robot.json`           | `assets/images/image2video/humanoid_robot.jpg`                     | —                                                     | —              | —                                      | —                                                                                                        | `i2v_super.mp4`                      |
| `i2av_super` | Super: Image to Video with Audio    | `Cosmos3-Super` | `image2video` | `assets/prompts/image2video/coastal_road_audio.json`       | `assets/images/image2video/coastal_road_audio.jpg`                 | —                                                     | `True`         | —                                      | —                                                                                                        | `i2av_super.mp4`                     |
| `v2v_super`  | Super: Video to Video               | `Cosmos3-Super` | `video2video` | `assets/prompts/image2video/car_driving.json`              | `assets/videos/car_driving_plain.mp4` (not vendored in this skill) | `assets/negative_prompts/image2video/neg_prompt.json` | —              | —                                      | `{"use_system_prompt": True, "condition_video_latent_indexes": [0, 1], "condition_video_keep": "first"}` | `v2v_super.mp4`                      |
| `t2i_edge`   | Edge: Text to Image                 | `Cosmos3-Edge`  | `text2image`  | `assets/prompts/text2image/robot_draping.json`             | —                                                                  | —                                                     | —              | `EDGE_T2I_SAMPLING`                    | `{"output_type": "image"}`                                                                               | `t2i_edge.png`                       |
| `t2v_edge`   | Edge: Text to Video                 | `Cosmos3-Edge`  | `text2video`  | `assets/prompts/text2video/robot_kitchen.json`             | —                                                                  | —                                                     | —              | `EDGE_VIDEO_SAMPLING`                  | —                                                                                                        | `t2v_edge.mp4`                       |
| `i2v_edge`   | Edge: Image to Video                | `Cosmos3-Edge`  | `image2video` | `assets/prompts/image2video/car_driving_edge.json`         | `assets/images/image2video/car_driving.jpg`                        | —                                                     | —              | `EDGE_VIDEO_SAMPLING`                  | —                                                                                                        | `i2v_edge.mp4`                       |

## Cosmos3-Nano Examples

Use cases for the `Cosmos3-Nano` model. This section is self-contained; you can run it without the Cosmos3-Super section below.

### Nano: Text to Image

Nano text-to-image generation using a structured JSON prompt. TensorRT-LLM returns a base64-encoded PNG from `/v1/images/generations`.

### Nano: Text to Video Without Audio

Nano text-to-video generation using a structured JSON prompt, with audio disabled.

### Nano: Text to Video with Audio

Nano text-to-video generation with synchronized audio. The payload enables `enable_audio` in TensorRT-LLM's Cosmos3 `extra_params`; `ffmpeg` muxes the generated audio into the MP4 response.

### Nano: Image to Video Without Audio

Nano image-to-video generation using its paired image asset, with audio disabled.

### Nano: Image to Video with Audio

Nano image-to-video generation using its paired coastal-road image and synchronized audio prompt. The reference image is uploaded as multipart `image_reference`, and `enable_audio` is set in `extra_params`.

### Nano: Video to Video

Nano video-to-video generation using a checked-in MP4 `video_reference`. TensorRT-LLM forwards the encoded video to each worker for NVDEC decoding. `condition_video_latent_indexes=[0, 1]` pins the first two output latent frames, which consumes the first five pixel frames of the reference.

## Cosmos3-Super Examples

The same use cases for the larger `Cosmos3-Super` model. This section is self-contained; you can run it without the Cosmos3-Nano section above.

### Super: Text to Image

Super text-to-image generation using the same structured JSON prompt. TensorRT-LLM returns a base64-encoded PNG from `/v1/images/generations`.

### Super: Text to Video Without Audio

Super text-to-video generation using the same structured JSON prompt, with audio disabled.

### Super: Text to Video with Audio

Super text-to-video generation with synchronized audio using the same `enable_audio` request contract as Nano.

### Super: Image to Video Without Audio

Super image-to-video generation using its paired image asset, with audio disabled.

### Super: Image to Video with Audio

Super image-to-video generation using the paired coastal-road image and synchronized audio prompt.

### Super: Video to Video

Super video-to-video generation using the same reference-video request shape and conditioning controls as Nano, against the `Cosmos3-Super` endpoint.

## Cosmos3-Edge Examples

Use cases for the compact single-GPU `Cosmos3-Edge` checkpoint. This section is self-contained; you can run it without the Cosmos3-Nano and Cosmos3-Super sections above.

TensorRT-LLM serves Edge for text-to-image, text-to-video, and image-to-video. There is no audio variant (Edge has no audio tower) and no video-to-video case (validated for Nano and Super only); action runs on Edge too, but its cases live in the action skills.

Edge runs a different shape from Nano and Super: video requests use 832x480 with 121 frames, 50 UniPC steps and guidance 5.0, and text-to-image uses Edge's native 640x640 with guidance 4.0. These come from `EDGE_VIDEO_SAMPLING` and `EDGE_T2I_SAMPLING` in the helper cell above.

### Edge: Text to Image

Edge text-to-image generation using the same structured JSON prompt as the Nano and Super sections, at Edge's native 640x640.

This case runs **native image mode**: it posts to `/v1/images/generations` with `output_type="image"` in `extra_params` and decodes the base64 PNG from the response. That flag is what selects the image path — without it the server runs video mode, and video mode defaults the negative prompt to Cosmos3's video negative prompt, whose motion and frame-to-frame artifact terms have no meaning for a still. The images API carries no frame or frame-rate fields, so the request sends none.

### Edge: Text to Video

Edge text-to-video generation using the same structured JSON prompt, at 832x480 with 121 frames. Audio is never enabled for Edge.

### Edge: Image to Video

Edge image-to-video generation from the coastal-road dashcam frame. This case uses the Edge variant of the prompt asset, whose timeline describes the 5-second, 121-frame Edge clip rather than the longer Nano/Super clip. The reference image is uploaded as multipart `input_reference`.

## Quickstart (cookbook README)

### Quickstart

Set up the environment and start the server:
[TensorRT-LLM setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#tensorrt-llm-generator). The notebook targets the
OpenAI-compatible VisualGen API served by `trtllm-serve`.

Send a text-to-video request with the synchronous video API:

```python
import json
import os
from pathlib import Path

import requests

prompt = json.load(open("assets/prompts/text2video/robot_kitchen.json"))
negative = json.load(open("assets/negative_prompts/text2video/neg_prompt.json"))

response = requests.post(
    os.environ.get("COSMOS3_TRTLLM_BASE_URL", "http://localhost:8000").rstrip("/") + "/v1/videos/sync",
    json={
        "prompt": json.dumps(prompt, ensure_ascii=True, separators=(",", ":")),
        "negative_prompt": json.dumps(negative, ensure_ascii=True, separators=(",", ":")),
        "size": "1280x720",
        "seconds": 189 / 24,
        "fps": 24,
        "num_frames": 189,
        "num_inference_steps": 35,
        "guidance_scale": 6.0,
        "max_sequence_length": 4096,
        "seed": 0,
        "format": "mp4",
        "response_format": "file",
        "extra_params": {
            "use_resolution_template": False,
            "use_duration_template": False,
            "use_system_prompt": False,
            "use_guardrails": True,
        },
    },
    headers={"Accept": "video/mp4"},
)
response.raise_for_status()
if (
    "video/mp4" not in response.headers.get("content-type", "")
    or response.content[4:8] != b"ftyp"
):
    raise RuntimeError("TensorRT-LLM did not return browser-compatible MP4")
Path("/tmp/cosmos3_t2v_trtllm.mp4").write_bytes(response.content)
```

For image-to-video, post multipart form data to the same endpoint with the
reference image under `image_reference`. To generate synchronized audio for a
text-to-video or image-to-video request, add `"enable_audio": True` to
`extra_params`. Keep `ffmpeg` installed in the server environment so TensorRT-LLM
can mux the generated audio into MP4. Explicit `format=mp4` makes a missing
encoder fail early instead of returning browser-incompatible AVI.

For video-to-video, upload an MP4 reference under `video_reference`.
TensorRT-LLM forwards the encoded bytes to
the Cosmos3 workers, which decode the conditioning window with NVDEC:

```python
import json
import os
from pathlib import Path

import requests

source_video = Path("assets/videos/car_driving_plain.mp4").resolve()  # not vendored in this skill
v2v_prompt = json.load(open("assets/prompts/image2video/car_driving.json"))
v2v_negative = json.load(open("assets/negative_prompts/image2video/neg_prompt.json"))

with source_video.open("rb") as video_file:
    response = requests.post(
        os.environ.get("COSMOS3_TRTLLM_BASE_URL", "http://localhost:8000").rstrip("/") + "/v1/videos/sync",
        data={
            "prompt": json.dumps(v2v_prompt, ensure_ascii=True, separators=(",", ":")),
            "negative_prompt": json.dumps(v2v_negative, ensure_ascii=True, separators=(",", ":")),
            "size": "1280x720",
            "num_frames": "189",
            "fps": "24",
            "num_inference_steps": "35",
            "guidance_scale": "6.0",
            "max_sequence_length": "4096",
            "seed": "0",
            "format": "mp4",
            "response_format": "file",
            "extra_params": json.dumps(
                {
                    "use_resolution_template": False,
                    "use_duration_template": False,
                    "use_system_prompt": True,
                    "use_guardrails": True,
                    "condition_video_latent_indexes": [0, 1],
                    "condition_video_keep": "first",
                },
                separators=(",", ":"),
            ),
        },
        files={"video_reference": (source_video.name, video_file, "video/mp4")},
        headers={"Accept": "video/mp4"},
    )
response.raise_for_status()
if (
    "video/mp4" not in response.headers.get("content-type", "")
    or response.content[4:8] != b"ftyp"
):
    raise RuntimeError("TensorRT-LLM did not return browser-compatible MP4")
Path("/tmp/cosmos3_v2v_trtllm.mp4").write_bytes(response.content)
```

`condition_video_latent_indexes` identifies clean latent frames in the output;
with `[0, 1]`, TensorRT-LLM consumes the first five pixel frames from the input.
Set `condition_video_keep` to `"last"` to condition on the corresponding tail
window instead.

For text-to-image, send JSON to `/v1/images/generations` with `format=png`,
`response_format=b64_json`, and `extra_params.output_type="image"`, then
base64-decode `data[0].b64_json`. This produces a PNG image instead of wrapping
one frame in a video container.

To run **Cosmos3-Edge** instead, serve `nvidia/Cosmos3-Edge` on a single GPU with
no config override (`trtllm-serve nvidia/Cosmos3-Edge --port 8000`) and send
Edge's 480p-native shape: `"size": "832x480"`, `"num_frames": 121`,
`"num_inference_steps": 50`, and `"guidance_scale": 5.0`. Text-to-image is a
native image request: post to `/v1/images/generations` with
`"output_type": "image"` in `extra_params`, Edge's native `"size": "640x640"`,
and `"guidance_scale": 4.0`. That flag selects the image path; without it the
server runs video mode and defaults the negative prompt to Cosmos3's video
negative prompt, whose motion and frame-to-frame artifact terms do not apply to
a still. The images API carries no frame or frame-rate fields. Flow shift (3.0)
rides the checkpoint-declared native flow schedule, so requests do not send it.
TensorRT-LLM serves Edge for text-to-image, text-to-video, image-to-video, and
action forward/inverse dynamics (the action skills): Edge has no audio tower, so
`enable_audio` is unavailable, and video-to-video is validated for Nano
and Super. Edge support landed in TensorRT-LLM PR
[#16773](https://github.com/NVIDIA/TensorRT-LLM/pull/16773).

The TRT-LLM notebook always sends model-specific `extra_params`, so use a
TensorRT-LLM release with the Cosmos3 VisualGen API schema. The notebook sets
request-level `max_sequence_length=4096` for longer structured JSON prompts.

Skill note (not in the README): see the skill note under § 2 Cosmos3-Edge (after the Edge launch block) for the concrete release (≥ 1.3.0rc27).

### Notebook walkthrough

`run_with_trt_llm.ipynb` is the full tutorial for the
TensorRT-LLM backend: it walks through text-to-image, text-to-video and
image-to-video with or without synchronized audio, and video-to-video requests
against an already-running VisualGen server. It also includes a dedicated
Cosmos3-Edge section with 480p text-to-image, text-to-video, and image-to-video
examples. Server launch options (Nano, Super, and Edge, FP8 dynamic
quantization, CFG parallelism, Ulysses, and parallel VAE) live in the
[shared environment setup guide](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#tensorrt-llm-generator).

## 7. Skill notes (not in the notebook) — install routes, serve commands and image-route facts (from SKILL.md Variant 5)

Skill-authored text moved here from SKILL.md on 2026-10-27 (layout change only; wording unchanged apart from pointers and lead-ins that had to follow the text). Nothing in this section is notebook text; SKILL.md keeps a one-line pointer at each former location.

### 7.1 Hard prerequisite: a VisualGen-capable TensorRT-LLM (SKILL.md Variant 5)

Setup guide: "Use a TensorRT-LLM build that includes the Cosmos3 VisualGen backend
and the modality required by your notebook. Install TensorRT-LLM following its
upstream documentation." Hard prerequisite (eval-verified): Cosmos3 VisualGen is NOT in
stable PyPI tensorrt-llm 1.2.x (`trtllm-serve` has no `--visual_gen_args`; Edge fails in
the generic loader with `KeyError` / `ValueError` `cosmos3_edge`). Use a pre-release wheel
that contains commit bca6761 — first: 1.3.0rc27 — or the devel-container source build. Do
not reuse the Reasoner section's `release:1.3.0rc22`. Skill note (not in the notebook): the setup guide pins TensorRT-LLM
commit `cc63e66` since #332; this skill's routes were validated at `bca6761` / 1.3.0rc27 and keep those pins until a
re-run moves them together.

### 7.2 Skill launch script (not in the notebook) — Route A: prebuilt wheel on a bare GPU host (SKILL.md Variant 5)

**Route A (default: bare GPU host, no Docker)** — the prebuilt wheel (verified by the eval
runs on 1x H100 80 GB with a CUDA 13 driver and no CUDA toolkit; the upstream TensorRT-LLM
pip-install guide, <https://nvidia.github.io/TensorRT-LLM/installation/linux.html>, lists
the same OpenMPI and cu130 torch-index steps):

Run this as one Bash script in a writable workspace. Set `SKILL_DIR` to the absolute
directory of the calling skill, including when following the Action or Transfer recipes.
The [standalone installer](../scripts/install-standalone.sh) selects uv 0.13.15 for this
environment only. It targets a managed Python 3.12 and the NVIDIA and cu130 indexes.
The rc27 wheel requires the PyTorch 2.13 CUDA 13 build and prerelease dependencies
of CUTLASS DSL and FlashAttention. Its CUDA libraries come from `nvidia/cu13` in
the venv. Keep rc27 for the image routes even though the YAML checkout reports rc26.

```bash
set -euo pipefail
media_skill="${SKILL_DIR:-$PWD}"
if [[ ! -f "$media_skill/scripts/install-standalone.sh" ]]; then
  media_skill="$media_skill/../cosmos3-inference-generate-media"
fi
test -f "$media_skill/scripts/install-standalone.sh" || {
  echo "Set SKILL_DIR to the installed calling skill directory." >&2
  exit 1
}

# Debian/Ubuntu. Skip apt when the tools are already installed.
if ! command -v git >/dev/null || ! command -v mpicc >/dev/null || ! command -v mpirun >/dev/null ||
   ! ffmpeg -version >/dev/null 2>&1 || ! ffprobe -version >/dev/null 2>&1; then
  apt=(apt-get)
  if (( EUID != 0 )); then apt=(sudo apt-get); fi
  "${apt[@]}" update
  "${apt[@]}" install -y git libopenmpi-dev openmpi-bin ffmpeg
fi
ffmpeg -version >/dev/null
ffprobe -version >/dev/null

export TRTLLM_VENV="${TRTLLM_VENV:-$PWD/.venv-trtllm}"
bash "$media_skill/scripts/install-standalone.sh" trtllm
source "$TRTLLM_VENV/bin/activate"
CUDA_HOME=$("$TRTLLM_VENV/bin/python" -I -c 'import nvidia,os; print(os.path.join(nvidia.__path__[0], "cu13"))')
export CUDA_HOME
test -d "$CUDA_HOME"
# Check the installed wheel and the serve subcommand before fetching weights.
"$TRTLLM_VENV/bin/python" -I -c 'import tensorrt_llm; print(tensorrt_llm.__version__)'
"$TRTLLM_VENV/bin/trtllm-serve" serve --help | grep visual_gen_args >/dev/null || {
  echo "This tensorrt_llm has no Cosmos3 VisualGen" >&2
  exit 1
}

# The checkout supplies YAML only. Keep the shell outside it so Python imports the wheel.
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD/TensorRT-LLM}"
config_rev=bca6761ab84fbcd58fc7f914eade7de48b32e35e
if [[ ! -e "$TRTLLM_ROOT" ]]; then
  git init "$TRTLLM_ROOT"
  git -C "$TRTLLM_ROOT" fetch --depth 1 https://github.com/NVIDIA/TensorRT-LLM.git "$config_rev"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$TRTLLM_ROOT" checkout --detach "$config_rev"
fi
if [[ "$(git -C "$TRTLLM_ROOT" rev-parse HEAD)" != "$config_rev" ||
      ! -d "$TRTLLM_ROOT/examples/visual_gen/configs" ]]; then
  echo "Use a fresh TRTLLM_ROOT path or the pinned checkout $config_rev." >&2
  exit 1
fi
```

### 7.3 Pinned checkout: fetch the SHA directly; configs only (SKILL.md Variant 5)

Do not `git clone --depth 1` the repo and then `git checkout <pin>`: a shallow clone of main
does not contain the pinned commit and the checkout fails as if the commit did not exist —
fetch the SHA directly as above (the commit exists: 2026-09-09, 1.3.0rc26). The checkout is
only the source of `examples/visual_gen/configs/*.yaml` for Nano, Super and the 4-Step
students; never put it on `PYTHONPATH` or `pip install -e` it over an installed wheel. Edge
(`trtllm-serve nvidia/Cosmos3-Edge`, no config override) needs no checkout on the wheel path.

For a new server shell after Route A, start in the same writable workspace as § 7.2.
Keep the working directory outside `TRTLLM_ROOT` to prevent the checkout from
shadowing the installed wheel. If you chose custom paths, export them first.

```bash
export TRTLLM_VENV="${TRTLLM_VENV:-$PWD/.venv-trtllm}"
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD/TensorRT-LLM}"
source "$TRTLLM_VENV/bin/activate" || exit 1
CUDA_HOME=$("$TRTLLM_VENV/bin/python" -I -c 'import nvidia,os; print(os.path.join(nvidia.__path__[0], "cu13"))') || exit 1
export CUDA_HOME
test -d "$CUDA_HOME" && test -x "$TRTLLM_VENV/bin/trtllm-serve" || exit 1
```

### 7.4 Skill launch script (not in the notebook) — Route B: source build in the devel container (SKILL.md Variant 5)

**Route B (source build in the devel container)** — the setup guide's path, "the right path
when you need a checkout that contains a recent Cosmos3 VisualGen change before it is
available in your installed package or release image":

```bash
apt-get update && apt-get -y install git git-lfs && git lfs install
git clone https://github.com/NVIDIA/TensorRT-LLM.git && cd TensorRT-LLM
git checkout bca6761ab84fbcd58fc7f914eade7de48b32e35e && git submodule update --init --recursive && git lfs pull
# Pick a devel tag from the upstream build-from-source guide or NGC, then inside
#   docker run --rm -it --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --gpus=all \
#     --volume "$PWD":"$PWD" --workdir "$PWD" nvcr.io/nvidia/tensorrt-llm/devel:<tag>
apt-get update && apt-get -y install ffmpeg
python3 scripts/build_wheel.py --use_ccache --skip_building_wheel --linking_install_binary
pip install -e .
```

### 7.5 Why not the `TRTLLM_USE_PRECOMPILED=1` shortcut (SKILL.md Variant 5)

Do not use the setup guide's Python-only shortcut `TRTLLM_USE_PRECOMPILED=1 pip install -e .`
on this checkout. For an editable install setup.py resolves `tensorrt_llm==1.3.0rc26+bca6761ab8`,
which is not published (pypi.nvidia.com carries only tagged builds — 1.3.0rc26 and 1.3.0rc27
around the pin — never a `+<sha>` local version); the value of
`TRTLLM_USE_PRECOMPILED` is a version string, so a local wheel path or URL has to go in
`TRTLLM_PRECOMPILED_LOCATION`; and the published 1.3.0rc26 binaries predate bca6761 by 126
commits, so the pinned Python fails at import with
`operator trtllm::silu_and_mul_fp8_quantize_1x128_packed_ue8m0 does not exist`. The download
also needs `pip` in the build environment (absent in a uv venv) and the editable install
compiles `llist` (needs a C compiler). Either run the full source build above inside the
devel container, or install one complete published wheel — `tensorrt_llm==1.3.0rc27`, the
first tag that contains bca6761 (Route A) — and keep the checkout only for
`examples/visual_gen/configs`; never mix the checkout's Python or its dependency set with
release binaries.

### 7.6 Only if you keep guardrails on (SKILL.md Variant 5)

**Only if you keep guardrails on** (not the smoke path: the serve blocks (§ 7.7 below)
`export TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1` and the request bodies send `use_guardrails: false`).
Setup guide, TensorRT-LLM Generator: `pip install cosmos_guardrail==0.3.2` — 0.3.2 copies its NLTK data
out of the Hugging Face cache on first use, so the guide's former "Server-side NLTK data setup" step is gone
(#332). It requires `transformers>=5`, so it resolves only on a VisualGen-capable TensorRT-LLM (1.3.0rc26+ pins
`transformers==5.5.4`); on the stable 1.2.1 wheel (`transformers==4.57.3`) pip refuses it. On
headless servers follow with the guide's headless OpenCV swap
(`pip uninstall -y opencv-python && pip install opencv-python-headless==5.0.0.93`,
<../../cookbooks/cosmos3/README.md#tensorrt-llm-generator>).

### 7.7 Skill launch script (not in the notebook) — serve commands: Edge, Nano, Super (SKILL.md Variant 5)

Run the serve commands with `TRTLLM_ROOT` pointing at the pinned checkout (Nano/Super/4-Step
read their YAML from it; Edge needs none) and TensorRT-LLM, OpenMPI and `ffmpeg` installed
and `CUDA_HOME` set (install in § 7.2, then activate in § 7.3). Notebook: "to disable [guardrails], set `TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1`
before starting the server or set `use_guardrails` to `False` in the request `extra_params`":

```bash
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD}"
test -d "$TRTLLM_ROOT/examples/visual_gen/configs" \
  || echo "TRTLLM_ROOT=$TRTLLM_ROOT does not look like a TensorRT-LLM checkout"
export TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1
trtllm-serve nvidia/Cosmos3-Edge --port 8000              # Edge: single GPU, no config override
trtllm-serve nvidia/Cosmos3-Nano \
  --visual_gen_args "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-nano-1gpu.yaml" --port 8000
# Super: torchrun --nproc_per_node=4 -m tensorrt_llm.commands.serve nvidia/Cosmos3-Super \
#   --visual_gen_args "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-super-4gpu.yaml" --port 8000
```

### 7.8 Explicit serve form, Nano YAML memory, `compilation_config`, headless pointer (SKILL.md Variant 5)

`trtllm-serve serve <model> …` is the explicit equivalent of the implicit form of § 7.7
(the form one eval run used on 1.4.0rc1; the implicit form is verified on 1.3.0rc26 and
1.3.0rc27). The shipped Nano YAML fits one 80 GB GPU
(~50–52 GB peak after the default 720x1280x189 warm-up; ready in ~2–3 min — measured by
the eval runs on one H100 80 GB, not a notebook figure). Memory for this pipeline is
controlled by the `--visual_gen_args` YAML, not by trtllm-serve's LLM flags
(`--max_batch_size`, KV-cache fraction). For t2i-only serving on smaller GPUs copy
`cosmos3-nano-1gpu.yaml`, keep `attention_config` VANILLA and `cfg_size=ulysses_size=1`,
and restrict the warm-up with `compilation_config: {resolutions: [[192, 320]], num_frames: [1]}`
(one eval run: 37,705 MiB sampled peak vs 52,147 MiB, same 1280x720 request; not a
controlled benchmark); a `[[720, 1280]]` x 1 warm-up is the natural variant but was not
exercised. Headless launch / teardown: see the pattern in skill-notes.md § 4 (the notebook's `check_trtllm_server`, payloads.md § 9.3, is the poll).

### 7.9 Image-route facts: rc26 diagnosis, `output_type`, sampling per model (SKILL.md Variant 5)

A 200 on `/health` does not exercise the image route: if the first
`/v1/images/generations` call answers HTTP 500 with "name 'get_steady_clock_now_in_seconds'
is not defined", the server is tensorrt_llm 1.3.0rc26 — reinstall 1.3.0rc27 with torch
2.13.0+cu130; do not debug the payload.

Text-to-image is a native image request (README, "Edge: Text to Image"): it posts to
`/v1/images/generations` with `output_type="image"` in `extra_params` — "that flag is
what selects the image path; without it the server runs video mode, and video mode
defaults the negative prompt to Cosmos3's video negative prompt" — with `format: "png"`,
`response_format: "b64_json"` and no frame or frame-rate fields; decode `data[0].b64_json`.
Edge t2i runs at its native 640x640, guidance 4.0, 50 steps (`EDGE_T2I_SAMPLING`);
Nano/Super use `FIXED_SAMPLING` (1280x720, 35 steps, guidance 6.0); `max_sequence_length`
4096.

#### Image requests from Bash

The [image helper](../scripts/trtllm_image.py) wraps the compact prompt string in
the outer JSON body. A shell heredoc that inserts the raw JSON object as `prompt`
will receive HTTP 422. Keep the request file intact. The model choice controls
sampling and must match the running server. Set `model` to `edge`, `edge-fp8` or `nano`.
For a custom structured prompt, append `--prompt /path/to/prompt.json` to the
request command.

After the server passes the readiness check, run the smoke request in a writable
directory with the URL exported by the launcher. Omit `--no-guardrails` to use
the notebook's default. The decoder checks base64 and the PNG signature before
writing the file, as in `post_image`. Verify the output dimensions separately.

```bash
set -euo pipefail
model=edge-fp8
helper="$SKILL_DIR/scripts/trtllm_image.py"
base=${COSMOS3_TRTLLM_BASE_URL:-http://localhost:8000}
if [[ $model == nano ]]; then
  base=${COSMOS3_TRTLLM_NANO_BASE_URL:-$base}
else
  base=${COSMOS3_TRTLLM_EDGE_BASE_URL:-$base}
fi
base=${base%/}
python3 "$helper" request "$model" --no-guardrails > request.json
curl --fail-with-body -sS "${base%/v1}/v1/images/generations" \
  -H "Authorization: Bearer ${COSMOS3_TRTLLM_API_KEY:-tensorrt_llm}" \
  -H 'Content-Type: application/json' --data-binary @request.json -o response.json
python3 "$helper" decode response.json image.png
```
