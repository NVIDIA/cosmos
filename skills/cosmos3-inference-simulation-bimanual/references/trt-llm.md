<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos3-Nano-Sim-Bimanual with TensorRT-LLM

Serve `nvidia/Cosmos3-Nano-Sim-Bimanual` with the TensorRT-LLM VisualGen server
and generate the two examples of the [vLLM-Omni reference](vllm-omni.md): the
unified-action AgiBot 001 example and the mixed-domain `agibot_mixed_028`
example. Both use seed 2026 and 30 FPS.

The model predicts video from the supplied actions; it does not choose robot
actions. TensorRT-LLM generates the rollout chunk by chunk over a K/V cache and
returns it as a tensor payload. The client encodes the frames to MP4.

## 1. Prerequisites

- Linux with one NVIDIA GPU. The examples were validated on one GB200.
- A TensorRT-LLM source build at commit
  [`cae2a0e5f8`](https://github.com/NVIDIA/TensorRT-LLM/commit/cae2a0e5f8a66936b81409179eb3ec970fe44ffc)
  or later on `main`. Cosmos3 Nano Sim support landed in
  [TensorRT-LLM #22907](https://github.com/NVIDIA/TensorRT-LLM/pull/22907); no
  release contains it yet.
- FFmpeg with FFprobe, and Hugging Face read access to
  `nvidia/Cosmos3-Nano-Sim-Bimanual`.

## 2. Build TensorRT-LLM

Clone TensorRT-LLM, check out the validated commit and follow the upstream
[build-from-source instructions](https://nvidia.github.io/TensorRT-LLM/installation/build-from-source.html).
Install the result into the Python environment that runs `trtllm-serve`. The
same checkout supplies the serving config below.

```bash
git clone https://github.com/NVIDIA/TensorRT-LLM.git
git -C TensorRT-LLM checkout cae2a0e5f8a66936b81409179eb3ec970fe44ffc
```

Install the client packages in the same environment and FFmpeg on the host:

```bash
python -m pip install huggingface_hub numpy pillow requests safetensors
{ command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null; } || { apt-get update && apt-get install -y --no-install-recommends ffmpeg; }
hf auth login
```

## 3. Set up the paths and download the checkpoint

Start Bash from the NVIDIA/cosmos repository root and set `TRTLLM_ROOT` to the
absolute path of the TensorRT-LLM checkout. Run the remaining blocks in the same
shell. Each run writes to a new output directory.

```bash
set -euo pipefail
: "${TRTLLM_ROOT:?Set TRTLLM_ROOT to the TensorRT-LLM checkout}"
export SIM_BIMANUAL_SKILL="$PWD/skills/cosmos3-inference-simulation-bimanual"
test -f "$SIM_BIMANUAL_SKILL/SKILL.md"
test -f "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-nano-sim-1gpu.yaml"

export COSMOS3_MODEL_REVISION="${COSMOS3_MODEL_REVISION:-main}"
export COSMOS3_CHECKPOINT_DIR="${COSMOS3_CHECKPOINT_DIR:-$PWD/checkpoints/Cosmos3-Nano-Sim-Bimanual-$COSMOS3_MODEL_REVISION}"
export COSMOS3_OUTPUT_DIR="${COSMOS3_OUTPUT_DIR:-$(mktemp -d "$PWD/sim-bimanual-trtllm.XXXXXX")}"
export TRTLLM_PORT="${TRTLLM_PORT:-8000}"
export TRTLLM_BASE_URL="http://127.0.0.1:$TRTLLM_PORT"
mkdir -p "$COSMOS3_OUTPUT_DIR"
echo "Output directory: $COSMOS3_OUTPUT_DIR"

hf download nvidia/Cosmos3-Nano-Sim-Bimanual \
  --revision "$COSMOS3_MODEL_REVISION" --local-dir "$COSMOS3_CHECKPOINT_DIR"
```

## 4. Start the server

The serving config ships with TensorRT-LLM. It runs the cosmos-framework
recipe for this checkpoint: a K/V history of 64 latent frames with the first 8
kept as an attention sink. The chunk size, the four-step schedule and the action
layout come from the checkpoint.

The server captures CUDA graphs only for the first-frame sizes its config lists.
The published examples start from a 640x360 image, so the block below copies the
config and lists that size; any other size is served without CUDA graphs. List
the sizes of your own first frames the same way.

This model-validation run disables guardrails with
`TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1`. Apply the deployment's guardrail policy
in other applications.

```bash
SERVE_CONFIG="$COSMOS3_OUTPUT_DIR/cosmos3-nano-sim-1gpu.yaml"
python - "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-nano-sim-1gpu.yaml" "$SERVE_CONFIG" <<'PY'
import sys
import yaml

config = yaml.safe_load(open(sys.argv[1]))
config["compilation_config"]["resolutions"] = [[360, 640]]  # [height, width] of the first frames
yaml.safe_dump(config, open(sys.argv[2], "w"), sort_keys=False)
PY

TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 trtllm-serve "$COSMOS3_CHECKPOINT_DIR" \
  --visual_gen_args "$SERVE_CONFIG" \
  --host 127.0.0.1 --port "$TRTLLM_PORT" \
  > "$COSMOS3_OUTPUT_DIR/server.log" 2>&1 &
TRTLLM_SERVER_PID=$!
trap 'kill "$TRTLLM_SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 360); do
  curl -sf "$TRTLLM_BASE_URL/health" >/dev/null && break
  kill -0 "$TRTLLM_SERVER_PID" || { tail -n 50 "$COSMOS3_OUTPUT_DIR/server.log"; exit 1; }
  sleep 5
done
curl -sf "$TRTLLM_BASE_URL/health" >/dev/null
echo "TensorRT-LLM server is ready at $TRTLLM_BASE_URL"
```

Loading the weights, capturing the CUDA graphs and sizing the K/V cache take a
few minutes. `/health` answers once warmup is done.

## 5. Generate the videos

The client downloads each example's manifest row, initial image and normalized
59D action sidecar from Hugging Face and checks them against the checkpoint, as
the vLLM-Omni reference does. Every request states the full rollout:

| Request field                     | Value                                              |
| --------------------------------- | -------------------------------------------------- |
| `num_frames`                      | The row's `num_frames` (901)                       |
| `fps`                             | The row's `fps` (30)                               |
| `seed`                            | The row's `seed` (2026)                            |
| `num_inference_steps`             | The row's `num_steps` (4), the checkpoint schedule |
| `extra_params.action_chunk_size`  | `num_frames - 1` (900)                             |
| `extra_params.action`             | All 900 rows of 59 values                          |
| `extra_params.domain_id`          | One id per row, from the checkpoint's table        |
| `extra_params.action_resolution`  | The row's `resolution` (480)                       |

The response is a safetensors payload with a uint8 `video` tensor
`[frames, height, width, 3]` and the `action` rows. The 901-frame examples
return about 600 MB each.

```bash
cat > "$COSMOS3_OUTPUT_DIR/client.py" <<'PY'
"""Generate the published Sim-Bimanual examples through a TensorRT-LLM server."""
import base64
import json
import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import requests
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.numpy import load as load_safetensors

MODEL_ID = "nvidia/Cosmos3-Nano-Sim-Bimanual"
MODEL_REVISION = os.environ.get("COSMOS3_MODEL_REVISION", "main")
EXAMPLE_REVISION = os.environ.get("COSMOS3_EXAMPLE_REVISION", "main")
CASES = [
    {"manifest": "examples/inference/sim_bimanual_unifiedv1_hf.jsonl", "action": "agibot_001_normalized_unifiedv1.json"},
    {"manifest": "examples/inference/sim_bimanual_mixed_action_hf.jsonl", "action": "agibot_mixed_028_normalized_mixed_action.json"},
]
BASE_URL = os.environ["TRTLLM_BASE_URL"].rstrip("/")
CHECKPOINT_DIR = Path(os.environ["COSMOS3_CHECKPOINT_DIR"])
OUTPUT_DIR = Path(os.environ["COSMOS3_OUTPUT_DIR"]).resolve()


def download_hosted_asset(url: str) -> Path:
    prefix = f"https://huggingface.co/{MODEL_ID}/resolve/main/"
    if not url.startswith(prefix):
        raise ValueError(f"Expected a published {prefix} URL, got {url!r}")
    filename = unquote(url.removeprefix(prefix))
    return Path(hf_hub_download(repo_id=MODEL_ID, filename=filename, revision=EXAMPLE_REVISION))


def validate_actions(row: dict, sidecar: dict, metadata: dict) -> tuple[np.ndarray, list[int]]:
    contract = metadata["conditioning"]["input_contract"]
    count = row["num_frames"] - 1
    if count <= 0 or count != row["action_chunk_size"]:
        raise ValueError("action_chunk_size must equal num_frames - 1 and be positive")
    if count % metadata["temporal_compression_factor"]:
        raise ValueError("Action count must align with the checkpoint's temporal compression factor")
    if row["raw_action_dim"] != contract["action_dim"] or contract["action_dim"] != 59:
        raise ValueError("Expected 59D action rows matching the checkpoint")
    if sidecar["action_space"] != contract["action_space"]:
        raise ValueError("Action space does not match the checkpoint")
    actions = np.asarray(sidecar["action"], dtype=np.float32)
    if actions.shape != (count, contract["action_dim"]) or not np.isfinite(actions).all():
        raise ValueError(f"Expected {count} finite 59D actions, got {actions.shape}")
    names = sidecar["domain_names"]
    if isinstance(names, str):
        names = [names] * count
    if len(names) != count:
        raise ValueError("Supply one domain name per action, or one scalar domain name")
    embodiments = metadata["conditioning"]["embodiments"]
    unknown = sorted(set(names) - embodiments.keys())
    if unknown:
        raise ValueError(f"Unknown action domains: {unknown}")
    if row["num_steps"] != len(metadata["fixed_step_sampler_config"]["t_list"]):
        raise ValueError("num_steps must match the checkpoint's saved sampling schedule")
    if row["format_prompt_as_json"] is not False:
        raise ValueError("The released checkpoint requires a plain-text prompt")
    if not np.isfinite(row["fps"]) or row["fps"] <= 0:
        raise ValueError("fps must be positive and finite")
    return actions, [embodiments[name]["domain_id"] for name in names]


def write_mp4(frames: np.ndarray, fps: Fraction, path: Path) -> None:
    """Encode uint8 [T, H, W, 3] frames as H.264 at the row's frame rate."""
    frames_count, height, width, channels = frames.shape
    if channels != 3:
        raise ValueError(f"Expected RGB frames, got {frames.shape}")
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path),
    ]
    subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True)


metadata = json.loads((CHECKPOINT_DIR / "checkpoint.json").read_text())["cosmos3_nano_sim_bimanual"]
conditioning = metadata["conditioning"]
if conditioning["schema_version"] != 5 or conditioning["input_contract"]["action_space"] != "normalized_unified_v1":
    raise ValueError("Expected the released schema-5 normalized_unified_v1 checkpoint")
print("Four-step schedule:", metadata["fixed_step_sampler_config"]["t_list"])

requests.get(f"{BASE_URL}/health", timeout=30).raise_for_status()
receipts = []
for case in CASES:
    manifest_path = Path(hf_hub_download(repo_id=MODEL_ID, filename=case["manifest"], revision=EXAMPLE_REVISION))
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["action_path"].endswith("/" + case["action"]))
    image_path = download_hosted_asset(row["vision_path"])
    image = Image.open(image_path).convert("RGB")
    sidecar = json.loads(download_hosted_asset(row["action_path"]).read_text())
    actions, domain_ids = validate_actions(row, sidecar, metadata)
    print(f"{row['name']}: {image.width}x{image.height}, {row['num_frames']} frames, seed {row['seed']}")

    request = {
        "prompt": row["prompt"],
        "image_reference": {"content": base64.b64encode(image_path.read_bytes()).decode("ascii"), "format": "base64"},
        "num_frames": row["num_frames"],
        "fps": row["fps"],
        "seed": row["seed"],
        "num_inference_steps": row["num_steps"],
        "format": "safetensors",
        "response_format": "file",
        "extra_params": {
            "action_mode": "forward_dynamics",
            "action": actions.tolist(),
            "domain_id": domain_ids,
            "action_chunk_size": row["num_frames"] - 1,
            "action_resolution": int(row["resolution"]),
            "use_guardrails": False,
        },
    }
    sample_dir = OUTPUT_DIR / row["name"]
    sample_dir.mkdir(parents=True, exist_ok=True)
    logged = {**request, "image_reference": {"path": str(image_path), "format": "base64"}}
    logged["extra_params"] = {**request["extra_params"], "action": f"<{len(actions)} rows of {actions.shape[1]} values>"}
    (sample_dir / "request.json").write_text(json.dumps(logged, indent=2) + "\n")

    started = time.monotonic()
    response = requests.post(f"{BASE_URL}/v1/videos/sync", json=request, timeout=3600)
    elapsed_seconds = round(time.monotonic() - started, 1)
    if not response.ok:
        (sample_dir / "response_error.txt").write_text(response.text)
        raise RuntimeError(f"{row['name']}: HTTP {response.status_code}: {response.text[:2000]}")
    payload = load_safetensors(response.content)
    (sample_dir / f"{row['name']}.safetensors").write_bytes(response.content)
    video, returned_actions = payload["video"], payload["action"]
    print(f"{row['name']}: video {video.shape} {video.dtype}, action {returned_actions.shape} in {elapsed_seconds}s")
    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[0] != row["num_frames"]:
        raise ValueError(f"Expected uint8 [{row['num_frames']}, H, W, 3] video, got {video.shape} {video.dtype}")

    alignment = metadata["vae_spatial_compression_factor"]
    expected = {
        "width": image.width // alignment * alignment, "height": image.height // alignment * alignment,
        "fps": Fraction(str(row["fps"])), "frames": row["num_frames"],
    }
    video_path = sample_dir / f"{row['name']}.mp4"
    write_mp4(video, expected["fps"], video_path)
    receipts.append({"row": row, "video_path": video_path, "expected": expected, "elapsed_seconds": elapsed_seconds})
    print(f"Saved {video_path}")

(OUTPUT_DIR / "outputs.json").write_text(json.dumps(
    [{"name": r["row"]["name"], "video": str(r["video_path"]), "elapsed_seconds": r["elapsed_seconds"],
      "expected": {k: str(v) for k, v in r["expected"].items()}} for r in receipts], indent=2) + "\n")
PY
python "$COSMOS3_OUTPUT_DIR/client.py"
```

## 6. Validate the videos

Fully decode each result and match its frame count, frame rate and size to the
manifest row. Published inputs use the model's 480p preprocessing contract:
spatial dimensions are the initial image's, aligned down to the checkpoint's VAE
factor (640x352 for the 640x360 examples).

```bash
python - "$COSMOS3_OUTPUT_DIR/outputs.json" <<'PY'
import json
import subprocess
import sys
from fractions import Fraction

for output in json.load(open(sys.argv[1])):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", output["video"]],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    info = {"width": str(stream["width"]), "height": str(stream["height"]),
            "fps": str(Fraction(stream["avg_frame_rate"])), "frames": str(stream["nb_read_frames"])}
    if info != output["expected"]:
        raise ValueError(f"Unexpected video metadata for {output['name']}: {info}; expected {output['expected']}")
    decode = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", output["video"], "-f", "null", "-"],
                            capture_output=True, text=True)
    if decode.returncode or decode.stderr.strip():
        raise RuntimeError(f"Full decode failed: {decode.stderr[:1000]}")
    print(json.dumps({"name": output["name"], "status": "success", "video": output["video"],
                      "elapsed_seconds": output["elapsed_seconds"], **info}))
PY
```

Inspect the complete rollout for frozen frames, discontinuities and
disagreement with the supplied actions. In the mixed-domain example, inspect the
transitions around 10 and 20 seconds, where the rows switch from `agibotworld`
to `camera_pose` and back. For other inputs, derive transition times from their
action rows and FPS. Use a new output directory when changing the checkpoint,
inputs or server settings.

## 7. Stop the server

```bash
kill "$TRTLLM_SERVER_PID"
wait "$TRTLLM_SERVER_PID" || true
trap - EXIT
```

## Request notes

- Send `num_frames` with every request. An action request without it takes its
  length from `action_chunk_size`.
- The rollout length is not limited by the K/V cache: the 64-frame history window
  slides, so longer trajectories need no more cache memory.
- A tensor payload is the only response format for a forward-dynamics request;
  `"format": "mp4"` is rejected with HTTP 400.
