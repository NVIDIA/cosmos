<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos3 Action Forward Dynamics with TensorRT-LLM

Run the checked-in autonomous-driving example: a first frame plus a 60-step, 9D action
trajectory conditions a 61-frame rollout. The `av` domain preset supplies the trained 480p,
10 fps recipe, so the request does not duplicate those mode defaults.

> **Skill note (not in the source):** this file is the cookbook notebook `run_fd_with_trt_llm.ipynb` (retired into this skill from `.agents/skills/cookbooks/cosmos3/generator/action/run_fd_with_trt_llm.ipynb`, cosmos-framework `main` bbd4a67) migrated 1:1: every markdown cell and every code cell in the notebook's order, code cells fenced (`python`; `%%bash` cells as `bash` with the magic line removed), outputs omitted (the committed notebook has none). The cells use the Action skill and separate Framework checkout configured in SKILL.md for inputs and runtime dependencies.

## Start the TensorRT-LLM server

For **Edge-FP8** use the one-GPU Docker block in
[Generate Media § 2](../../cosmos3-inference-generate-media/references/trt-llm.md).
It probes MPI and waits for `/health` on an assigned loopback port.
Keep `COSMOS3_TRTLLM_BASE_URL` from the launcher or restore it from the run’s
`url` file. Use the block’s `stop` command after the request, including on failure.
The following native launch is for Nano.

Follow the shared [TensorRT-LLM setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#tensorrt-llm-generator), then run this
from the TensorRT-LLM checkout. This notebook is a client; keep the server in a separate terminal.

```bash
export TRTLLM_ROOT="${TRTLLM_ROOT:-$PWD}"
trtllm-serve nvidia/Cosmos3-Nano \
  --visual_gen_args "$TRTLLM_ROOT/examples/visual_gen/configs/cosmos3-nano-1gpu.yaml" \
  --port 8000
```

> Skill note (not in the source): eval-verified install for this request — `../../cosmos3-inference-generate-media/references/trt-llm.md` § 7.2 Route A (the `tensorrt_llm==1.3.0rc27` wheel with `torch==2.13.0+cu130`, the YAML-configs checkout `bca6761` as `TRTLLM_ROOT`, and that block's `export CUDA_HOME=...` line), then the serve block above; export `TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1` before `trtllm-serve` for a guardrail-free run (SKILL.md Variant 3). Three eval cells served the AV request this way (HTTP 200, `video` (61,480,832,3), `action` (60,9), `frame_rate` 10; eval 2026-11-08). Failure -> fix observed the same day: the README's devel-container source build at `cc63e66` with `nvcr.io/nvidia/tensorrt-llm/devel:1.4.0rc3` died at CMake with `undefined symbol: ncclGetPeerDeviceLeInfo` (the devel tag's torch/NCCL did not match the checkout) -> installed Route A instead. Keep the README's source build only for a VisualGen change newer than rc27, with a devel tag that matches the checkout.

**Edge and Edge-FP8** (skill note, not in the source; verified on `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc4`, one RTX PRO 6000 Blackwell): the same request runs against `nvidia/Cosmos3-Edge-FP8` with no client change. Start that server with the Docker block in `../../cosmos3-inference-generate-media/references/trt-llm.md` (Cosmos3-Edge-FP8 subsection: the `cosmos3-edge-fp8-1gpu.yaml` that turns torch.compile off, and `TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1`), then run this notebook's cells unchanged. Result: HTTP 200 in about 6 s on a warm server, `video` (61, 480, 832, 3) uint8, `action` (60, 9) float32, `frame_rate` 10. For BF16, serve `nvidia/Cosmos3-Edge` instead (that subsection's Edge text needs no YAML override); it returned the same shapes, and its rollout differed from the FP8 one by 0.94 of 255 on average. The returned `action` tensor matches the input trajectory (largest difference 0.001), so inspect the rollout video for the model's output. Only the `av` domain was run, and the outputs were checked for shape and plausibility, not scored against ground truth.

### Client dependencies

From this skill’s directory, run the [client launcher](../../cosmos3-inference-action/scripts/trtllm-client.sh)
without a client file **before** starting the server. Use a writable workspace outside the source checkout.
The launcher uses `uv` to prepare a dedicated `.venv-client` and checks the notebook imports including
`imageio.v3`, `imageio-ffmpeg`, PyTorch, safetensors and IPython. Keep the server venv separate.

```bash
# Change both absolute paths outside the sandbox.
client="$(cd ../cosmos3-inference-action/scripts && pwd -P)/trtllm-client.sh"
work=/app/worktrees/action-client
artifacts=/app/artifacts
bash "$client" "$work" "$artifacts" &&
    printf 'bash %q %q %q %q\n' "$client" "$work" "$artifacts" "$work/client.py"
```

Save the configuration, helper, Prepare, Run and Inspect cells below together as `$work/client.py`.
Start the server separately and record its launch time. After the first successful health check,
run the **printed absolute command once**, even in a fresh shell. Set any custom server URL in that
invocation. The launcher locates the Action assets and sets the output path to `$artifacts/outputs`.

```python
from pathlib import Path
import os



COSMOS_ROOT = Path(os.environ["COSMOS_ROOT"]).resolve()
ACTION_ROOT = Path(os.environ["COSMOS_ACTION_SKILL"])
OUTPUT_ROOT = Path(
    os.environ.get("COSMOS3_TRTLLM_ACTION_OUTPUT_ROOT", Path.cwd() / "outputs" / "trt_llm")
).resolve()
TRTLLM_BASE_URL = os.environ.get("COSMOS3_TRTLLM_BASE_URL", "http://localhost:8000").rstrip("/")
TRTLLM_API_KEY = os.environ.get("COSMOS3_TRTLLM_API_KEY", "tensorrt_llm")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print("COSMOS_ROOT:", COSMOS_ROOT)
print("ACTION_ROOT:", ACTION_ROOT)
print("OUTPUT_ROOT:", OUTPUT_ROOT)
print("TRTLLM_BASE_URL:", TRTLLM_BASE_URL)
```

## TensorRT-LLM response contract

The notebooks use the blocking `POST /v1/videos/sync` route. Every Action request sets
`format=safetensors` and `response_format=file`; the response is `application/octet-stream` with named `video`, `action`,
and `frame_rate` tensors. This differs from vLLM-Omni's top-level action metadata.

TensorRT-LLM also implements the asynchronous `POST /v1/videos` route. It returns HTTP 202,
can be polled through `GET /v1/videos/{id}`, and serves the same tensor payload from
`GET /v1/videos/{id}/content`.

```python
import json
import mimetypes
import time

import imageio.v3 as iio
import requests
from IPython.display import Video, display
from safetensors.torch import load as load_safetensors


def server_root_url() -> str:
    return TRTLLM_BASE_URL[:-3] if TRTLLM_BASE_URL.endswith("/v1") else TRTLLM_BASE_URL


def video_api_url() -> str:
    root = TRTLLM_BASE_URL if TRTLLM_BASE_URL.endswith("/v1") else f"{TRTLLM_BASE_URL}/v1"
    return f"{root}/videos/sync"


def wait_for_server(timeout_s: int = 1800, interval_s: int = 10) -> None:
    deadline = time.time() + timeout_s
    url = f"{server_root_url()}/health"
    while time.time() < deadline:
        try:
            response = requests.get(url, timeout=10)
            if response.ok:
                print("TensorRT-LLM server is ready:", url)
                return
        except requests.RequestException as exc:
            print("waiting for TensorRT-LLM:", exc)
        time.sleep(interval_s)
    raise TimeoutError(f"TensorRT-LLM did not become ready at {url}")


def submit_action(
    prompt: str, reference_path: Path, extra_params: dict, output_path: Path, *, seed: int = 0
) -> dict:
    """Call the synchronous API and decode its action/video tensor payload."""
    reference_path = reference_path.resolve()
    if not reference_path.exists():
        raise FileNotFoundError(reference_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    media_type = mimetypes.guess_type(reference_path.name)[0] or "application/octet-stream"
    form = {
        "prompt": prompt,
        "format": "safetensors",
        "response_format": "file",
        "seed": str(seed),
        "extra_params": json.dumps(extra_params, separators=(",", ":")),
    }
    headers = {"Accept": "application/octet-stream"}
    if TRTLLM_API_KEY:
        headers["Authorization"] = f"Bearer {TRTLLM_API_KEY}"
    with reference_path.open("rb") as reference_file:
        started = time.perf_counter()  # Skill note: time only the synchronous request.
        response = requests.post(
            video_api_url(),
            data=form,
            files={"image_reference": (reference_path.name, reference_file, media_type)},
            headers=headers,
            timeout=3600,
        )
        print("POST latency (s):", time.perf_counter() - started)
    if not response.ok:
        raise RuntimeError(f"TensorRT-LLM request failed ({response.status_code}): {response.text}")
    content_type = response.headers.get("content-type", "")
    if "application/octet-stream" not in content_type:
        raise RuntimeError(f"Expected a tensor payload, got {content_type!r}")
    output_path.write_bytes(response.content)
    payload = load_safetensors(response.content)
    missing = {"video", "action"} - payload.keys()
    if missing:
        raise RuntimeError(f"TensorRT-LLM action payload is missing {sorted(missing)}; got {sorted(payload)}")
    print("saved tensor payload:", output_path)
    print("video:", tuple(payload["video"].shape), payload["video"].dtype)
    print("action:", tuple(payload["action"].shape), payload["action"].dtype)
    return payload


def save_and_view_video(payload: dict, output_path: Path) -> Path:
    frames = payload["video"].detach().cpu().numpy()
    if frames.ndim == 5 and frames.shape[0] == 1:
        frames = frames[0]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected video [T,H,W,3], got {frames.shape}")
    fps_tensor = payload.get("frame_rate")
    fps = float(fps_tensor.item()) if fps_tensor is not None else 24.0
    iio.imwrite(output_path, frames, fps=fps)
    print("saved rollout:", output_path, "fps:", fps)
    display(Video(str(output_path), embed=True))
    return output_path
```

## Prepare the checked-in AV inputs

```python
image_path = ACTION_ROOT / "assets" / "images" / "av_0.jpg"
action_path = ACTION_ROOT / "assets" / "actions" / "av_traj_forward.json"
actions = json.loads(action_path.read_text())
assert len(actions) == 60 and all(len(row) == 9 for row in actions)

prompt = "You are an autonomous vehicle planning system."
extra_params = {
    "action_mode": "forward_dynamics",
    "domain_name": "av",
    "action": actions,
    "use_guardrails": True,
}
print("image:", image_path)
print("action trajectory:", action_path, len(actions), "x", len(actions[0]))
print(json.dumps({**extra_params, "action": "<60x9 checked-in trajectory>"}, indent=2))
```

## Run forward dynamics

```python
wait_for_server()
fd_payload = submit_action(
    prompt,
    image_path,
    extra_params,
    OUTPUT_ROOT / "forward_dynamics_av.safetensors",
    seed=0,
)
```

## Inspect the rollout and action tensor

```python
save_and_view_video(fd_payload, OUTPUT_ROOT / "forward_dynamics_av.mp4")
fd_action = fd_payload["action"].detach().cpu().numpy()
print("first five action rows:")
print(fd_action[:5])
```

### Record the run

Stop the server even if the request fails. Verify both saved files, including `video`, `action` and
`frame_rate` in the response and the decoded MP4. Write `result_summary.md` directly in the artifact
root (`/app/artifacts/result_summary.md` in the evaluation sandbox), alongside `outputs/`.
Copy the actual expanded serve command with its checkpoint, config, port and guardrail setting
from the launch record. Shell variables such as `TRTLLM_ROOT` are unavailable as Python names.
Include the elapsed seconds from launch to the first successful `/health`, the printed POST latency,
input paths, observed video and action shapes and dtypes, frame rate, MP4 codec, size and frame count,
wall time, observed GPU memory, output paths and server shutdown status. Omit credentials.

Read the saved summary back and check each fact against the run. If writing it failed, recover the
measurements from the transcript and saved payload without repeating the request.

```bash
artifacts=/app/artifacts  # use the same absolute artifact directory as the launcher
test -s "$artifacts/result_summary.md" && cat "$artifacts/result_summary.md"
```
