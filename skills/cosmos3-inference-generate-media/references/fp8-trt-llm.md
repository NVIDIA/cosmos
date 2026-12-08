# Cosmos3 FP8 generation and reasoning with TensorRT-LLM

Run Nano and Super from their Hugging Face `fp8` revisions on one GPU. The
published ModelOpt checkpoints contain the weight and activation scales.
TensorRT-LLM applies the diffusion step precision policy when the checkpoint
provides one.

| Checkpoint                      | Examples                                                                                                                       |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Cosmos3-Nano and Cosmos3-Super  | Text to image, text to video, image to video, video to video, synchronized audio from text or image, and image/video reasoning |
| Cosmos3-Super-Text2Image-4Step  | Text to image with the distilled four-step schedule                                                                            |
| Cosmos3-Super-Image2Video-4Step | Image to video with the distilled four-step schedule                                                                           |

## Setup

Build and install [TensorRT-LLM v1.4.0rc2](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc2)
using the [upstream build instructions](https://nvidia.github.io/TensorRT-LLM/installation/build-from-source.html).
Use the matching source checkout for the example script and YAML files. Budget
for activations in addition to the base weights (about 21 GB for Nano and
70 GB for Super). A B200 or B300 has enough memory for these one-GPU examples.

Accept the [guardrail checkpoint terms](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail)
and authenticate to Hugging Face. Install FFmpeg for MP4 encoding and decoding.
In the TensorRT-LLM Python environment, install the guardrail and its headless
OpenCV dependency. Guardrails stay enabled for the generation commands below.

```bash
apt-get update && apt-get install -y ffmpeg
python -m pip install cosmos_guardrail==0.3.2
python -m pip uninstall -y opencv-python
python -m pip install opencv-python-headless==5.0.0.93
hf auth login
```

Start Bash from the NVIDIA/cosmos repository root and set `TRTLLM_ROOT` to
the absolute path of the TensorRT-LLM checkout. Run the remaining blocks in the
same shell. The default output directory is new on each run.

```bash
set -euo pipefail
: "${TRTLLM_ROOT:?Set TRTLLM_ROOT to the TensorRT-LLM v1.4.0rc2 checkout}"
skills="$PWD/skills"
assets="$skills/cosmos3-inference-generate-media/assets"
configs="$TRTLLM_ROOT/examples/visual_gen/configs"
script="$TRTLLM_ROOT/examples/visual_gen/models/cosmos3/cosmos3.py"
test -f "$script"
test -f "$assets/prompts/text2image/robot_draping.json"

export COSMOS3_NANO_FP8="${COSMOS3_NANO_FP8:-nvidia/Cosmos3-Nano}"
export COSMOS3_SUPER_FP8="${COSMOS3_SUPER_FP8:-nvidia/Cosmos3-Super}"
export REASONER_ASSETS="$skills/cosmos3-inference-reasoning/assets"
export COSMOS3_FP8_OUTPUTS="${COSMOS3_FP8_OUTPUTS:-$(mktemp -d "$PWD/cosmos3-fp8.XXXXXX")}"
mkdir -p "$COSMOS3_FP8_OUTPUTS"
echo "Output directory: $COSMOS3_FP8_OUTPUTS"
```

The Hub model IDs select FP8 with `--revision fp8`. To use weights already on
disk, set the model variables to local directories containing the FP8 revisions.
For video-to-video, download the original driving clip used with the skill's
coastal-driving prompt, or set `COSMOS3_V2V_VIDEO` to your own clip.

```bash
if [[ -z "${COSMOS3_V2V_VIDEO:-}" ]]; then
  COSMOS3_V2V_VIDEO="$COSMOS3_FP8_OUTPUTS/car_driving_plain.mp4"
  curl --fail --location --output "$COSMOS3_V2V_VIDEO" \
    https://raw.githubusercontent.com/NVIDIA/cosmos/c2e057162f6b2c56ec4319e691739d362c620eee/cookbooks/cosmos3/generator/audiovisual/assets/videos/car_driving_plain.mp4
fi
```

## Base Nano and Super

Run each base checkpoint with the same prompts and reference media. The T2I
config warms the 1024×1024 single-frame shape. The `cosmos3-nano-1gpu.yaml`
config serves both sizes at 1280×720 for video. Video-to-video keeps the first
five decoded frames as conditioning. The two audio examples encode stereo
audio with the generated video.

```bash
generate_base() {
  local model="$1" prefix="$2"

  # Text to image
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-t2i-1gpu.yaml" \
    --prompt_file "$assets/prompts/text2image/robot_draping.json" \
    --output_type image \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_t2i.png"

  # Text to video
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
    --prompt_file "$assets/prompts/text2video/robot_kitchen.json" \
    --negative_prompt_file "$assets/negative_prompts/text2video/neg_prompt.json" \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_t2v.mp4"

  # Image to video
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
    --prompt_file "$assets/prompts/image2video/car_driving.json" \
    --negative_prompt_file "$assets/negative_prompts/image2video/neg_prompt.json" \
    --image_path "$assets/images/image2video/car_driving.jpg" \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_i2v.mp4"

  # Video to video
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
    --prompt_file "$assets/prompts/image2video/car_driving.json" \
    --negative_prompt_file "$assets/negative_prompts/image2video/neg_prompt.json" \
    --use_system_prompt \
    --video_path "$COSMOS3_V2V_VIDEO" \
    --extra_params '{"condition_video_latent_indexes": [0, 1], "condition_video_keep": "first"}' \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_v2v.mp4"

  # Text to video with audio
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
    --prompt_file "$assets/prompts/text2video/robot_pouring_water_audio.json" \
    --enable_audio \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_t2av.mp4"

  # Image to video with audio
  python "$script" \
    --model "$model" \
    --revision fp8 \
    --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
    --prompt_file "$assets/prompts/image2video/coastal_road_audio.json" \
    --image_path "$assets/images/image2video/coastal_road_audio.jpg" \
    --enable_audio \
    --output_path "$COSMOS3_FP8_OUTPUTS/${prefix}_ti2av.mp4"
}

generate_base "$COSMOS3_NANO_FP8" nano
generate_base "$COSMOS3_SUPER_FP8" super
```

## Distilled Super FP8 checkpoints

Each checkpoint supplies its four-step schedule and has guidance baked into
its weights. The commands leave the step count, guidance and system-prompt
settings at their checkpoint defaults.

### Text to image

Generate a 1024×1024 PNG from the robot-draping prompt.

```bash
python "$script" \
  --model "${COSMOS3_T2I_4STEP_FP8:-nvidia/Cosmos3-Super-Text2Image-4Step}" \
  --revision fp8 \
  --visual_gen_args "$configs/cosmos3-t2i-1gpu.yaml" \
  --prompt_file "$assets/prompts/text2image/robot_draping.json" \
  --output_type image \
  --output_path "$COSMOS3_FP8_OUTPUTS/super_t2i_4step.png"
```

### Image to video

Generate a 189-frame, 24 fps video from the coastal driving image and prompt.

```bash
python "$script" \
  --model "${COSMOS3_I2V_4STEP_FP8:-nvidia/Cosmos3-Super-Image2Video-4Step}" \
  --revision fp8 \
  --visual_gen_args "$configs/cosmos3-nano-1gpu.yaml" \
  --prompt_file "$assets/prompts/image2video/car_driving.json" \
  --image_path "$assets/images/image2video/car_driving.jpg" \
  --output_path "$COSMOS3_FP8_OUTPUTS/super_i2v_4step.mp4"
```

## Verify the generated media

After running both base models and both distilled models, decode the three PNGs
and eleven MP4s. Four MP4s include an audio stream.

```bash
python - \
  "$COSMOS3_FP8_OUTPUTS/nano_t2i.png" \
  "$COSMOS3_FP8_OUTPUTS/super_t2i.png" \
  "$COSMOS3_FP8_OUTPUTS/super_t2i_4step.png" <<'PY'
from PIL import Image
import sys

for path in sys.argv[1:]:
    with Image.open(path) as image:
        image.load()
        print(path, image.format, image.size)
PY

for output in \
  "$COSMOS3_FP8_OUTPUTS/nano_t2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/nano_i2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/nano_v2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_t2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_i2v_4step.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_i2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_v2v.mp4" \
  "$COSMOS3_FP8_OUTPUTS/nano_t2av.mp4" \
  "$COSMOS3_FP8_OUTPUTS/nano_ti2av.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_t2av.mp4" \
  "$COSMOS3_FP8_OUTPUTS/super_ti2av.mp4"; do
  ffprobe -v error \
    -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames \
    -of json \
    "$output"
  ffmpeg -nostdin -v error -xerror -i "$output" -f null -
done

# The audio outputs must also carry a decodable audio stream.
for output in "$COSMOS3_FP8_OUTPUTS"/*_t2av.mp4 "$COSMOS3_FP8_OUTPUTS"/*_ti2av.mp4; do
  audio=$(ffprobe -v error -select_streams a:0 \
    -show_entries stream=codec_name,channels,sample_rate,duration -of csv=p=0 "$output")
  [ -n "$audio" ] || { echo "no audio stream in $output"; exit 1; }
  echo "$(basename "$output") audio: $audio"
done
```

## FP8 Reasoner

The base Nano and Super checkpoints also support image captioning, video
captioning and 2D grounding through `trtllm-serve`. The language model's
linear layers use static FP8 scales. The vision tower, embeddings and output
head use BF16.

Run this block with port 8001 available. It starts one server at a time, waits
for `/health`, runs three requests and shuts down the server. Each server writes
a separate log in the output directory. On a Slurm node where MPI cannot spawn
its worker, export
`COSMOS3_TRTLLM_LAUNCHER="mpirun -np 1 --bind-to none trtllm-llmapi-launch"`
before running the block.

```bash
python - <<'PYTHON'
from pathlib import Path
import os
import shlex
import subprocess
import time
import urllib.request

import openai

REASONER_ASSETS = Path(os.environ["REASONER_ASSETS"])
COSMOS3_FP8_OUTPUTS = Path(os.environ["COSMOS3_FP8_OUTPUTS"])
REASONER_PORT = 8001
REASONER_URL = f"http://localhost:{REASONER_PORT}"
VIDEO_KWARGS = {
    "media_io_kwargs": {"video": {"num_frames": -1, "fps": 4}},
    "mm_processor_kwargs": {"do_sample_frames": False},
}
# Optional launcher prefix. Leave unset on a workstation or in a container. On a
# Slurm node where MPI cannot spawn worker processes, set for example:
#   COSMOS3_TRTLLM_LAUNCHER="mpirun -np 1 --bind-to none trtllm-llmapi-launch"
REASONER_LAUNCHER = shlex.split(os.environ.get("COSMOS3_TRTLLM_LAUNCHER", ""))
reasoner_server = None


def start_reasoner(model: str, label: str, timeout_s: int = 3600) -> None:
    """Start trtllm-serve for the FP8 Reasoner and wait until /health answers."""
    global reasoner_server
    command = REASONER_LAUNCHER + [
        "trtllm-serve", model,
        "--host", "127.0.0.1", "--port", str(REASONER_PORT),
        "--max_num_tokens", "32768",
    ]
    if not Path(model).exists():
        command += ["--hf_revision", "fp8"]  # Hub repo ID: select the FP8 branch
    log_path = COSMOS3_FP8_OUTPUTS / f"{label}_reasoner_server.log"
    reasoner_server = subprocess.Popen(
        command, stdout=log_path.open("w"), stderr=subprocess.STDOUT
    )
    print(" ".join(command))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if reasoner_server.poll() is not None:
            raise RuntimeError(f"trtllm-serve exited early; see {log_path}")
        try:
            with urllib.request.urlopen(f"{REASONER_URL}/health", timeout=5):
                print("Reasoner server ready")
                return
        except OSError:
            time.sleep(5)
    stop_reasoner()
    raise TimeoutError(f"trtllm-serve was not ready after {timeout_s} s; see {log_path}")


def stop_reasoner() -> None:
    if reasoner_server is not None and reasoner_server.poll() is None:
        reasoner_server.terminate()
        try:
            reasoner_server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            reasoner_server.kill()
            reasoner_server.wait()


def ask(media: str, prompt: str) -> str:
    client = openai.OpenAI(api_key="EMPTY", base_url=f"{REASONER_URL}/v1")
    kind = "video_url" if media.endswith(".mp4") else "image_url"
    response = client.chat.completions.create(
        model=client.models.list().data[0].id,
        messages=[{
            "role": "user",
            "content": [
                {"type": kind, kind: {"url": (REASONER_ASSETS / media).resolve().as_uri()}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=4096,
        seed=0,
        extra_body=VIDEO_KWARGS if kind == "video_url" else {},
    )
    answer = response.choices[0].message.content
    assert answer and answer.strip(), f"empty answer for {media}"
    return answer


REASONER_EXAMPLES = [
    ("robot_153.jpg", "Caption the image in detail."),
    ("video_caption.mp4", "Describe the video in detail."),
    ("grounding_2d.png", "Locate the accurate bounding box of the load as a whole. Return a json."),
]


def run_reasoner_examples() -> None:
    for media, prompt in REASONER_EXAMPLES:
        print(f"### {media}: {prompt}")
        print(ask(media, prompt), end="\n\n")


for label in ("nano", "super"):
    try:
        start_reasoner(os.environ[f"COSMOS3_{label.upper()}_FP8"], label)
        run_reasoner_examples()
    finally:
        stop_reasoner()
PYTHON
```

See the [Reasoner request examples](../../cosmos3-inference-reasoning/references/tensorrt-llm.md)
for more image and video tasks and the [TensorRT-LLM Cosmos3 reference](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.4.0rc2/examples/visual_gen/models/cosmos3)
for the offline CLI and checkpoint options.
