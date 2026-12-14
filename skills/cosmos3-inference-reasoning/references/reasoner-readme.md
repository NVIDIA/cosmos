# Cosmos3 Reasoner Examples

> **Skill note (not in the source):** this file is the cookbook README `README.md` (retired into this skill from `.agents/skills/cookbooks/cosmos3/reasoner/README.md`, cosmos-framework `main` bbd4a67) adapted for execution from the installed skill. Local asset paths and links point to their current owners.

For Edge/Nano/Super static FP8 checkpoints, see the [quantization cookbook](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-quantization/SKILL.md)
and the **Quantized Checkpoints** section in the vLLM notebook.

Run the Cosmos3 Reasoner (vision-language reasoning over images and video) across
multiple inference backends. Sample inputs live under [`assets/`](https://github.com/NVIDIA/cosmos-framework/tree/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/reasoner/assets).

Environment setup for every backend is centralized in the shared
[Cosmos3 cookbooks environment setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md) guide; each backend below
links to the section you need.

## Choosing a backend (memory footprint)

Cosmos3 ships as a **unified omni checkpoint** (Reasoner + generator/diffusion), so
how much GPU memory you pay depends on the backend:

- The **Cosmos Framework** backend loads the **full omni weights** (Reasoner *plus*
  the generator: video VAE, audio tokenizer, and diffusion expert). It therefore
  uses the most memory — even for text-only reasoner inference. `model_mode=reasoner`
  only changes the execution path; it does **not** unload the generator weights.
- The **vLLM**, **TensorRT-LLM**, **Transformers**, and **NIM** backends load
  **only the Reasoner (VLM) weights**, so they use much less memory.

**If you need to save GPU memory for reasoner-only inference, use vLLM,
TensorRT-LLM, Transformers, or NIM.** Reach for the Cosmos Framework backend only
when you also need generation.

For example, on a single GPU the **Cosmos3-Nano** Reasoner needs roughly **~34 GB**
with the Cosmos Framework backend versus **~16–17 GB** with vLLM / TensorRT-LLM /
Transformers / NIM — about half. Larger tiers (e.g. Cosmos3-Super) use more in
absolute terms, but the same full-omni-vs-reasoner-only gap applies.

> **Skill note (not in the source):** the Framework figures above describe a batch that also generates. For a batch whose samples are all `model_mode=reasoner`, `cosmos_framework.scripts.inference` applies `reasoner_only_overrides()` (framework main bbd4a67: `load_vision_tokenizer`, `vision_gen`, `action_gen`, `sound_gen` and `include_gen_pathway` off; those tensors are never read from the checkpoint) and logs "Reasoner-only inputs detected; generation-side modules will not be loaded"; eval 2026-11-08 measured ~19 GiB peak for Cosmos3-Nano image reasoning on one H100. The other backends still load the Reasoner weights only.

## Reasoner Prompt Guide

See the [Reasoner Prompt Guide](./prompt-guide.md).

## Run with Cosmos Framework

### Quickstart

Set up the environment: [Cosmos Framework setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#cosmos-framework).
This produces the framework venv at `packages/cosmos3/.venv`; run the commands
below from that checkout (`cd packages/cosmos3`).

Create a Reasoner input file. The Reasoner does not currently support the audio modality by design, so the `enable_sound=false` field is intentional and required. The framework's strict validation rejects audio requests on a model that doesn't support audio, rather than ignoring the flag:

```bash
mkdir -p outputs/cookbooks/cosmos3/reasoner/inputs
cat > outputs/cookbooks/cosmos3/reasoner/inputs/robot_image.json <<'JSON'
{
  "model_mode": "reasoner",
  "name": "robot_image",
  "prompt": "Describe what is happening in this image in one sentence.",
  "vision_path": "../../cookbooks/cosmos3/reasoner/assets/robot_153.jpg",
  "enable_sound": false
}
JSON
```

Run Nano on a single GPU:

```bash
COSMOS_TRAINING=false CUDA_VISIBLE_DEVICES=0 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 \
.venv/bin/python -m cosmos_framework.scripts.inference \
  --parallelism-preset=latency \
  -i outputs/cookbooks/cosmos3/reasoner/inputs/robot_image.json \
  -o outputs/cookbooks/cosmos3/reasoner/nano/cosmos_framework_image \
  --checkpoint-path Cosmos3-Nano \
  --seed=0 \
  --benchmark
```

The generated text is written to
`outputs/cookbooks/cosmos3/reasoner/nano/cosmos_framework_image/robot_image/reasoner_text.txt`.

### Notebook walkthrough

[`run_with_cosmos_framework.ipynb`](./cosmos-framework.md) is the full
tutorial cover Nano, Super, Edge. It writes text and image smoke tests, then walks through image
capability sections — detailed captioning, robot task planning, 2D grounding,
describe-anything, and action-trajectory prompts — rendering the prompt, media
input, model output, and any parsed boxes or trajectories together for review. It
also shows how to scale from **Nano** (single GPU, shown above) to **Super**
(4 GPUs via `.venv/bin/torchrun`). Video examples live in the vLLM notebook,
because the current Cosmos Framework Reasoner path expects image inputs through
`vision_path`.

## Run with vLLM

### Quickstart

Set up the environment and start the server:
[vLLM setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#vllm) (install) and
[Start the server](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#start-the-server) (launch commands).

The quickstart below uses **Cosmos3-Nano** on port 8000. The
[`run_with_vllm.ipynb`](./vllm.md) notebook defaults to
**Cosmos3-Super** on port **8001** — use that launch command from the env setup
guide and point the client at `http://localhost:8001/v1`.

Once the server is ready, query it with the OpenAI client:

```python
from pathlib import Path
import openai

image_path = Path("assets/robot_153.jpg").resolve()
image_url = image_path.as_uri()

client = openai.OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")

response = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Caption the image in detail."},
            ],
        }
    ],
    max_tokens=4096,
    seed=0,
)

print(response.choices[0].message.content)
```

> **Skill note (not in the source):** The video quickstart below follows the
> notebook's media-loader sampling options and adds launch guidance for vLLM
> releases that require explicit trust for request-level multimodal overrides.

For versions that enforce this opt-in (including vLLM 0.34.0), the video requests
below require `--trust-request-mm-kwargs`; without it, the server rejects
`media_io_kwargs` with HTTP 400. Check the installed release's options with
`vllm serve --help=all | grep -- '--trust-request-mm-kwargs'` (or its release
documentation). Enable the flag only for trusted clients: request-level
overrides can increase CPU, GPU, and memory use. Older builds that accept
these requests without the opt-in do not need it. Do not pass an unsupported
flag; use a compatible build if the request is rejected.

For a native launch on a release requiring the flag, such as 0.34.0, run this
Nano command from the installed Reasoner skill directory (the directory
containing `assets/`), after installing vLLM as above. Stop any previous
server using port 8000 first:

```bash
CUDA_VISIBLE_DEVICES=0 \
vllm serve nvidia/Cosmos3-Nano \
  --tensor-parallel-size 1 \
  --mm-encoder-tp-mode data \
  --async-scheduling \
  --allowed-local-media-path "$PWD/assets" \
  --media-io-kwargs '{"video": {"num_frames": -1}}' \
  --trust-request-mm-kwargs \
  --host 127.0.0.1 \
  --port 8000
```

The loopback host argument above is for native launches only. In the
[notebook's Docker launches](./vllm.md#2-launch-a-vllm-server), keep the
server reachable on the container interface and retain the published
`-p 127.0.0.1:8001:8000` binding. Do not bind the server to the container's own
loopback. If the BF16 image enforces request-level trust, add
`--trust-request-mm-kwargs` to its server arguments, as in the FP8 launches.
Check the actual image's supported options before adding the flag.
Configure authentication and network access controls before exposing
either launch to remote clients.

From the same skill directory, send a video request with the OpenAI client:

```python
from pathlib import Path
import openai

video_url = Path("assets/video_caption.mp4").resolve().as_uri()
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": video_url}},
            {"type": "text", "text": "Describe the video in detail."},
        ],
    }
]

client = openai.OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:8000/v1")
response = client.chat.completions.create(
    model="nvidia/Cosmos3-Nano",
    messages=messages,
    max_tokens=4096,
    seed=0,
    extra_body={"media_io_kwargs": {"video": {"num_frames": -1, "fps": 4}}},
)
print(response.choices[0].message.content)
```

For direct HTTP, reuse the `messages` defined above and send the equivalent
JSON body to the same Nano server (install `requests` if needed):

```python
import requests

payload = {
    "model": "nvidia/Cosmos3-Nano",
    "messages": messages,
    "max_tokens": 4096,
    "seed": 0,
    "media_io_kwargs": {"video": {"num_frames": -1, "fps": 4}},
}
response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json=payload,
    timeout=300,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Both video examples target the native Nano launch above. For the Super or
Edge notebook launch, use its host port 8001 and the model ID returned by
`client.models.list()` (including any `--served-model-name` override).
Avoid combining media-loader sampling with a separate processor-side sampling
option without validating how the server handles both.

### Notebook walkthrough

[`run_with_vllm.ipynb`](./vllm.md) uses the **Cosmos3-Super** launch
from the [environment setup guide](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#start-the-server) and walks
through many more image and video examples: detailed captioning,
VQA, temporal localization, embodied reasoning, common-sense reasoning, 2D
grounding, describe-anything, action CoT trajectories, driving scenes,
physical-plausibility, and situation understanding. To run a different model,
change only the **server launch** command and the client `base_url`; every
example resolves the model dynamically
(`MODEL = client.models.list().data[0].id`), so the prompts work unchanged.

## Run with NIM

### Quickstart

Set up the environment: [NIM setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#cosmos3-nim). The
Cosmos3 NIM serves the Reasoner through the same OpenAI-compatible
chat-completions API as the vLLM path on port 8000, without the vLLM/CUDA
setup. You can also try this same NIM interactively in your browser on the
[cosmos3-nano-reasoner build page](https://build.nvidia.com/nvidia/cosmos3-nano-reasoner).
Launch it with `NIM_MODEL_TYPE=reasoner`:

```bash
export NGC_API_KEY=<your_key>
export LOCAL_NIM_CACHE="${LOCAL_NIM_CACHE:-$HOME/.cache/nim}"
mkdir -p "$LOCAL_NIM_CACHE"
chmod -R 777 "$LOCAL_NIM_CACHE" 2>/dev/null || true

docker run -d --name cosmos3-reasoner \
  --gpus '"device=0"' \
  --shm-size 16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --ulimit nofile=65536:65536 \
  -p 8000:8000 \
  -e NGC_API_KEY \
  -e NIM_MODEL_TYPE=reasoner \
  -e NIM_MODEL_VARIANT=nano \
  -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" \
  nvcr.io/nim/nvidia/cosmos3:2.2.0
```

For Super, Edge, and unified-memory systems such as DGX Spark, refer to
[Launch Reasoner](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/nim/deployment.md#launch-reasoner) and
[Deploy Edge Models](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/nim/deployment.md#deploy-edge-models). Once the server
is up, query it with the OpenAI client and resolve the served model name
dynamically. Run this client from the Reasoning skill directory, or set `SKILL_DIR` to its absolute path.

```python
import base64
import mimetypes
import os
from pathlib import Path
import openai

image_path = Path(os.environ.get("SKILL_DIR", ".")) / "assets" / "robot_153.jpg"
mime = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
image_url = f"data:{mime};base64,{base64.b64encode(image_path.read_bytes()).decode('ascii')}"

client = openai.OpenAI(api_key="not-used", base_url="http://127.0.0.1:8000/v1")
model = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Caption the image in detail."},
            ],
        }
    ],
    max_tokens=4096,
)

print(response.choices[0].message.content)
```

Video inputs use the `video_url` content type and accept `media_io_kwargs`
frame-sampling controls through `extra_body`
(`{"media_io_kwargs": {"video": {"fps": 4.0}}}`). See the
[Cosmos3 NIM reasoning guide](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/nim/reasoning.md) for the full request
reference, the Responses API, structured output, and a runnable task catalog
under [`nim/examples/`](https://github.com/NVIDIA/cosmos-framework/tree/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/nim/examples).

## Run with Transformers

### Quickstart

Set up the environment: [Transformers setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#transformers). This
installs a Transformers release with the Cosmos3 Nano/Super integration.

Run **Cosmos3-Nano** Reasoner inference in process:

```python
from pathlib import Path

import torch
from transformers import AutoProcessor, Cosmos3OmniForConditionalGeneration

model_id = "nvidia/Cosmos3-Nano"
image_path = Path("assets/robot_153.jpg").resolve()

processor = AutoProcessor.from_pretrained(model_id)
model = Cosmos3OmniForConditionalGeneration.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "path": str(image_path)},
            {"type": "text", "text": "Caption the image in detail."},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device, torch.bfloat16)

generated_ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)
print(output[0])
```

The Transformers integration loads only the Reasoner tower from the unified
checkpoint and drops Generator, audio, and action parameters. It returns text for
text, image, and video understanding tasks; it does not generate images, videos,
audio, or actions.

For video inputs, use a `video` content block and pass a sampling rate to
`apply_chat_template`:

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video", "path": "assets/video_caption.mp4"},
            {"type": "text", "text": "Describe the notable events in this video."},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    fps=2,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device, torch.bfloat16)
```

Then reuse the `model.generate` and `batch_decode` block from the image example.

To run **Cosmos3-Super**, change `model_id` to `nvidia/Cosmos3-Super`.
`device_map="auto"` can shard the model across multiple GPUs when Accelerate is
installed. **Cosmos3-Edge** is covered in the notebook below. Use
[vLLM](#run-with-vllm) or [NIM](#run-with-nim) when you need an
OpenAI-compatible server instead of local Python inference.

### Notebook walkthrough

[`run_with_transformers.ipynb`](./transformers.md) is the Python-first
counterpart to the server notebooks: instead of launching a server, it installs an
isolated venv (Transformers from `main`, so Edge is available), registers a
`Cosmos3 Transformers (Python 3.13)` Jupyter kernel, and loads the Reasoner in
process. A small `run_reasoner` helper wraps `apply_chat_template` + `generate`,
and the notebook then runs the image and video examples shown above. Set
`model_id` to `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super`, or
`nvidia/Cosmos3-Edge` in the load cell and re-run; Nano/Super use
`Cosmos3OmniForConditionalGeneration`, while Edge uses
`AutoModelForImageTextToText`. `device_map="auto"` shards Super across multiple
GPUs.

## Run with TensorRT-LLM

### Quickstart

Set up the environment and start the server with the shared
[TensorRT-LLM Reasoner setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#tensorrt-llm-reasoner). It covers the
prebuilt release container or a local source installation, Hugging Face
authentication, and launch commands for **Cosmos3-Nano** or **Cosmos3-Edge**
on one GPU, or **Cosmos3-Super** on four GPUs. Nano and Super use the pinned
`release:1.3.0rc22` image. Edge requires TensorRT-LLM >= `v1.4.0rc2` and uses
`nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc2`. `v1.4.0rc1` does not include
`Cosmos3EdgeForConditionalGeneration`. A source build at or after `39a44fab`
is the fallback when that image is unavailable.

The [`run_with_tensorrt_llm.ipynb`](./tensorrt-llm.md) notebook
maps the container to an allocated loopback port and waits for `/health`.
Keep `COSMOS3_SERVER_DIR` for this request and the § 4 cleanup. For a separate
native launch, set `base_url` to that server’s OpenAI endpoint instead.

```python
from pathlib import Path
import os
import openai

base_url = (Path(os.environ["COSMOS3_SERVER_DIR"]) / "url").read_text().strip() + "/v1"
image_path = Path("assets/robot_153.jpg").resolve()
image_url = image_path.as_uri()

client = openai.OpenAI(api_key="EMPTY", base_url=base_url)

response = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "Caption the image in detail."},
            ],
        }
    ],
    max_tokens=4096,
    seed=0,
)

print(response.choices[0].message.content)
```

For **Cosmos3-Edge**, the Cosmos Framework example asks for one sentence.
Change the text to `Describe what is happening in this image in one sentence.`
and set `max_tokens=1024` and `temperature=0`.

### Notebook walkthrough

[`run_with_tensorrt_llm.ipynb`](./tensorrt-llm.md) launches
**Cosmos3-Nano** or **Cosmos3-Super** from `release:1.3.0rc22`, or
**Cosmos3-Edge** from `release:1.4.0rc2`.
It waits for the server to become healthy
and walks through image and video examples covering detailed captioning,
temporal localization, embodied reasoning, common-sense reasoning, 2D
grounding, describe-anything, action CoT trajectories, driving scenes,
physical plausibility, and situation understanding.

## Run with TensorRT-Edge-LLM

### Quickstart

Set up the environment with the shared
[TensorRT-Edge-LLM setup](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cookbooks/cosmos3/README.md#tensorrt-edge-llm) (upstream install,
`EDGELLM_ROOT`, ONNX/engine workspace). This path targets **Cosmos3-Edge** on
Jetson Thor/Orin, DRIVE, DGX Spark, or an x86 developer build. It is separate
from the datacenter [TensorRT-LLM](#run-with-tensorrt-llm) server.

[`run_with_trt_edge_llm.ipynb`](./trt-edge-llm.md) exports
`nvidia/Cosmos3-Edge`, builds the LLM and visual engines, writes an image
reasoning `input.json` for `assets/robot_153.jpg`, and runs `llm_inference`.

### Notebook walkthrough

[`run_with_trt_edge_llm.ipynb`](./trt-edge-llm.md) is a
command-driven walkthrough (export → engine build → image caption). For
**Cosmos3-Edge-Policy-DROID** on the same runtime, see
[`../generator/action/run_policy_with_trt_edge_llm.ipynb`](../../cosmos3-inference-action-policy/references/trt-edge-llm.md).
