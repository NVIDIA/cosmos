# Prepare the Cosmos Framework environment

Set `SIM_TRANSFER_SKILL` to the absolute skill directory as described in [the skill](../SKILL.md). Set `FRAMEWORK_DIR` to a separate [public Framework checkout](https://github.com/NVIDIA/cosmos-framework). Install its code and lockfile together. Subsequent native commands run in that environment.

## Install the matched environment

Use Linux, Python **3.13**, uv **0.11.29** and a CUDA group supported by your
NVIDIA driver. The command below invokes that uv version through `uvx`.
Set `FRAMEWORK_DIR` to the destination for a new checkout:

```bash
export FRAMEWORK_DIR="${FRAMEWORK_DIR:?Set the absolute Framework checkout destination}"
COSMOS_FRAMEWORK_REV="${COSMOS_FRAMEWORK_REV:-2af37d506d47d9d8b6652ef174afffeda5cf316a}"  # cosmos-framework revision this skill was validated with
[ -d "$FRAMEWORK_DIR/.git" ] || { git clone https://github.com/NVIDIA/cosmos-framework.git "$FRAMEWORK_DIR" \
  && git -C "$FRAMEWORK_DIR" checkout --quiet "$COSMOS_FRAMEWORK_REV"; }
cd "$FRAMEWORK_DIR"
[ "$(git rev-parse HEAD)" = "$COSMOS_FRAMEWORK_REV" ] \
  || echo "WARNING: $FRAMEWORK_DIR is not at the validated cosmos-framework revision $COSMOS_FRAMEWORK_REV" >&2

: "${SIM_TRANSFER_SKILL:?Set the absolute path to the Cosmos skill}"
test -f "$SIM_TRANSFER_SKILL/assets/sample_args.json"
uvx --from uv==0.11.29 uv sync --locked --python 3.13 --all-extras --group cu130-train
source .venv/bin/activate
export COSMOS_INTERNAL=0 COSMOS_TRAINING=1 COSMOS_SMOKE=0
export COSMOS_DEVICE=cuda WANDB_MODE=disabled
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

A new clone is checked out at the cosmos-framework revision this skill was
validated with (`COSMOS_FRAMEWORK_REV`). For an existing checkout, skip cloning,
set `FRAMEWORK_DIR` to its root and run the remaining commands there; the block
warns when it is at a different revision. For CUDA 12.8, use `cu128-train` consistently.
Both training groups include matched NPP packages. Complete the
[native-library and CUDA-toolkit setup](environment.md) on each host.
Use the [multi-node launcher](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/multinode-training.md) for two four-GPU
hosts.

[Nano conversion](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/nano-conversion.md)
uses this checkout and environment, checks the converter's source hash and
records the actual Framework revision. No separate converter checkout is needed.

## Enable Hugging Face downloads

Sign in with `hf auth login`, or supply your own `HF_TOKEN` for a non-interactive
job. Accept the license for each gated model you download. The default inference
commands also load [Cosmos-Guardrail1](https://huggingface.co/nvidia/Cosmos-Guardrail1)
for its blocklist and face-blur resources and
[Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)
for text filtering. Allow Hugging Face access on the first run and retain the
cache for subsequent runs. Keep tokens out of command output, saved notebooks
and support logs.

## Continue with the example workflow

Download the [Hugging Face examples](hf-sample.md). Use **example2** for
captioning, [bundle preparation](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/local-dataset.md), training and
inference. The **example1** walkthrough covers long-rollout inference. Saved
captions need no caption-service credentials; follow [captioning](caption-guide.md)
to generate new captions.

The example download contains media and captions. The
[bundle preparation guide](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/local-dataset.md) downloads the text
tokenizer from Hugging Face.
[Nano conversion](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/nano-conversion.md)
downloads the model and video VAE for training. Continue with
[post-training](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/SKILL.md) or
[inference](../SKILL.md).

## References

- [Environment and native-library requirements](environment.md)
- [Two-node training launcher](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/multinode-training.md)
- [Nano checkpoint conversion](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/nano-conversion.md)
- [Hugging Face examples](hf-sample.md)
- [Local training bundle preparation](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-transfer/references/local-dataset.md)
