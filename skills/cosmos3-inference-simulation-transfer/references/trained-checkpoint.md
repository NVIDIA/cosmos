# Generate from a trained Stage 3 checkpoint

Use this route for a native checkpoint from the Sim-Transfer training walkthrough.
For the Hugging Face release, use [step 1](../SKILL.md#1-select-the-matched-inference-checkpoint)
and its own `config.json`. Passing training overrides to the release can cause
a configuration mismatch.

Return to the training shell and select the completed Stage 3 iteration directory
as `SIM_TRANSFER_DCP_ROOT`. Keep the Stage 0 and Stage 2 parent directories, the
prepared training bundle, the converted Nano snapshot and the video VAE from
the same run. The local recipe resolves those paths before loading EMA weights
from the Stage 3 `model/` directory.

The following block replaces checkpoint selection even when an older training
guide assumes the release download already defined the resource overrides.

```bash
: "${SIM_TRANSFER_DCP_ROOT:?Select a completed Stage 3 checkpoint from your training run}"
export COSMOS_SIM_TRANSFER_STAGE0_CHECKPOINT="${STAGE0_CKPT_ROOT:?Use the Stage 0 parent from the training walkthrough}"
export COSMOS_SIM_TRANSFER_STAGE2_CHECKPOINT="${STAGE2_CKPT_ROOT:?Use the Stage 2 parent from the training walkthrough}"
export COSMOS_SIM_TRANSFER_LOCAL_BUNDLE="${SIM_TRANSFER_TRAINING_BUNDLE:?Use the prepared example2 training bundle}"
: "${VIDEO_VAE_PATH:?Use the HF video VAE path from the training walkthrough}"
: "${NANO_HF_DIR:?Use the converted Nano snapshot directory from the training walkthrough}"
SIM_TRANSFER_RESOURCE_OVERRIDES=(
  model.config.tokenizer.bucket_name=
  model.config.tokenizer.object_store_credential_path_pretrained=
  "model.config.tokenizer.vae_path=$VIDEO_VAE_PATH"
  model.config.vlm_config.tokenizer.config_variant=hf
  "model.config.vlm_config.tokenizer.pretrained_model_name=$NANO_HF_DIR/text_tokenizer"
  model.config.vlm_config.pretrained_weights.enabled=False
  model.config.teacher_forcing_frames_per_chunk=1
  model.config.kv_cache_dtype=null
  "++model.config._auto_camera_fps=null"
)
SIM_TRANSFER_CHECKPOINT_ARGS=(
  --checkpoint-path "$SIM_TRANSFER_DCP_ROOT"
  --config-file cosmos_framework/configs/simulation/local.py
  --experiment sim_local_transfer
  --credential-path ""
  --use-ema-weights
  --experiment-overrides "${SIM_TRANSFER_RESOURCE_OVERRIDES[@]}"
)
```

Run [input preparation and generation](../SKILL.md#2-prepare-the-example2-controls-and-prompt)
in the same shell. Use `"${SIM_TRANSFER_CHECKPOINT_ARGS[@]}"` for all checkpoint
arguments. It already includes the overrides. To switch back to the published
model, rerun step 1 before generating.
