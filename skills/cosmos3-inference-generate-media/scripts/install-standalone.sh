#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Standalone Generate Media environments only. Framework runs its own pinned uv sync.
set -euo pipefail

case "${1:-}" in
  diffusers)
    venv=${COSMOS3_DIFFUSERS_VENV:-"$PWD/.venv-cosmos3-diffusers"}
    python_version=3.13
    backend=${COSMOS3_TORCH_BACKEND:-cu130}
    ;;
  trtllm)
    venv=${TRTLLM_VENV:-"$PWD/.venv-trtllm"}
    python_version=3.12
    ;;
  *) echo "Usage: bash $0 {diffusers|trtllm}" >&2; exit 2 ;;
esac

# Run the tested resolver side by side with host uv. Do not update the system
# binary or read the Framework checkout's required-version setting.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
uv_version=0.13.15
if command -v uv >/dev/null; then
  resolver=(uv --no-config)
  if [[ "$(uv --no-config --version | awk '{print $2}')" != "$uv_version" ]]; then
    resolver=(uv --no-config tool run --from "uv==$uv_version" uv --no-config)
  fi
else
  bootstrap=$(mktemp -d)
  trap 'rm -rf -- "$bootstrap"' EXIT
  python3 -m pip install --target "$bootstrap" "uv==$uv_version"
  resolver=("$bootstrap/bin/uv" --no-config)
fi
"${resolver[@]}" --version

if [[ $1 == diffusers ]]; then
  # Reject unsupported backends before creating a half-installed environment.
  if ! "${resolver[@]}" pip install --help | grep -Fw -- "$backend" >/dev/null; then
    echo "uv $uv_version does not support --torch-backend=$backend" >&2
    exit 1
  fi
fi
"${resolver[@]}" venv "$venv" --python "$python_version" --seed --managed-python --allow-existing
python_bin="$venv/bin/python"
if [[ $1 == diffusers ]]; then
  "${resolver[@]}" pip install --python "$python_bin" --torch-backend="$backend" \
    "diffusers @ git+https://github.com/huggingface/diffusers.git" \
    accelerate av cosmos_guardrail huggingface_hub imageio imageio-ffmpeg ipykernel \
    torch torchvision transformers nvidia-modelopt==0.44.0
  # cosmos_guardrail pulls the GUI wheel, which needs libxcb/libGL at import.
  "${resolver[@]}" pip uninstall --python "$python_bin" opencv-python
  "${resolver[@]}" pip install --python "$python_bin" opencv-python-headless==5.0.0.93
  "$python_bin" -I -c 'import cv2; from diffusers import Cosmos3OmniPipeline; print("pipeline import OK")'
else
  # rc27 pins CUTLASS dev and FlashAttention beta. Keep unrelated packages
  # such as mpmath on stable releases. PyPI alone only provides the sdist.
  "${resolver[@]}" pip install --python "$python_bin" --index-strategy unsafe-best-match \
    --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130 \
    --prerelease if-necessary --prerelease-package nvidia-cutlass-dsl=allow --prerelease-package flash-attn-4=allow \
    "tensorrt_llm==1.3.0rc27" "torch==2.13.0+cu130" "torchvision==0.28.0+cu130"
fi
