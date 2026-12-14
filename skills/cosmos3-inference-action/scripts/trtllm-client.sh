#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Run without CLIENT.py to prepare the dedicated client before launching a server.
set -euo pipefail
if (( $# < 2 || $# > 3 )) || [[ $1 != /* || $2 != /* || ${3:-/} != /* ]]; then
    echo "Usage: $0 /absolute/work /absolute/artifacts [/absolute/client.py]" >&2
    exit 2
fi
action_skill="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export COSMOS_ACTION_SKILL="$action_skill"
export COSMOS_ROOT="${COSMOS_ROOT:-${COSMOS_FRAMEWORK_ROOT:-${COSMOS3_REPO:-$HOME/worktrees/cosmos-framework}}/.agents/skills}"
export COSMOS3_TRTLLM_ACTION_OUTPUT_ROOT="$2/outputs"
mkdir -p -- "$1" "$COSMOS3_TRTLLM_ACTION_OUTPUT_ROOT"
cd -- "$1"
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
venv="$1/.venv-client"
python="$venv/bin/python"
if (( $# == 2 )); then
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
    uv venv --no-config "$venv" --python 3.12 --seed --managed-python --allow-existing
    uv pip install --no-config --python "$python" \
        requests safetensors torch numpy imageio imageio-ffmpeg pillow ipython av==18.0.0
fi
if [[ ! -x "$python" ]]; then
    echo "Prepare the client first with $0 '$1' '$2'" >&2
    exit 1
fi
"$python" -I - <<'PY'
import sys
import av, imageio.v3, imageio_ffmpeg, numpy, requests, torch
from IPython.display import Video, display
from PIL import Image
from safetensors.torch import load

print("Action client", sys.executable, "ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
PY
if (( $# == 3 )); then
    exec "$python" -I "$3"
fi
