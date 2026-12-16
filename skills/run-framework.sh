#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Single-GPU AV or image inference. Pass the same flags as cosmos_framework.scripts.inference.
# Optional setup prepares the venv for a separate GPU check or input preparation.
set -euo pipefail

if (( $# < 2 )) || [[ $1 != setup && $1 != av && $1 != image ]]; then
    printf "Usage: bash %s setup /absolute/framework/root [checkpoint ...]\n       bash %s av|image /absolute/framework/root <inference flags ...>\n" "$0" "$0" >&2
    exit 2
fi
mode=$1
export COSMOS_FRAMEWORK_ROOT=$2
shift 2
if [[ $mode != setup && $# -eq 0 ]]; then
    echo 'Supply inference flags for av or image.' >&2
    exit 2
fi

# Preserve relative paths in inference flags by resolving them from the caller's cwd.
caller=$PWD
helper="$(cd "$(dirname "$0")" && pwd -P)/framework-env.sh"
export COSMOS3_UV_ENV="${COSMOS3_UV_ENV:-${UV_PROJECT_ENVIRONMENT:-$COSMOS_FRAMEWORK_ROOT/.venv}}"
if [[ $COSMOS3_UV_ENV != /* ]]; then
    COSMOS3_UV_ENV="$COSMOS_FRAMEWORK_ROOT/$COSMOS3_UV_ENV"
fi
source "$helper" checkout
python="$UV_PROJECT_ENVIRONMENT/bin/python"
group=${COSMOS3_UV_GROUP:-cu130-train}
version=0.11.29
stamp="$UV_PROJECT_ENVIRONMENT/.cosmos-framework-sync"
identity="$(git -C "$COSMOS_FRAMEWORK_ROOT" rev-parse HEAD) $group $version $COSMOS_FRAMEWORK_ROOT"

synced=false
if [[ ! -x $python || ( $mode == image && ! -x $UV_PROJECT_ENVIRONMENT/bin/torchrun ) ||
      ! -f $stamp || $(<"$stamp") != "$identity" ]]; then
    uv_bin=uv
    matches_pin() {
        local info
        info=$("$1" --version 2>/dev/null) || return 1
        [[ $info == "uv $version" || $info == "uv $version "* ]]
    }
    if ! matches_pin "$uv_bin"; then
        # Install beside the host uv. Do not change PATH or shell profiles.
        install_dir="$HOME/.local/uv-$version"
        uv_bin="$install_dir/uv"
        if ! matches_pin "$uv_bin"; then
            curl -fsSL "https://astral.sh/uv/$version/install.sh" |
                env UV_INSTALL_DIR="$install_dir" INSTALLER_NO_MODIFY_PATH=1 sh
        fi
    fi
    matches_pin "$uv_bin" || { echo "Expected uv $version" >&2; exit 1; }
    rm -f "$stamp"
    GIT_LFS_SKIP_SMUDGE=1 "$uv_bin" sync --locked --all-extras --group="$group"
    [[ -x $python ]] || { echo "Missing Framework interpreter at $python" >&2; exit 1; }
    synced=true
fi

if [[ $mode == image ]]; then
    # Match the native image recipe. Host libraries can shadow the venv's CUDA libraries.
    export LD_LIBRARY_PATH=
else
    # TorchCodec may need the SONAME aliases for PyAV's hashed FFmpeg libraries.
    links="$UV_PROJECT_ENVIRONMENT/torchcodec_ffmpeg_links"
    lib_dir=
    for lib in "$UV_PROJECT_ENVIRONMENT"/lib/python*/site-packages/av.libs/lib{avcodec,avdevice,avfilter,avformat,avutil,swresample,swscale}-*.so.*; do
        [[ -f $lib ]] || continue
        mkdir -p "$links"
        name=${lib##*/}
        version_part=${name##*.so.}
        ln -sfn "$lib" "$links/${name%%-*}.so.${version_part%%.*}"
        lib_dir=${lib%/*}
    done
    if [[ -n ${lib_dir:-} ]]; then
        export LD_LIBRARY_PATH="$links:$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

args=("$@")
checkpoints=()
if [[ $mode == setup ]]; then
    checkpoints=("$@")
else
    for i in "${!args[@]}"; do
        case ${args[i]} in
            --checkpoint-path) checkpoints+=("${args[i+1]:?missing checkpoint path}") ;;
            --checkpoint-path=*) checkpoints+=("${args[i]#*=}") ;;
        esac
    done
fi
if (( ${#checkpoints[@]} == 0 )); then
    checkpoints=("${COSMOS3_CHECKPOINT_PATH:-Cosmos3-Nano}")
    args+=(--checkpoint-path "${checkpoints[0]}")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" COSMOS_TRAINING=0
export COSMOS_FRAMEWORK_REUSE_PRIVATE_HUB=1
source "$helper" preflight "${checkpoints[@]}"
if [[ $synced == true ]]; then
    printf '%s\n' "$identity" > "$stamp"
fi
[[ $mode != setup ]] || exit 0

export PYTHONPATH="$COSMOS_FRAMEWORK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$caller"
if [[ $mode == image ]]; then
    echo "Launching $UV_PROJECT_ENVIRONMENT/bin/torchrun --nproc-per-node=1 -m cosmos_framework.scripts.inference"
    exec "$UV_PROJECT_ENVIRONMENT/bin/torchrun" --nproc-per-node=1 \
        -m cosmos_framework.scripts.inference "${args[@]}"
fi

export MASTER_ADDR="${COSMOS3_MASTER_ADDR:-${MASTER_ADDR:-127.0.0.1}}"
export MASTER_PORT="${COSMOS3_NANO_TEXT_MASTER_PORT:-${MASTER_PORT:-}}"
if [[ -z $MASTER_PORT ]]; then
    MASTER_PORT=$("$python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
fi
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
exec "$python" -m cosmos_framework.scripts.inference "${args[@]}"
