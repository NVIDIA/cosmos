#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Check the video tools in the environment that encodes the output.
set -euo pipefail

if ! ffmpeg -version >/dev/null 2>&1 || ! ffprobe -version >/dev/null 2>&1; then
  if ! command -v apt-get >/dev/null; then
    echo "Install FFmpeg with FFprobe on this client (brew install ffmpeg on macOS)." >&2
    exit 1
  fi
  apt=(apt-get)
  if (( EUID != 0 )); then
    command -v sudo >/dev/null || { echo "Install ffmpeg and ffprobe as an administrator." >&2; exit 1; }
    apt=(sudo apt-get)
  fi
  "${apt[@]}" update
  "${apt[@]}" install -y --no-install-recommends ffmpeg
fi
ffmpeg -version >/dev/null
ffprobe -version >/dev/null

if [[ ${1:-} == --check-h264 ]]; then
  # Exercise the video server's encoder and MP4 muxer without loading a model.
  ffmpeg -nostdin -hide_banner -loglevel error -f lavfi -i color=s=32x32:d=1 \
    -frames:v 1 -an -c:v libx264 -pix_fmt yuv420p -movflags frag_keyframe+empty_moov \
    -f mp4 pipe:1 >/dev/null
fi
