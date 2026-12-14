#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Check the notebook client's video tools before starting a GPU server.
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
