# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Source in Bash before installing Framework, then again after uv sync.
#   source "$SKILL_DIR/../framework-env.sh" checkout
#   source "$SKILL_DIR/../framework-env.sh" preflight [Cosmos3-Nano ...]
# Pass checkpoint names only for Hub-backed loads. Local snapshots need no cache change.

cosmos_framework_env() {
    local COSMOS_FRAMEWORK_REV=301a6246d3fe9399a5caa7671017ef3ee5d3cc94
    local root="${COSMOS_FRAMEWORK_ROOT:-${COSMOS3_REPO:-${FRAMEWORK_DIR:-$HOME/worktrees/cosmos-framework}}}"
    local mode="${1:-}" head cache
    if [[ $mode != checkout && $mode != preflight ]]; then
        echo 'Source framework-env.sh with checkout or preflight.' >&2
        return 2
    fi
    shift
    # lidar_paths.py resolves its own filename and indexes parents[7] during import.
    # A symlink to a shallow tree does not add a physical path component.
    python3 - "$root" <<'PY' || return 1
import sys
from pathlib import Path

root = Path(sys.argv[1])
if not root.is_absolute() or len(root.resolve().parts) < 4:
    sys.exit("Use an absolute checkout at least three directories deep, e.g. /app/worktrees/repo")
PY
    if [[ $mode == checkout && ! -e "$root/.git" ]]; then
        mkdir -p "$(dirname "$root")" || return 1
        GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout "${COSMOS3_GIT_URL:-https://github.com/NVIDIA/cosmos-framework.git}" "$root" || return 1
        GIT_LFS_SKIP_SMUDGE=1 git -C "$root" checkout --detach "$COSMOS_FRAMEWORK_REV" || return 1
    fi
    head=$(git -C "$root" rev-parse HEAD) || return 1
    if [[ $head != "$COSMOS_FRAMEWORK_REV" || ! -f "$root/cosmos_framework/scripts/inference.py" ]]; then
        echo "Expected Cosmos Framework $COSMOS_FRAMEWORK_REV. Choose a fresh COSMOS_FRAMEWORK_ROOT." >&2
        return 1
    fi
    # Do not reset or silently consume local edits. A generated venv or cache
    # inside a checkout can be untracked, so check only tracked files here.
    if ! git -C "$root" diff --quiet HEAD --; then
        echo "Framework checkout has local changes. Choose a fresh COSMOS_FRAMEWORK_ROOT." >&2
        return 1
    fi
    export COSMOS_FRAMEWORK_ROOT="$root" COSMOS3_REPO="$root" FRAMEWORK_DIR="$root"
    export UV_PROJECT_ENVIRONMENT="${COSMOS3_UV_ENV:-$root/.venv}"
    echo "Cosmos Framework $head at $root"
    cd "$root" || return 1
    [[ $mode == preflight ]] || return 0

    local python="$UV_PROJECT_ENVIRONMENT/bin/python"
    [[ -x "$python" ]] || { echo "Run uv sync in $root before preflight." >&2; return 1; }
    if (( $# )); then
        # Framework rejects symlinks in blobs even if their targets exist. Links
        # inside snapshots are normal. Preserve both the shared cache and login.
        cache=$("$python" - "$@" <<'PY'
import os
import sys
import tempfile
from pathlib import Path

home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or str(home / "hub")
hub = Path(os.path.expandvars(hub)).expanduser()
for model in sys.argv[1:]:
    if not model.startswith("Cosmos3-") or "/" in model:
        continue
    store = hub / ("models--nvidia--" + model)
    blobs = store / "blobs"
    if (store.is_symlink() or blobs.is_symlink() or
            (blobs.is_dir() and any(p.is_symlink() or not p.is_file() or p.name.endswith(".incomplete")
                                    for p in blobs.iterdir()))):
        if os.environ.get("COSMOS_FRAMEWORK_REUSE_PRIVATE_HUB") == "1":
            # Reuse the cache across shells in this checkout. Keep its lifetime
            # tied to the workspace, leaving the shared Hub and login untouched.
            private = Path.cwd() / f".cosmos-framework-hub-{os.geteuid()}"
            private.mkdir(mode=0o700, exist_ok=True)
            stat = private.lstat()
            if private.is_symlink() or stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
                sys.exit("Expected an owner-only private Framework Hub cache")
            print(private.resolve())
        else:
            print(tempfile.mkdtemp(prefix=".framework-hub-", dir=Path.cwd()))
        break
PY
        ) || return 1
        if [[ -n "$cache" ]]; then
            export HF_HUB_CACHE="$cache"
            echo "Incompatible shared model blobs. Using private HF_HUB_CACHE=$cache" >&2
        fi
    fi
    COSMOS_TRAINING=0 "$python" -c 'from cosmos_framework.scripts.inference import main'
}

cosmos_framework_env "$@"
