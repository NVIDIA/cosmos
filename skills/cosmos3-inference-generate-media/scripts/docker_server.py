# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Start one local Cosmos server or stop it using its private COSMOS3_SERVER_DIR."""

import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time


# Run *inside* the serving container. Bound the MPI process, not just a docker client.
MPI_CHECK = """
set -e
probe() {
    timeout -k 5s 30s python -c 'from mpi4py import MPI; print("MPI size", MPI.COMM_WORLD.Get_size())'
}
if ! probe; then
    echo 'Single-GPU MPI probe failed. Testing Open MPI ob1 in this container.' >&2
    export OMPI_MCA_pml=ob1
    probe
fi
exec "$@"
"""


def docker(*args, timeout=30, **kwargs):
    return subprocess.run(
        ["docker", *args],
        text=True,
        errors="replace",
        timeout=timeout,
        check=True,
        stdout=subprocess.PIPE,
        **kwargs,
    ).stdout.strip()


def stop(directory):
    """Never remove a container identified only by name or a partial ID."""
    cid = (directory / "cid").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise ValueError(f"Invalid container ID in {directory}")
    query = ("ps", "-aq", "--no-trunc", "--filter", f"id={cid}")
    if docker(*query):
        owner = docker("inspect", "-f", '{{ index .Config.Labels "cosmos.run" }}', cid)
        if owner != (directory / "owner").read_text():
            raise RuntimeError(f"Container {cid} belongs to another run")
        # Keep startup diagnostics even on an early exit. Always attempt removal.
        try:
            logs = docker("logs", "--tail", "1000", cid, stderr=subprocess.STDOUT)
            (directory / "server.log").write_text(logs + "\n")
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Could not save container logs: {error}", file=sys.stderr)
        # A GPU process can take longer to exit than the daemon allows for rm -f.
        # Give it time to exit and retry once, always checking stopped containers.
        for attempt in range(2):
            try:
                docker("rm", "-f", cid)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                if attempt:
                    raise
                print(f"Removal of {cid} failed: {error}", file=sys.stderr)
            if not docker(*query):
                break
            if not attempt:
                print(
                    f"Container {cid} still present. Retrying in 20 seconds.",
                    file=sys.stderr,
                )
                time.sleep(20)
        else:
            raise RuntimeError(f"Container {cid} still present after removal")
    (directory / "url").unlink(missing_ok=True)
    print(
        f"Confirmed container {cid} absent. Run directory: {directory}", file=sys.stderr
    )


def ready(url, vllm):
    # curl bounds the whole request even if a server accepts but never replies.
    result = subprocess.run(
        [
            "curl",
            "--noproxy",
            "*",
            "-s",
            "--max-time",
            "5",
            "-w",
            "\n%{http_code}",
            url + ("/v1/models" if vllm else "/health"),
        ],
        text=True,
        errors="replace",
        capture_output=True,
        timeout=10,
    )
    body, _, status = result.stdout.rpartition("\n")
    if result.returncode or status != "200":
        return False
    if not vllm:
        return True
    try:
        return bool(json.loads(body)["data"][0]["id"])
    except (ValueError, TypeError, KeyError, IndexError):
        return False


def start(directory, profile, args, wait=1800):
    separator = args.index("--")
    options, image, command = (
        args[:separator],
        args[separator + 1],
        args[separator + 2 :],
    )
    if profile == "trt-single":
        gpu = options[options.index("--gpus") + 1]
        if not re.fullmatch(r"device=[a-zA-Z0-9.-]+", gpu):
            raise ValueError("trt-single requires one GPU UUID or index")
        command = ["bash", "-c", MPI_CHECK, "mpi-probe", *command]
    cidfile = directory / "cid"
    if cidfile.exists() or (directory / "url").exists():
        raise ValueError("Use a fresh COSMOS3_SERVER_DIR for each launch")
    # Claim a fresh run atomically before cleanup can become responsible for its ID.
    owner = secrets.token_hex(16)
    with (directory / "owner").open("x") as marker:
        marker.write(owner)
    print(f"Server run directory: {directory}", file=sys.stderr)
    try:
        cid = docker(
            "run",
            "-d",
            "--cidfile",
            str(cidfile),
            "--label",
            f"cosmos.run={owner}",
            "-p",
            "127.0.0.1::8000",
            *options,
            image,
            *command,
            timeout=3600,
        )
        if not re.fullmatch("[0-9a-f]{64}", cid) or cidfile.read_text().strip() != cid:
            raise RuntimeError("Unexpected Docker container ID")
        address = docker("port", cid, "8000/tcp")
        if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", address):
            raise RuntimeError(f"Unexpected Docker port binding: {address}")
        url = f"http://{address}"
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                raise RuntimeError(f"Container {cid} exited during startup")
            if ready(url, profile == "vllm"):
                (directory / "url").write_text(url + "\n")
                print(url)
                return
            time.sleep(2)
        raise TimeoutError(f"Server {url} was not ready within {wait} seconds")
    except BaseException:
        if cidfile.is_file() and cidfile.stat().st_size:
            stop(directory)
        raise


if __name__ == "__main__":
    run = Path(os.environ["COSMOS3_SERVER_DIR"]).resolve(strict=True)
    if sys.argv[1:] == ["stop"]:
        stop(run)
    elif len(sys.argv) > 1 and sys.argv[1] in ("trt-single", "trt", "vllm"):
        start(run, sys.argv[1], sys.argv[2:])
    else:
        sys.exit(
            "Use stop or {trt-single,trt,vllm} [docker options] -- IMAGE COMMAND ..."
        )
