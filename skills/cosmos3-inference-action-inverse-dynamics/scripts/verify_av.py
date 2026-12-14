# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify staged AV inverse-dynamics outputs without rewriting model results."""

import argparse
import json
import math
from pathlib import Path


def verify_av(output_root: Path, backend: str) -> None:
    run = output_root / "action_inverse_dynamics_av_custom" / "av_inverse_0"
    sample = json.loads((run / "sample_outputs.json").read_text())
    action = sample["outputs"][0]["content"]["action"]
    if not (isinstance(action, list) and len(action) == 60 and all(
        isinstance(row, list) and len(row) == 9
        and all(type(x) in (int, float) and math.isfinite(x) for x in row)
        for row in action
    )):
        raise ValueError("Expected 60 rows of 9 finite action values")
    if backend == "framework":
        if sample.get("status") != "success":
            raise ValueError("Framework sample did not succeed")
    elif backend == "vllm":
        initial = json.loads((run / "response.json").read_text())
        final = json.loads((run / "final.json").read_text())
        saved = json.loads((run / "action.json").read_text())
        if not initial["id"] or final["id"] != initial["id"] or final["status"] != "completed":
            raise ValueError("Expected the completed vLLM job for this request")
        if saved != final["action"] or action != saved["data"]:
            raise ValueError("Staged actions differ from the final vLLM response")
    else:
        raise ValueError(f"Unsupported backend {backend}")
    print(f"{run}/sample_outputs.json verified, action shape (60, 9), all values finite")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("framework", "vllm"))
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    verify_av(args.output_root, args.backend)
