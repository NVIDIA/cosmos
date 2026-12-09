# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check evaluation notebooks and the audited VLMEvalKit dependency lists."""

import re
import subprocess
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2] / "evaluation/cosmos3"
# Dependency removals carried over from the Framework license audit.
REMOVED = {"plyfile", "pyyaml-include", "polygon3", "distance", "levenshtein", "unidecode", "pymupdf"}


def check_notebooks() -> None:
    notebooks = sorted(ROOT.rglob("*.ipynb"))
    if not notebooks:
        raise SystemExit(f"No evaluation notebooks found under {ROOT}")
    for path in notebooks:
        try:
            nbformat.validate(nbformat.read(path, as_version=nbformat.NO_CONVERT))
        except Exception as error:
            raise SystemExit(f"{path}: {error}") from error
    subprocess.run(["ruff", "check", "--select", "E9,F63,F7,F82", "--", *notebooks], check=True)
    print(f"Validated {len(notebooks)} notebooks.")


def check_requirements() -> None:
    toolkit = ROOT / "reasoner/vlmevalkit"
    if not (toolkit / "requirements.txt").is_file():
        raise SystemExit(f"Missing VLMEvalKit requirements under {toolkit}")
    for path in sorted(toolkit.rglob("requirements*.txt")):
        for line in path.read_text().splitlines():
            package = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
            if package and re.sub(r"[-_.]+", "-", package[1]).lower() in REMOVED:
                raise SystemExit(f"{path}: previously removed dependency {package[1]}")


if __name__ == "__main__":
    check_notebooks()
    check_requirements()
