# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Validate Framework imports and the Bimanual receipt, optionally with an installed runtime."""

import argparse
import ast
import codeop
import importlib
import re
import subprocess
import symtable
import sys
from functools import cache
from pathlib import Path

import bump_framework_rev as pins

PREFIX = re.compile(r"^\s*(?:from|import)\s+cosmos_framework\b")


def imports(path):
    """Read Python statements, including indented and multiline examples in skill cells."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not PREFIX.match(line):
            continue
        source = line.strip()
        for continuation in lines[number:]:
            if codeop.compile_command(source) is not None:
                break
            source += "\n" + continuation
        for node in ast.parse(source).body:
            if isinstance(node, ast.ImportFrom):
                yield number, node.module, [name.name for name in node.names]
            elif isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.split(".")[0] == "cosmos_framework":
                        yield number, name.name, []


@cache
def exports(repo, module):
    path = repo.joinpath(*module.split("."))
    path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    if not path.is_file():
        raise ImportError(f"missing module {module}")
    table = symtable.symtable(path.read_text(encoding="utf-8"), str(path), "exec")
    return {symbol.get_name() for symbol in table.get_symbols() if symbol.is_imported() or symbol.is_assigned()}


def check_imports(files, repo, runtime):
    failures = []
    count = 0
    if runtime:
        sys.path.insert(0, str(repo))
    for path in files:
        for line, module, names in imports(path):
            count += 1
            try:
                if runtime:
                    obj = importlib.import_module(module)
                    if not Path(obj.__file__).resolve().is_relative_to(repo):
                        raise ImportError(f"{module} was loaded from outside {repo}")
                    for name in names:
                        getattr(obj, name)
                else:
                    missing = set(names) - exports(repo, module)
                    if missing:
                        raise ImportError(f"{module} is missing {sorted(missing)}")
            except Exception as exc:
                failures.append(f"{path}:{line}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))
    if not count:
        raise SystemExit("No Framework imports found in skills.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-repo", required=True, type=Path)
    parser.add_argument(
        "--runtime", action="store_true", help="Import symbols using a configured Framework environment"
    )
    args = parser.parse_args()
    repo = args.framework_repo.resolve()
    count = check_imports(pins.skill_files(), repo, args.runtime)
    print(f"Verified {count} Framework import sites ({'runtime' if args.runtime else 'static'}).")
    skill = pins.SKILLS / "cosmos3-inference-simulation-bimanual"
    subprocess.run(
        [
            sys.executable,
            "scripts/validate_unified_v1.py",
            "--repo-root",
            str(repo),
            "--receipt",
            "references/unified-v1-action-schema-receipt.json",
        ],
        cwd=skill,
        check=True,
    )


if __name__ == "__main__":
    main()
