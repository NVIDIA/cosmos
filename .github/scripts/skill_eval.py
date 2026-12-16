# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Use the public Framework evaluator with the Cosmos skills directory."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from urllib.request import urlopen


FRAMEWORK_REV = "62532c775c801084860f18402a1181c4bc4914a7"
ENGINE_PATH = ".github/scripts/skill_eval/run_matrix.py"
ENGINE_DIGEST = "deb16c502886003cac739c1a4b3395ccd4fe3be15858832ea59f56b996f199fe"
CONFIG = Path(__file__).resolve().parents[1] / "skill-eval.yml"
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def load_engine(tmp):
    local = os.environ.get("COSMOS_EVAL_ENGINE")
    if local:
        source = Path(local).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/NVIDIA/cosmos-framework/{FRAMEWORK_REV}/{ENGINE_PATH}"
        with urlopen(url, timeout=30) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != ENGINE_DIGEST:
        raise SystemExit("The Framework matrix driver does not match the pinned SHA-256.")
    path = tmp / "run_matrix.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("cosmos_framework_matrix", path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    engine.SKILLS_DIR = PurePosixPath("skills")
    engine.PR_GROUP_PREFIX = "cosmos-pr"
    return engine


def execution_cases(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config.get("lift") or {}).get("enabled"):
        raise ValueError(
            f"{path}: paired lift needs isolated with-skill and no-skill workspaces. "
            "The current launcher can expose the full Cosmos checkout to both arms."
        )
    return config["evals"]


def check(engine, args):
    parser = argparse.ArgumentParser(description="Validate skill entry points and list evaluator cases without launching jobs.")
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--base", help="Only check skill files changed between this commit and HEAD")
    opts = parser.parse_args(args)
    root = opts.checkout.resolve()
    if opts.base:
        names = engine.skills_in_paths(engine.git_changed_paths(root, opts.base))
    else:
        names = sorted(p.name for p in (root / engine.SKILLS_DIR).glob("*") if p.is_dir())
    plans = []
    for name in names:
        directory = root / engine.SKILLS_DIR / name
        if not directory.is_dir():  # Deleted or renamed in this PR.
            continue
        entry = (directory / "SKILL.md").read_text(encoding="utf-8").splitlines()
        if not entry or entry[0] != "---" or "---" not in entry[1:]:
            raise ValueError(f"{name}/SKILL.md: expected YAML frontmatter")
        fields = entry[1:entry.index("---", 1)]
        if f"name: {name}" not in fields or not any(line.startswith("description:") for line in fields):
            raise ValueError(f"{name}/SKILL.md: expected matching name and a description")
        config_path = engine.eval_config_path(root, name)
        if not config_path.exists():
            print(f"{name}: no eval.config")
            continue
        plan = engine.load_skill_plan(root, name)
        if plan.skipped_reason or not plan.cases:
            raise ValueError(f"{name}: {plan.skipped_reason or 'no eval cases'}")
        cases = execution_cases(config_path)
        if len(cases) != len(set(plan.cases)) or not all(IDENTIFIER.fullmatch(case) for case in plan.cases):
            raise ValueError(f"{name}: case IDs must be present, unique and safe for artifact names")
        for case in cases:
            if not all(isinstance(case.get(k), str) and case[k].strip() for k in ("prompt", "expected_outcome")):
                raise ValueError(f"{name}/{case['id']}: missing prompt or expected_outcome")
        print(f"{name}: {len(plan.cases)} case(s)")
        plans.append(plan)
    config = engine.load_config(CONFIG)
    cells = engine.build_cells(plans, config.backends)
    routed = engine.multi_gpu_cases(plans)
    print(f"{sum(len(p.cases) for p in plans)} cases × {len(config.backends)} backends = {len(cells)} cells"
          f" ({sum((cell.skill, cell.case) in routed for cell in cells)} multi-GPU cells)")
    if len(cells) > 256:
        raise ValueError("More than 256 GitHub matrix jobs. Split this change or partition the workflow matrix.")
    return 0


def main():
    args = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        engine = load_engine(Path(tmp))
        if args[:1] == ["check"]:
            return check(engine, args[1:])
        argv = [*args, "--config", str(CONFIG)]
        options = engine.parse_args(argv)
        if options.mode in {"plan", "run"}:
            scope = ["--base", os.environ["BASE_SHA"]] if os.environ.get("BASE_SHA") else []
            check(engine, ["--checkout", str(options.checkout), *scope])
        elif options.mode == "cell":
            execution_cases(engine.eval_config_path(options.checkout, options.skill, canary=options.skill == engine.CANARY_SKILL))
        return engine.main(argv)


if __name__ == "__main__":
    sys.exit(main())
