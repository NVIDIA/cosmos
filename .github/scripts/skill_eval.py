# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Use the public Framework evaluator with the Cosmos skills directory."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from urllib.request import urlopen


FRAMEWORK_REV = "d3312481b50eb22e1b0d9888ffc5714323681dd7"
ENGINE_PATH = ".github/scripts/skill_eval/run_matrix.py"
ENGINE_DIGEST = "383e3064e959a3ce621adcd3ab79c7daff021b85b05b534952a67da6de171e2c"
CONFIG = Path(__file__).resolve().parents[1] / "skill-eval.yml"

# Paths are relative to skills/. Include transitive callers (e.g. Action and
# Transfer follow Generate Media's TensorRT-LLM recipe), not navigational links.
MEDIA = "cosmos3-inference-generate-media"
TRANSFER = "cosmos3-inference-transfer"
REASONING = "cosmos3-inference-reasoning"
ACTION = "cosmos3-inference-action"
DYNAMICS = (f"{ACTION}-forward-dynamics", f"{ACTION}-inverse-dynamics")
POLICY = f"{ACTION}-policy"
SIMULATION = "cosmos3-inference-simulation"
AUTO = f"{SIMULATION}-auto"
SIMULATORS = (AUTO, f"{SIMULATION}-bimanual", f"{SIMULATION}-transfer")
ACTION_CASES = {name: ("*",) for name in (*DYNAMICS, POLICY)}
SHARED_INPUTS = {
    "framework-env.sh": {
        name: ("framework-*",) for name in (MEDIA, REASONING, TRANSFER, *DYNAMICS, *SIMULATORS)
    },
    "run-framework.sh": {name: ("framework-*",) for name in (MEDIA, *DYNAMICS)},
    f"{ACTION}/SKILL.md": ACTION_CASES,
    f"{ACTION}/references": ACTION_CASES,
    f"{ACTION}/assets": ACTION_CASES,
    f"{ACTION}/scripts/cosmos_action_paths.py": {
        **{name: ("framework-*", "diffusers-*", "vllm-*", "sglang-*") for name in DYNAMICS},
        POLICY: ("diffusers-*",),
    },
    f"{ACTION}/scripts/trtllm-client.sh": {name: ("trtllm-*",) for name in DYNAMICS},
    SIMULATION: {name: ("*",) for name in SIMULATORS},
    f"{AUTO}/scripts/install-ffmpeg.sh": {
        AUTO: ("sglang-*", "vllm-*"),
        TRANSFER: ("trtllm-*",),
    },
    # The Edge-FP8 Docker route skips the wheel install. The CPU payload test only reads reference code.
    f"{MEDIA}/scripts/install-standalone.sh": {
        MEDIA: ("diffusers-edge-*", "diffusers-nano-*", "trtllm-edge-t2i", "trtllm-nano-*", "distilled-trtllm-*"),
        **{name: ("trtllm-nano-*",) for name in (*DYNAMICS, TRANSFER)},
    },
    f"{MEDIA}/scripts/docker_server.py": {
        MEDIA: ("trtllm-edge-fp8-*",),
        **{name: ("vllm-*", "trtllm-edge-fp8-*") for name in DYNAMICS},
        POLICY: ("vllm-*",),
        REASONING: ("tensorrt-llm-*",),
    },
    f"{MEDIA}/references/trt-llm.md": {
        MEDIA: ("trtllm-*", "distilled-trtllm-*"),
        **{name: ("trtllm-*",) for name in (*DYNAMICS, TRANSFER)},
    },
    f"{MEDIA}/references/vllm-omni.md": {name: ("vllm-*",) for name in (MEDIA, *DYNAMICS, POLICY)},
    f"{MEDIA}/references/sglang.md": {name: ("sglang-*",) for name in (MEDIA, *DYNAMICS)},
    f"{MEDIA}/references/skill-notes.md": {**ACTION_CASES, TRANSFER: ("vllm-*", "sglang-*", "trtllm-*")},
    "cosmos3-inference-nim/SKILL.md": {MEDIA: ("nim-*",)},
}


# Companion tools travel with the same reviewed, immutable Framework driver.
TOOL_DIGESTS = {
    "publish": "4fca721d7e803ded3186cded937c5d3c6d8216461c577928a6a5947b0883cb88",
    "review_fork": "05da9ac92980a51249ab83ee6e1e8d1cb3ff1d91acedf628620ad474166c72de",
    "runner_preflight": "c94f0484b738d747ac2eaab01f29cd9cacc07ea2c22cb2e83941ea30dd98bfd4",
}


def fetch_pinned(tmp, filename, digest):
    local = os.environ.get("COSMOS_EVAL_ENGINE")
    if local:
        path = Path(local)
        source = (path if filename == "run_matrix.py" else path.with_name(filename)).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/NVIDIA/cosmos-framework/{FRAMEWORK_REV}/{ENGINE_PATH.rsplit('/', 1)[0]}/{filename}"
        with urlopen(url, timeout=30) as response:
            source = response.read()
    if hashlib.sha256(source).hexdigest() != digest:
        raise SystemExit(f"Framework {filename} does not match the pinned SHA-256.")
    path = tmp / filename
    path.write_bytes(source)
    return path


def load_engine(tmp):
    path = fetch_pinned(tmp, "run_matrix.py", ENGINE_DIGEST)
    spec = importlib.util.spec_from_file_location("cosmos_framework_matrix", path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    engine.SKILLS_DIR = PurePosixPath("skills")
    engine.PR_GROUP_PREFIX = "cosmos-pr"
    engine.SKILL_DEPENDENCIES = SHARED_INPUTS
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
    engine.validate_skill_sources(root)
    if opts.base:
        targets = engine.targets_in_paths(engine.git_changed_paths(root, opts.base))
    else:
        targets = {engine.matrix_identifier(p.name): {"*"} for p in sorted((root / engine.SKILLS_DIR).glob("*")) if p.is_dir()}
    plans = []
    for name, patterns in targets.items():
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
        for case in cases:
            if not all(isinstance(case.get(k), str) and case[k].strip() for k in ("prompt", "expected_outcome")):
                raise ValueError(f"{name}/{case['id']}: missing prompt or expected_outcome")
        plan = engine.scoped_plan(plan, patterns)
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
        if args[:1] == ["tool"]:
            if len(args) < 2 or args[1] not in TOOL_DIGESTS:
                raise SystemExit("Unknown Framework control tool")
            if args[1] == "publish":
                fetch_pinned(Path(tmp), "run_matrix.py", ENGINE_DIGEST)
            tool = fetch_pinned(Path(tmp), args[1] + ".py", TOOL_DIGESTS[args[1]])
            return subprocess.run([sys.executable, str(tool), *args[2:]], check=False).returncode
        engine = load_engine(Path(tmp))
        if args[:1] == ["check"]:
            return check(engine, args[1:])
        argv = [*args, "--config", str(CONFIG)]
        options = engine.parse_args(argv)
        if options.mode in {"plan", "run"}:
            scope = ["--base", os.environ["BASE_SHA"]] if os.environ.get("BASE_SHA") else []
            check(engine, ["--checkout", str(options.checkout), *scope])
        elif options.mode == "cell":
            engine.validate_skill_sources(options.checkout)
            execution_cases(engine.eval_config_path(options.checkout, options.skill, canary=options.skill == engine.CANARY_SKILL))
        return engine.main(argv)


if __name__ == "__main__":
    sys.exit(main())
