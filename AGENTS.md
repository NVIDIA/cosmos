# AGENTS.md — Cosmos

This is the landing repository for NVIDIA Cosmos: the README, the [model reference](docs/reference/models.md) and the [Cosmos Cookbook](COOKBOOK.md), an index of agent-runnable recipes. For Generate Media, Reasoning, Transfer, NIM, Action, or Simulation inference, start in [skills/](skills/) and open the matching `SKILL.md`. Cosmos 3 evaluation recipes live in `evaluation/cosmos3/`. The post-training and quantization entries in the cookbook lead to [Cosmos Framework](https://nvda.ws/4zRE0Md), which also provides the runtime and environment setup.

For file-based Cosmos Framework inference, use a clean checkout at the revision in [framework-env.sh](skills/framework-env.sh). Give each sample a unique name. A rerun regenerates outputs by default. To continue an unchanged run, use `--resume` with the same output directory. Omit timing and profiling flags when reusing outputs. Benchmark and profiling runs always execute every pass. Use a fresh directory for comparisons and scoring so older files stay out of the evaluation.

## Where things go

- Find inference skills in `skills/<name>/`. The matching entries under `.agents/skills/` (Codex) and `.claude/skills/` (Claude Code) are relative symlinks to that directory.
- Model facts (sizes, inputs, outputs, generation settings) belong in `docs/reference/models.md`.
- The recipe catalog is `COOKBOOK.md`.
- Use the [Cosmos Developer Index](DEVELOPER_INDEX.md) to discover tools, datasets, and research for building world models with Cosmos or your own models. Browse Data, Train, Accelerate, Deploy, or Dataset highlights.
- Follow the links in the Developer Index to upstream documentation for model support, setup, and terms.

## Keep in sync

- The example-checkpoint table appears in both `README.md` (Models) and `docs/reference/models.md` (Family). Change its rows in both files in the same commit.
- `COOKBOOK.md`: one short name per recipe; industry tags (`ANY` `AV` `ROB` `INFRA` `MFG` `AG` `MED`) and GPU-budget tags (`S` `M` `L` `XL`) only from its legend; each URL once, in the link block at the bottom. The full rules are in the maintainer comment at the top of that file.
- README "What's new" entries go newest first, as `- **[Mon YYYY]** …`.

## Links

Link files in this repository with relative paths. A link to a branch (`/blob/<branch>/…`) breaks once the branch is merged and deleted.

## Pull requests

Target `main`, keep one logical change per pull request, and describe what changed and why.
