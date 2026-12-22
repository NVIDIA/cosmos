# Evaluate Cosmos inference skills

Opening or updating a PR leaves the GPU workflow idle. To validate skill entry points and list executable cases from `skills/<name>/eval/eval.config`, run the local CPU check. The Action and Simulation routers delegate to their specialist skills. Each specialist has its own eval config. To run the same check locally, use Python 3.10+ from the repository root.

```bash
python3 .github/scripts/skill_eval.py check
python3 .github/scripts/skill_eval.py check --base origin/main
```

The second command checks the committed changes relative to the merge base. The first includes uncommitted files. The adapter fetches one SHA-256-verified matrix driver from a pinned public Cosmos Framework commit. For offline use, set `COSMOS_EVAL_ENGINE` to that exact file. The adapter points the driver at `skills/` and prefixes new dashboard groups with `cosmos-pr`.

### Check the pinned Framework on CPU

The `Check inference skills` workflow runs on changes to skills and their validation scripts.
It checks the full skill matrix, runs the offline tests and checks the documented
imports, links and Bimanual receipt against the shared Framework pin. To reproduce
these checks locally with a clean Framework checkout at that revision, run

```bash
python -m unittest discover -s .github/scripts -p '*_test.py'
python .github/scripts/bump_framework_rev.py --check --framework-repo "$FRAMEWORK_DIR"
python .github/scripts/check_framework_skills.py --framework-repo "$FRAMEWORK_DIR"
```

Before updating the pin, use the candidate checkout's configured Python environment
to load every referenced symbol and check CLI startup. Use a shallow path such as
`/app/repo` to catch setup assumptions about parent directories.

```bash
CUDA_VISIBLE_DEVICES='' python .github/scripts/check_framework_skills.py --framework-repo "$FRAMEWORK_DIR" --runtime
(cd "$FRAMEWORK_DIR" && CUDA_VISIBLE_DEVICES='' python -m cosmos_framework.scripts.inference --help)
```

## Run a reviewed PR on GPU

Review the latest changes on the PR, then comment with the same command used in Cosmos Framework. The bare command evaluates the touched skills and reuses eligible results. To force a fresh run of one case, include its skill, backend, and case ID.

```text
/run-skill-eval
/run-skill-eval force cells=cosmos3-inference-reasoning/opencode/tensorrt-llm-nano-image-caption
```

The driver accepts `smoke-only`, `with-smoke`, `force`, `rerun-failed`, `cells=<pattern>,<pattern>`, and `group=<id>`. Patterns match `backend/case` or `skill/backend/case` and support wildcards. For example, `cells=cosmos3-inference-reasoning/*/*` selects every changed Reasoning case. The smoke canary has two small file-writing tasks and runs first when requested.

You can also apply a trigger label (`run-skill-eval`, `run-skill-eval-smoke`, `run-skill-eval-failed`, or `run-skill-eval-force`) or use **Actions → skill-eval → Run workflow** on the default branch with a PR number, scope, and optional arguments.

The workflow must be merged to the default branch. A GitHub-hosted gate verifies that the requester has write, maintain, or admin access, then pins the current head of the open, same-repository PR. The GPU jobs use the control code from the default branch and the skill content from that pinned commit.

Use the GitHub Actions link in the PR matrix comment to follow progress. The comment shows per-case status, group IDs and report IDs. If you have dashboard access, look up those IDs there to read the reports. The Actions run retains the plan and per-cell result files.

The local `check` command reports the number of cases per skill and the matrix size across agent backends before filtering or cache reuse.

## Runner setup

Only planning and evaluation use self-hosted runners. Register healthy GPU workers directly with `NVIDIA/cosmos` using `--no-default-labels --labels cosmos-skill-eval`. Planning and single-GPU cases use this label. Add `cosmos-skill-eval-4gpu` to the four-GPU host. Multi-GPU cases require both labels. Check availability in [repository runner settings](https://github.com/NVIDIA/cosmos/settings/actions/runners).

The announcement and final report run on GitHub-hosted `ubuntu-latest` runners.

These labels route jobs within this repository. Another Cosmos workflow that explicitly requests the same label can use these machines. Review workflow changes and fork-run approvals with that access in mind.

Set `COSMOS_SKILL_EVAL_IMAGE` as a repository variable. If the image changes after planning, start a new run. Retrying a GPU job with a different image will stop before launch. Set `COSMOS_SKILL_EVAL_DASHBOARD` and `COSMOS_SKILL_EVAL_NVIDIA_API_KEY` (or `NVIDIA_API_KEY`) as repository secrets.

Use the same deployed evaluator/launcher pair as Framework, with the Docker launcher installed at `~/cosmos-skill-eval-src/scripts/cosmos-skill-eval`, and a runner able to reach the image registry, model service, dashboard and artifact store. Any publisher credentials and model access tokens belong to the existing runner service. Only one cell should use a given runner's shared task directory at a time.

The evaluator mounts the full candidate checkout read-only at the config's `/opt/cosmos-src`, which the task copies into `/app/cosmos`. These configs measure execution. The adapter rejects `lift.enabled: true` because the current launcher can reuse that same checkout and task directory for the baseline. Enabling paired lift requires a separate baseline snapshot without the canonical skills, their discovery aliases or recoverable skill history, and fresh task state per arm.

For a native local dry plan on a committed branch, set `COSMOS_SKILL_EVAL_DASHBOARD` and `COSMOS_SKILL_EVAL_IMAGE` to your deployment values. This reads the dashboard cache and makes no GitHub writes.

```bash
BASE_SHA=$(git rev-parse origin/main) python3 .github/scripts/skill_eval.py run \
  --checkout . --no-github --dry-run
```

### First migration PR

Before this workflow reaches the default branch, a maintainer can run a single case on a configured GPU host using the same evaluator container. Check out the reviewed PR commit, set the approved SHA and fully qualified image, then run the installed launcher. This example writes the report to a new local directory and skips dashboard publication.

```bash
: "${APPROVED_SHA:?Set the reviewed 40-character SHA}"
: "${COSMOS_SKILL_EVAL_IMAGE:?Set the evaluator image for this pilot}"
src="$(git rev-parse --show-toplevel)"
test "$(git -C "$src" rev-parse HEAD)" = "$APPROVED_SHA" || exit 1
out="$(mktemp -d "$HOME/cosmos-pilot.XXXXXXXX")"
"$HOME/cosmos-skill-eval-src/scripts/cosmos-skill-eval" \
  --env-file "$HOME/cosmos-skill-eval.env" --image "$COSMOS_SKILL_EVAL_IMAGE" \
  --skill-src "$src" --output-dir "$out" -e "COSMOS_EVAL_SRC_HOST=$src" \
  eval /workspace/skill-source/skills/cosmos3-inference-transfer \
  --backend claude --case diffusers-nano-edge-transfer --no-publish
```

After the workflow lands, use the maintainer-triggered PR flow above.
