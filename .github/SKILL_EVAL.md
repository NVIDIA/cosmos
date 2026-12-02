# Evaluate Cosmos inference skills

A pull request that changes `skills/` runs a CPU check on a GitHub-hosted runner. It validates skill entry points and lists executable cases from `skills/<name>/eval/eval.config`. The Action and Simulation routers delegate to their specialist skills. Each specialist has its own eval config. To run the same check locally, use Python 3.10+ from the repository root.

```bash
python3 .github/scripts/skill_eval.py check
python3 .github/scripts/skill_eval.py check --base origin/main
```

The second command checks the committed changes relative to the merge base. The first includes uncommitted files. The adapter fetches one SHA-256-verified matrix driver from a pinned public Cosmos Framework commit. For offline use, set `COSMOS_EVAL_ENGINE` to that exact file. The only layout change passed to the driver is the shipped skills directory, `skills/`.

## Run a reviewed PR on GPU

1. Review the skill instructions, executable helpers and eval config. Copy the full 40-character head SHA from the latest PR commit.
2. Comment `/run-skill-eval <full-head-sha>` on an open, same-repository PR. A maintainer can also choose **Actions → Inference skill evaluation → Run workflow**, select the default branch, and enter the PR number and SHA. The workflow must already exist on the default branch.
   For one pilot case, append a selector such as `cells=codex/framework-nano-image-caption` to the comment. In the Actions form use `codex/framework-nano-image-caption` in the optional cell field.
3. Follow the updatable matrix comment on that Cosmos PR for progress and links to the published reports. Each eligible case gets one job for each configured agent backend. With all twelve inference skills present, ten eval configs define 52 cases across four agent backends (208 jobs before cache reuse). The workflow also retains the plan and per-cell result JSON in the Actions run.

The gate verifies the requester's write permission and the exact reviewed commit on a GitHub-hosted runner. Privileged jobs use the workflow and adapter from the trusted default branch and mount the reviewed PR checkout for the task. A newer commit needs its own approval. Reports carry the triggering repository, commit and a `cosmos-pr<PR>-<sha7>` dashboard group.

## Runner setup

Use the same labels as the Framework evaluator. Plan/report jobs need `self-hosted, cosmos-skill-eval`; cells also require `h100`. Cases declaring more than one GPU additionally require the existing `cursor-serial` label. Grant the Cosmos repository access to the runner group and restrict its workflow access to `NVIDIA/cosmos/.github/workflows/skill-eval.yml@refs/heads/main`. Labels select machines; the runner group controls access.

Configure `COSMOS_SKILL_EVAL_IMAGE` and `COSMOS_SKILL_EVAL_DASHBOARD` as repository variables and `COSMOS_SKILL_EVAL_NVIDIA_API_KEY` (or `NVIDIA_API_KEY`) as a repository secret. Use the same deployed evaluator/launcher pair as Framework, with the Docker launcher installed at `~/cosmos-skill-eval-src/scripts/cosmos-skill-eval`, and a runner able to reach the image registry, model service, dashboard and artifact store. Any publisher credentials and model access tokens belong to the existing runner service. Only one cell should use a given runner's shared task directory at a time.

The evaluator mounts the full candidate checkout read-only at the config's `/opt/cosmos-src`, which the task copies into `/app/cosmos`. These configs measure execution. The adapter rejects `lift.enabled: true` because the current launcher can reuse that same checkout and task directory for the baseline. Enabling paired lift requires a separate baseline snapshot without the canonical skills, their discovery aliases or recoverable skill history, and fresh task state per arm.

For a native local dry plan on a committed branch, set `COSMOS_SKILL_EVAL_DASHBOARD` and `COSMOS_SKILL_EVAL_IMAGE` to your deployment values. This reads the dashboard cache and makes no GitHub writes.

```bash
BASE_SHA=$(git rev-parse origin/main) python3 .github/scripts/skill_eval.py run \
  --checkout . --no-github --dry-run
```

### First migration PR

The workflow can be introduced alongside the skills. Before it reaches the default branch, a maintainer who has reviewed the exact PR commit can run a single case on a configured GPU host. Use a fresh checkout of that commit, the same Docker launcher and dashboard as the CI runner, and set `COSMOS_SKILL_EVAL_IMAGE` to the fully qualified evaluator image selected for the pilot.

```bash
export GITHUB_REPOSITORY=NVIDIA/cosmos
: "${PR_NUMBER:?Set the PR number}" "${APPROVED_SHA:?Set the reviewed 40-character SHA}"
: "${COSMOS_SKILL_EVAL_IMAGE:?Set the pilot image}" "${COSMOS_SKILL_EVAL_DASHBOARD:?Set the dashboard}"
export PR_NUMBER
export HEAD_SHA="$(git rev-parse HEAD)"
test "$HEAD_SHA" = "$APPROVED_SHA" || exit 1
export BASE_SHA="$(git merge-base HEAD origin/main)"
python3 .github/scripts/skill_eval.py run --checkout . --no-github \
  --group "cosmos-pr${PR_NUMBER}-${HEAD_SHA:0:7}" \
  --trigger-args 'cells=codex/framework-nano-image-caption'
```

This runs the selected case and can publish its report to the configured dashboard. Add `--dry-run` to preview the selection without running the evaluator. The `--no-github` flag skips PR comments. After the workflow lands and the runner group grants this repository access, use the maintainer-triggered PR flow above.
