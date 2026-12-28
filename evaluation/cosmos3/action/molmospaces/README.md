# Cosmos3-Nano-Policy on MolmoSpaces MS-v1

This recipe connects the Cosmos3 DROID policy server to the MolmoSpaces MuJoCo
evaluator. The adapter duplicates `exo_camera_1` into both exterior tiles,
preserves the 66 ms control step and 32-action horizon, and uses the frozen
MS-v1 episode descriptions. The [replay patch](molmospaces-replay.patch) ports
the Open/Close joint initialization and per-house batch slicing fixes to the
pinned MolmoSpaces checkout. The patch modifies Apache-2.0-licensed MolmoSpaces
code.

## Changes to the MolmoSpaces evaluator

The patch changes two files in pinned public MolmoSpaces:

| File | Change |
| --- | --- |
| `evaluation/json_eval_runner.py` | Slice each house's ordered JSON episodes into disjoint, balanced, contiguous batches using `_batch_X_of_Y`. Previously every batch loaded the entire house's episode list. Empty batches return no episodes. |
| `tasks/json_eval_task_sampler.py` | Remove the check that requires at least one joint to have a grasp file before initializing an articulated object. Replay uses the episode JSON's existing `joint_name` to select the joint. |
| `tasks/json_eval_task_sampler.py` | Accept `joint_start_position` as either a scalar or a list; for a list, use its first element. Previously initialization always indexed `[0]`, which fails for scalar values. |

The benchmark episode JSON, target objects, goals and success criteria are
unchanged. Camera preprocessing and action conversion live in this recipe's
policy adapter, separately from these evaluator changes.

## Start the policy server

Follow the [Cosmos Framework policy server guide](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_server.md)
for setup. The Open-v1 verification used Framework revision
`5e7344e2eb583d965bcb8d58acdf3489c12c4819` and the following pinned public
Cosmos Action 3 DROID checkpoint and inference settings:

```sh
python -m cosmos_framework.scripts.action_policy_server_robolab \
  --checkpoint-path nvidia/Cosmos3-Nano-Policy-DROID \
  --hf-revision c119c87dc4cca33ddb6b904db93c1348d51db31f \
  --host 0.0.0.0 --port 8000 \
  --resolution 480 --conditioning-fps 15 --action-chunk-size 32 \
  --history-length 1 --image-height 540 --image-width 640 \
  --action-space joint_pos --guidance 3.0 --num-steps 4 --shift 5.0 --seed 0
```

These settings use state conditioning and UniPC sampling. The server seed
advances per request; concurrent request ordering can change task outcomes.

## Run the simulator

From the root of your Cosmos checkout, use a separate Python 3.11 environment
on a Linux GPU host and run the setup below. This clones the simulator dependency,
MolmoSpaces, and applies this recipe's replay fixes to it. See the MolmoSpaces
[installation guide](https://github.com/allenai/molmospaces/tree/735138876887eb64650742631b8dda841dd264bf#installation)
for system dependencies and asset access.

```sh
export COSMOS_RECIPE="$(pwd)/evaluation/cosmos3/action/molmospaces"
git clone https://github.com/allenai/molmospaces.git
cd molmospaces
git checkout --detach 735138876887eb64650742631b8dda841dd264bf
git apply --check "$COSMOS_RECIPE/molmospaces-replay.patch"
git apply "$COSMOS_RECIPE/molmospaces-replay.patch"
python -m pip install -e . \
  'mujoco-warp==3.5.0' 'mujoco-mjx==3.5.0' \
  bin/wheels/mujoco-3.7.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
python -m molmo_spaces.molmo_spaces_constants
```

Use the `20260408` release of `molmospaces-bench-v1`. Under that release,
set `BENCHMARK_DIR` to the directory containing the split's `benchmark.json`:

- Open · `ithor/FrankaOpenDataGenConfig/FrankaOpenDataGenConfig_20260123_json_benchmark`
- Close · `ithor/FrankaCloseDataGenConfig/FrankaCloseDataGenConfig_20260123_json_benchmark`
- Pick · `procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231`
- Pick and Place · `procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark`

The example command runs five episodes. Omit `--max_episodes 5` to run the full
split. The endpoint URL can point to a server hosted on a different machine.
For comparisons, preserve the selected episode JSON, worker count, resolved
initialization seeds, checkpoint revision, server arguments and package versions
alongside the results. Task seeds default to the episode index within each
house batch when the JSON does not specify one; changing the partition can
therefore change initialization seeds.

```sh
PYTHONPATH="$COSMOS_RECIPE${PYTHONPATH:+:$PYTHONPATH}" \
  COSMOS3_POLICY_URL=ws://127.0.0.1:8000 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  python -m molmo_spaces.evaluation.eval_main cosmos3_eval:Cosmos3PolicyEvalConfig \
    --benchmark_dir "$BENCHMARK_DIR" --num_workers 1 --max_episodes 5 \
    --no_wandb --output_dir ./cosmos3-ms-v1-smoke
```

The historical leaderboard entry recorded 320/1,000 for Open, 724/915 for
Close, 655/1,000 for Pick, and 352/1,000 for Pick and Place. A subset comparison
needs the historical results for the same episode IDs and the same checkpoint
and server settings. See [the leaderboard](https://molmospaces.allen.ai/leaderboard).
