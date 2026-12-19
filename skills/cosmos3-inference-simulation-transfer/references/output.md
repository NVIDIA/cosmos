# Generated output files

Each native inference request writes `sample_args.json`, `sample_outputs.json`
and its generated media. `sample_outputs.json` records the request status and
lists output files; a successful generation has `status: success`. The run's
`setup_args.json` records setup options.

By default, repeating a request regenerates the video and replaces matching
files. To continue an interrupted run, add `--resume` to the inference command
with the same inputs, settings, checkpoint and output directory. Framework
reuses successful samples only when their `sample_outputs.json` receipt
matches the run and all listed files exist and are nonempty. It retries
failed samples and missing outputs.

If the request changed or a legacy receipt lacks `resume_key`, regenerate
without `--resume`. Use a fresh directory for comparisons and scoring so older
outputs cannot enter the new evaluation. Timing runs always execute.

With the walkthrough's `transfer_output_size: model`, `vision.mp4` is the
generated RGB video:

| Example                 | Expected native RGB                 |
| ----------------------- | ----------------------------------- |
| `example2`              | 832 × 480, 121 frames at 30 FPS     |
| `example1` long rollout | 640 × 640, 597 frames at 30 FPS     |

`control_<modality>.mp4` is the conditioning video.

With `transfer_output_size: original`, `vision.mp4` is the source-size copy
and `vision_model.mp4` retains the native output. The saved `transfer_geometry`
metadata identifies source, model and delivery dimensions and any encoder
padding. Optional `vision_preview.mp4` is a more compressed copy at the same
canvas.

For comparisons, use model-native RGB and hold source intervals, modality,
caption, seed, preprocessing, sampler and history settings fixed. Keep the
selected checkpoint and native request metadata with each result.

## Score a native output

For the example2 depth walkthrough, prepare a time-aligned RGB target at
`<gt-dir>/example2_depth.mp4` with the same crop and resolution as the
prediction (832 × 480, 121 frames at 30 FPS).

The [pinned Framework vision scorer](https://github.com/NVIDIA/cosmos-framework/blob/de91a58ba61eaf70d8d6ea5889c4b1ca6cc42a84/docs/evaluation.md#scoring-pre-generated-videos)
expects numbered outputs. Copy the prediction to
`example2_depth/0/vision.mp4` under a fresh scoring root and pass that root
as `--predictions-dir`. With [Framework #493](https://github.com/NVIDIA/cosmos-framework/pull/493),
pass `$SIM_TRANSFER_OUTPUT/generated/depth` directly. It matches
`example2_depth/vision.mp4` to the same target. Keep the two layouts in
separate directories so each prediction is scored once.
