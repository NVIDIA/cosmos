# Measure adherence to a custom rig

Read this after [choosing custom-rig generation](input-preparation.md#choose-reference-rig-or-custom-rig-generation), to check whether the generated views match your camera calibration.

## Why looking at the views is not enough

Experiments with camera rigs Cosmos was not trained on showed two things:

- **Adherence to the requested rig can degrade before visual quality.** The views may look plausible and agree with each other across cameras, yet not match your calibration.
- **Camera placement and viewing direction mattered more than the lens.** A change of extrinsics lowered adherence more than a change of intrinsics.

A rig close to the reference rig was followed well. Use the [Camera Rig Explorer](../scripts/wsm/docs/camera-rig/guide.md) to see how close yours is, then measure.

## The measurement: cross-view Sampson error

When two cameras see the same scene point, its position in one view fixes a line in the other view on which it must lie. This is the [epipolar constraint](https://en.wikipedia.org/wiki/Epipolar_geometry), and the [fundamental matrix](https://en.wikipedia.org/wiki/Fundamental_matrix_%28computer_vision%29) `F` of the camera pair expresses it. The cross-view Sampson error (CSE) is approximately the distance, in pixels, of matched points in two generated views from their epipolar lines.

For each pair of cameras with overlapping views:

1. **Match keypoints.** In every frame, detect keypoints in both views and match them.
2. **Re-project them with one pinhole lens.** `F` assumes pinhole cameras, and the cameras of a rig can have different lenses. Re-project each keypoint as if its camera had an ideal pinhole lens: turn the keypoint into a ray with the camera's own lens model, scaled to the generated frame size, and project the ray with the pinhole lens. Only the lens changes, not the camera's position or direction. Use the same pinhole lens, with intrinsic matrix `K`, for every camera.
3. **Get `F`,** in two ways:
   - **From the requested rig:** `F = K⁻ᵀ [t]ₓ R K⁻¹`, where `R` and `t` take a point from the second camera's frame into the first's (`X₀ = R X₁ + t`), from your calibration, and `[t]ₓ` is the cross-product matrix of `t`. A match `x₀`, `x₁` then satisfies `x₀ᵀ F x₁ = 0`.
   - **Fitted to the matches:** estimate `F` from the matches of all frames with RANSAC.
4. **Score.** For each match, compute the Sampson distance to `F`, a first-order approximation of the squared geometric error, and take the square root. Take the mean over the matches of a frame, then over frames.

Each `F` gives one value per camera pair. The next section says how to read them.

The Cosmos Cookbook has a [partial implementation](https://github.com/nvidia-cosmos/cosmos-cookbook/tree/main/scripts/metrics/geometrical_consistency/sampson). Its script `run_cse_tse.py` scores only the fitted `F`, for the front camera against each cross camera, and reads the lens models from a bundled calibration. The library beside it, `mvbench/metrics/sampson.py`, also has the `F` from a calibration. For a custom rig, supply your own lens models and extrinsics in place of the bundled calibration, for both values.

## Read the two values together

- The error with `F` **from the requested rig** says whether the views match the rig you asked for.
- The error with the **fitted** `F` says whether the views agree with each other under some rigid geometry.
- When the first rises and the second does not, the views are consistent but are not those of your rig.

For a baseline, score a generation made with the reference rig, or recorded videos of your own rig, with the same pipeline. Check the number of matches per frame for every camera pair: a pair with few matches gives an unreliable value.

## Compare only metrics computed the same way

CSE depends on the whole pipeline and its settings: the keypoint extractor and matcher, the number of keypoints, the pinhole lens, the frame size, the camera pairs and the averaging. Compare values only when they were made with the same pipeline and settings.

## If adherence is not sufficient

[Post-train Transfer-Auto](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#fine-tune-transfer-auto) on paired recordings of your rig to improve adherence, and measure again with the same pipeline. For streaming generation, then [distill the adapted model into Sim-Auto](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#distill-sim-auto).
