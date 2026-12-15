<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Generate media: choose the next step

- `text2image`: a prompt produces an image; discover `text2image.guide`.
- `predict`: a prompt produces video, or an optional source video is continued;
  discover `video.guide`.
- `image2video`: an image and prompt produce video; discover `video.guide`.
- `transfer`: a source video controls a new scene; discover `transfer.guide`.
- `image-edit`: edit an image using a separate editing deployment; discover
  `image-edit.guide`.

Use `discover --action ACTION` to narrow the index, then `--id ID` to retrieve
only the selected guidance, template or example. For the request contract use
`cosmos plugin schema --tool generate --action ACTION`.

Optional `cosmos generate discover --action ACTION --deployment` resolves saved
deployment/configuration metadata offline, with no live requests. Inspect its
`model_backend` profile summaries and deployments/matching information, then
retrieve a matching `profile.*` ID with `--id`. Select `deployment-profiles` for
exact coverage, provenance and omissions. Profiles are opt-in static recipe
data, not automatically applied defaults or proof of compatibility. Ordinary
discovery without `--deployment` remains offline and requires no configuration.

Inspect `cosmos generate ACTION --check` before inference: it checks settings and
readiness, **not a proposed input object**. Configure an existing deployment with
`cosmos configure --endpoint URL`. Neither profile matching nor a successful
check proves that a model/backend will execute the requested inputs.

Examples are optional references. Adapt them to the user's task; do not copy
their scene, resolution or sampling parameters as universal defaults. The
resolution or duration embedded in a scene must not be ported to execution
settings; use an explicitly selected model/engine/adapter recipe instead. The
current toolkit has no explicit audio-generation control, so audio examples
from the comprehensive inference skill are intentionally not advertised here.

The prompt and image examples originate in the repository's
`skills/cosmos3-inference-generate-media/assets/`. This package bundles the
supported subset so discovery works from an installed wheel without that
checkout. Deployment and in-process inference recipes remain in the full skill
and Cosmos Framework; this interface describes the installed toolkit only.
