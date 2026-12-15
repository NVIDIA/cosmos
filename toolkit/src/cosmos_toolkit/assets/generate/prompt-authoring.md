<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Author a prompt, not a request payload

Plain-language prompts are accepted. Structured scene JSON is an optional way
to describe subjects, spatial relationships, lighting, framing and appearance.
For video, describe action progression, physical interaction and camera motion.
For image-to-video, keep the prompt consistent with the reference image.

The template fields are suggestions, not a required model schema. Replace
placeholders and remove irrelevant fields. Do not preserve a worked example's
specific subject or styling unless the user wants it.

The tool's `prompt` and `negative_prompt` inputs are strings. To use a JSON
scene, serialize the scene object into that string, then serialize the complete
tool input separately for `--json`. Never pass the scene object as the whole
CLI input or assign an object directly to `prompt`.

For example, after retrieving `text2image.robot-draping`:

```python
import json
import subprocess

result = subprocess.run(
    ["cosmos", "generate", "discover", "--id", "text2image.robot-draping"],
    check=True,
    capture_output=True,
    text=True,
)
scene = json.loads(result.stdout)["result"]["resource"]["content"]
# Adapt scene here to match the user's request.
inputs = {"prompt": json.dumps(scene, ensure_ascii=True, separators=(",", ":"))}
argv = ["cosmos", "generate", "text2image", "--json", json.dumps(inputs)]
# Execute argv only when the requested inference is authorized and configured.
```

For a selected example, `--output-dir NEW_DIRECTORY` exports its content and
related resources. Use the returned ID-to-path mapping to find prompt JSON,
negative prompt JSON and reference images. Read the exported JSON and perform
the same serialization; no implicit `@file` or `--prompt-file` syntax exists.

Use a reference image's exported path as the `image` input, not as part of the
prompt JSON. Set size, frame count and sampling controls through the action's
actual input schema. A scene's embedded resolution or duration description
does not configure the server. Negative prompts are optional video references,
not universal defaults; text-to-image has a separate input contract.

Do not port an example scene's embedded resolution or duration into execution
settings. For optional, explicitly qualified settings, use
`cosmos generate discover --action ACTION --deployment` to resolve saved
deployment/configuration metadata offline (no live requests), inspect the
`model_backend` profile summaries and deployments/matching details, and retrieve
one matching profile with `--id ID`. `deployment-profiles` documents coverage and
omissions. A profile's `recommended_inputs` is a toolkit input fragment, separate
from the scene object serialized into `prompt`; neither is the whole discovery
response. Profile matching is not proof of compatibility, and `--check` checks
settings/readiness, not the proposed input object. Ordinary resource discovery
still works offline without configuration or a deployment.
