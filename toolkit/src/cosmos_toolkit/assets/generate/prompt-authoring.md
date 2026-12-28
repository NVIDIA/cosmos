<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Turn a scene into a Generate prompt

Use a plain-language prompt or adapt a structured scene to your task. Replace
template placeholders and drop fields that do not describe the scene.

The `prompt` field takes a string. For a JSON scene, serialize the scene first,
then serialize the CLI input object for `--json`.

```python
import json
import subprocess

result = subprocess.run(
    ["cosmos", "generate", "guide", "--id", "text2image.robot-draping"],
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

For an exported bundle, use the returned file paths to read the scene and any
optional video negative prompt. Serialize them the same way into `prompt` and
`negative_prompt`. For image-to-video, pass the reference image path as `image`.
