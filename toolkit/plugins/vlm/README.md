# Single-turn chat with `cosmos vlm`

From a Cosmos source checkout with the toolkit environment active, install the
plugin with `cosmos plugin install --name vlm`. Set `COSMOS_VLM_ENDPOINT` to the
full chat completions URL and `COSMOS_VLM_MODEL` to the served model ID. Set
`COSMOS_VLM_API_KEY` in the environment if the endpoint requires a bearer token.

Run the same question against both forms of a short Newton's cradle clip from
the repository root. The backend must support video inputs and be able to
retrieve the HTTPS URL.

```bash
clip=assets/demos/mp4/physics_newton_cradle.mp4
revision=0eab578a8935e26aa41c2b7dc9f5ab00f790a037
question="Which balls move first, and what happens after the first collision?"
cosmos vlm --video "$clip" --prompt "$question"
cosmos vlm --video "https://raw.githubusercontent.com/NVIDIA/cosmos/$revision/$clip" --prompt "$question"
```

A local video is sent as a data URL. An HTTP(S) reference is passed to the
endpoint as supplied. Use `--prompt` alone for text, or add `--image` with a
local file or URL. Supply OpenAI-style function definitions through `--tools`
and prior chat messages through `--messages` (both JSON arrays). The caller
receives any model-requested `tool_calls` and decides which to execute.

Other registered tools can use the same client inside their `execute` method.
A captioning tool can supply its own prompt for its `video` input.

```python
reply = await ctx.vlm.chat(video=inputs.video, prompt="Describe the motion.")
return self.Output(caption=reply.answer)
```

`ctx.vlm` loads the enabled VLM plugin and its settings on first use in each
invocation. The direct `cosmos vlm` command also accepts per-call CLI overrides.

`--fps 4` requests four frames per second. The default OpenAI-compatible
mode uses the video block extension. For vLLM or Cosmos Reason NIM, use
`--backend vllm` or `--backend cosmos_reason_nim` to send the rate in
`media_io_kwargs.video.fps`. Backend support depends on the deployment.
The output records the requested rate separately
as `requested_fps`. Token counts come from chat response usage and the finish
reason comes from the selected choice. Optional frame counts, FPS and timestamp
observations are read from the response's `effective` object when present.
Missing observations are null and listed in `effective.not_reported`.

To select frames on the client, install the toolkit's `video` extra and add
`--sample-locally --fps 4` with a local video. The plugin sends timestamped
JPEGs and records the source indices and times in `effective.sent_frame_indices`
and `effective.sent_timestamps`. Backend sampling fields still describe only
what the server confirms. Local media primitives are available from
`cosmos_toolkit.video_processing`; clipping and chunking also require FFmpeg
with H.264 encoding on PATH.
