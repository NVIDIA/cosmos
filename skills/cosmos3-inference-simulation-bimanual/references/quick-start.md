# Start the Bimanual workflow

1. For generation, use the [inference tutorial](../SKILL.md).
   It prepares the locked environment, selects and validates one manifest row,
   checks media access, generates video, and inspects the result.
2. For a fresh four-stage build, use the
   [post-training tutorial](https://github.com/NVIDIA/cosmos-framework/blob/2af37d506d47d9d8b6652ef174afffeda5cf316a/.agents/skills/cosmos3-post-train-simulation-bimanual/SKILL.md).
   It prepares Nano-to-DCP weights and a completed local bundle, launches the
   native Framework TOMLs, checks save/resume, and follows Stage 0 through
   Stage 3 handoffs.
3. For a failure, use the
   [troubleshooting guide](troubleshooting.md).
   It routes symptoms to diagnosis, the smallest supported recovery, and
   matched verification.
4. For held-out scoring, use the
   [evaluation guide](evaluation.md).
   Keep checkpoint identity, preprocessing, population, and generation recipe
   matched.

Shared action and timing invariants live in the [model contract](model-contract.md).
The [environment guide](../SKILL.md#prerequisites) covers conditional credential and
allocation details. The [prompt guide](prompt-guide.md) explains grounded
plain-text conditioning.
