# Cosmos toolkit development

This subtree contains the standalone Python plugin core requested for this monorepo.
Keep its package, tests, example plugins, catalog and usage guide here.
First-party optional plugins live under `toolkit/plugins/` as independently installable packages.

- CLI: `cosmos`; Python package: `cosmos_toolkit`; distribution: `cosmos-toolkit`.
- Built-in management and external tools use the same `Tool`/`Action` contract and dispatcher.
- Keep clients for built-in model commands in the core package. Put model deployment and workflows in plugins or Cosmos Framework.
- Discovery and catalog browsing must not import external plugin code.
- Keep management available beside broken external imports and tool-specific settings.
- Regenerate `catalog.json` after manifest changes; see `README.md`.
- Use temporary `COSMOS_HOME` directories for tests and lifecycle checks.
- Run the lint, formatting, tests and packaging commands in `README.md` before reporting completion.
- Source files use NVIDIA copyright and `SPDX-License-Identifier: OpenMDW-1.1`.
- The core VLM client backs `cosmos vlm` and `ctx.vlm.chat` for registered tools.
- Durable calls, metadata-only tracing and CLI harness onboarding extend the shared dispatcher.
