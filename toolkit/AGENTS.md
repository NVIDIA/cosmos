# Cosmos toolkit development

This subtree contains the standalone Python plugin core requested for this monorepo.
Keep its package, tests, example plugins, catalog and usage guide here.

- CLI: `cosmos`; Python package: `cosmos_toolkit`; distribution: `cosmos-toolkit`.
- The plugin manager and capability tools share the `Tool`/`Action` dispatcher.
- `setup` and `jobs` are reserved CLI-only operational commands; they bypass tool dispatch to avoid recursive installation/recovery jobs.
- Discovery and catalog browsing must not import external plugin code.
- Keep management available beside broken external imports and tool-specific settings.
- Regenerate `catalog.json` after manifest changes; see `README.md`.
- Use temporary `COSMOS_HOME` directories for tests and lifecycle checks.
- Run the lint, formatting, tests and packaging commands in `README.md` before reporting completion.
- Source files use NVIDIA copyright and `SPDX-License-Identifier: OpenMDW-1.1`.
- Keep model clients and model deployment in plugins or Cosmos Framework.
- Durable calls, optional metadata exporter hooks and CLI harness onboarding extend the shared dispatcher.
