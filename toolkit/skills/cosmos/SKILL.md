---
name: cosmos
description: >-
  Use NVIDIA Cosmos for physical AI tasks such as image/video generation, visual
  reasoning, synthetic data, world simulation and robot action policies. Also use
  for finding Cosmos models and recipes, post-training, distillation, quantization,
  serving, evaluation and performance benchmarking.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Cosmos

Use the `cosmos` CLI through the harness's shell or process execution capability.
The executable must be available on `PATH`.

- Start with `cosmos --help` and `cosmos --describe` to discover available tools.
- Read `cosmos <tool> --help`, then the relevant subcommand's `--help` as needed.
  For named parameters and types as JSON Schema, use
  `cosmos plugin schema --tool <tool>`; add `--action <action>` for a named action.
- Run the selected tool directly: `cosmos <tool> [<action>] --json '<inputs>'`.
- Use `cosmos guide` for Cosmos guidance, then select only the topic needed for the
  task. If that tool is absent, explore `cosmos plugin --help` to find the guide
  plugin in the catalog and inspect its installation instructions.

Discover detailed usage as needed rather than loading every tool's schema or guide
topic up front. Follow the selected tool or recipe's instructions to execute the
task; available capabilities depend on the installed plugins.
