# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Discovery stays offline, incremental, compatible and usable outside the checkout."""

import json
from pathlib import Path

import pytest

from cosmos_toolkit import Action, Empty, Resource, Tool, ToolkitError, tool_discovery
from cosmos_toolkit import discovery as plugins
from cosmos_toolkit.generate import GENERATE_TOOL
from cosmos_toolkit.runtime import Runtime


def result(invoke, *args):
    response = invoke(*args)
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)["result"]


def test_index_is_metadata_only_and_needs_no_runtime(invoke, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Discovery must not resolve settings, read assets or create a job")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    monkeypatch.setattr(tool_discovery, "files", forbidden)
    index = result(invoke, "generate", "discover", "--action", "text2image")
    assert index["available"]
    ids = {entry["id"] for entry in index["resources"]}
    assert "text2image.robot-draping" in ids
    assert "image2video.car-driving" not in ids
    assert all("content" not in entry for entry in index["resources"])
    assert not (tmp_path / "home").exists()


def test_retrieve_example_does_not_expand_related_content(invoke):
    selected = result(invoke, "generate", "discover", "--id", "image2video.car-driving")
    resource = selected["resource"]
    assert resource["content"]["subjects"]
    assert resource["kind"] == "example"
    assert "image.car-driving" in {entry["id"] for entry in resource["related"]}
    assert all("content" not in entry for entry in resource["related"])
    assert resource["notes"]


def test_export_bundle_and_build_valid_action_input(invoke, tmp_path, monkeypatch):
    # Neither resource loading nor generated instructions may depend on the caller's cwd.
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "example"
    selected = result(
        invoke,
        "generate",
        "discover",
        "--id",
        "image2video.car-driving",
        "--output-dir",
        str(directory),
    )["resource"]
    paths = {entry["id"]: Path(entry["path"]) for entry in selected["files"]}
    assert paths["image.car-driving"].read_bytes().startswith(b"\xff\xd8\xff")
    scene = json.loads(paths["image2video.car-driving"].read_text())
    negative = json.loads(paths["video.negative"].read_text())
    parsed = GENERATE_TOOL.actions["image2video"].Input.model_validate(
        {
            "image": str(paths["image.car-driving"]),
            "prompt": json.dumps(scene, separators=(",", ":")),
            "negative_prompt": json.dumps(negative, separators=(",", ":")),
        }
    )
    assert isinstance(parsed.prompt, str)
    assert "prompt-authoring" in paths
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    response = invoke(
        "generate", "discover", "--id", "image2video.car-driving", "--output-dir", str(directory)
    )
    assert response.exit_code == 2
    assert before == {path.name: path.read_bytes() for path in directory.iterdir()}


def test_binary_resources_are_not_rendered_inline(invoke):
    resource = result(invoke, "generate", "discover", "--id", "image.car-driving")["resource"]
    assert resource["media_type"] == "image/jpeg"
    assert "content" not in resource
    assert "--output-dir" in resource["message"]


@pytest.mark.parametrize("tool", ["vlm", "plugin", "echo"])
def test_tools_without_assets_have_successful_empty_discovery(disk, invoke, tool):
    index = result(invoke, tool, "discover")
    assert index["available"] is False
    assert index["resources"] == []
    assert "No extra" in index["message"]


def test_external_plugin_can_declare_inline_and_packaged_resources(disk, invoke):
    module = disk / "__init__.py"
    module.write_text(
        module.read_text().replace(
            "from cosmos_toolkit import Empty, Tool",
            "from cosmos_toolkit import Empty, Resource, Tool",
        )
        + """
Echo.resources = {
    "guide": Resource(summary="Echo usage", content="Repeat the user's text."),
    "sample": Resource(
        summary="Sample input", kind="example", package="unit_echo",
        path="sample.json", media_type="application/json", related=("guide",),
    ),
}
"""
    )
    (disk / "sample.json").write_text('{"text": "hello"}')
    selected = result(invoke, "echo", "discover", "--id", "sample")["resource"]
    assert selected["content"] == {"text": "hello"}
    assert result(invoke, "echo", "run", "--text", "discover") == {"text": "discover"}


@pytest.mark.parametrize(
    ("args", "exit_code", "code"),
    [
        (("--action", "unknown"), 5, "not_found"),
        (("--id", "unknown"), 5, "not_found"),
        (("--action", "text2image", "--id", "image.car-driving"), 5, "not_found"),
        (("--output-dir", "example"), 2, "invalid_input"),
        (("--prompt", "not-an-inference"), 2, "invalid_input"),
    ],
)
def test_invalid_selection_is_structured_and_never_dispatches(invoke, args, exit_code, code):
    response = invoke("generate", "discover", *args)
    assert response.exit_code == exit_code
    body = json.loads(response.stdout)
    assert body["error"]["code"] == code
    assert "job" not in body


@pytest.mark.parametrize(
    "args",
    [
        ("vlm", "discover", "--human"),
        ("vlm", "--human", "discover"),
        ("--human", "vlm", "discover"),
        ("plugin", "discover", "--human"),
    ],
)
def test_human_output_works_for_single_and_multi_action_tools(invoke, args):
    response = invoke(*args)
    assert response.exit_code == 0, response.output
    assert "No extra" in response.output
    assert '"ok"' not in response.output


@pytest.mark.parametrize(
    "args",
    [
        ("vlm", "infer", "--help"),
        ("generate", "--help"),
        ("generate", "text2image", "--help"),
        ("vlm", "discover", "--help"),
    ],
)
def test_help_advertises_discovery(invoke, args):
    response = invoke(*args)
    assert response.exit_code == 0, response.output
    assert "discover" in response.output


def test_discover_is_reserved_but_not_an_inference_action(invoke):
    async def run(ctx, inputs, settings):
        return Empty()

    class Conflicting(Tool):
        name = "conflict"
        summary = "Invalid action"
        actions = {"discover": Action(Empty, Empty, run)}

    with pytest.raises(ToolkitError, match="reserved"):
        plugins.validate(Conflicting(), "conflict")
    schema = result(invoke, "plugin", "schema", "--tool", "generate")
    assert "discover" not in schema["actions"]


def test_all_generate_resources_load_and_references_resolve():
    for resource_id, resource in GENERATE_TOOL.resources.items():
        assert set(resource.actions) <= GENERATE_TOOL.actions.keys()
        selected = tool_discovery.discover_resources(GENERATE_TOOL, resource_id=resource_id)
        assert selected["available"]
        if resource.media_type.startswith("text/") or resource.media_type == "application/json":
            assert selected["resource"]["content"]


def test_export_handles_related_cycles_and_refuses_unsafe_paths(tmp_path):
    class Example(Tool):
        name = "example"
        resources = {
            "first": Resource(summary="First", content="one", related=("second",)),
            "second": Resource(summary="Second", content="two", related=("first",)),
        }

    selected = tool_discovery.discover_resources(
        Example(), resource_id="first", output_dir=tmp_path / "bundle"
    )
    assert len(selected["resource"]["files"]) == 2
    Example.resources = {
        "unsafe": Resource(summary="Unsafe", package="cosmos_toolkit", path="../contracts.py")
    }
    with pytest.raises(ToolkitError, match="path"):
        tool_discovery.discover_resources(
            Example(), resource_id="unsafe", output_dir=tmp_path / "unsafe"
        )
    assert not (tmp_path / "unsafe").exists()
