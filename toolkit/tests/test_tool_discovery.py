# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Discovery stays offline, incremental, compatible and usable outside the checkout."""

import json
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from cosmos_toolkit import Action, Empty, Resource, Tool, ToolkitError, tool_discovery
from cosmos_toolkit import discovery as plugins
from cosmos_toolkit.builtins import builtin_tools
from cosmos_toolkit.runtime import Config, Runtime

GENERATE_TOOL = builtin_tools()["generate"]


def result(invoke, *args):
    response = invoke(*args)
    assert response.exit_code == 0, response.output
    return json.loads(response.stdout)["result"]


def add_guidance(package: Path, declaration: str) -> None:
    with (package / plugins.MANIFEST).open("a", encoding="utf-8") as manifest:
        manifest.write(declaration)


def test_index_is_metadata_only_and_needs_no_runtime(invoke, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Discovery must not resolve settings, read assets or create a job")

    monkeypatch.setattr(Runtime, "settings", forbidden)
    monkeypatch.setattr(Runtime, "jobstore", property(forbidden))
    monkeypatch.setattr(tool_discovery, "files", forbidden)
    index = result(invoke, "generate", "guide", "--action", "text2image")
    assert index["available"]
    ids = {entry["id"] for entry in index["resources"]}
    assert "text2image.robot-draping" in ids
    assert "image2video.car-driving" not in ids
    assert all("content" not in entry for entry in index["resources"])
    assert not (tmp_path / "home").exists()


def test_retrieve_example_does_not_expand_related_content(invoke):
    selected = result(invoke, "generate", "guide", "--id", "image2video.car-driving")
    resource = selected["resource"]
    assert resource["content"]["subjects"]
    assert resource["kind"] == "example"
    assert "image.car-driving" in {entry["id"] for entry in resource["related"]}
    assert all("content" not in entry for entry in resource["related"])
    assert resource["notes"]


def test_prompt_authoring_example_builds_a_text2image_request(invoke, monkeypatch):
    guide = result(invoke, "generate", "guide", "--id", "prompt-authoring")["resource"]["content"]
    example = guide.split("```python\n", 1)[1].split("\n```", 1)[0]

    def run_discovery(argv, *, check, capture_output, text):
        assert argv[:3] == ["cosmos", "generate", "guide"]
        response = invoke(*argv[1:])
        assert response.exit_code == 0, response.output
        return subprocess.CompletedProcess(argv, response.exit_code, response.stdout)

    monkeypatch.setattr(subprocess, "run", run_discovery)
    variables = {}
    exec(compile(example, "prompt-authoring.md", "exec"), variables)
    argv = variables["argv"]
    assert argv[:4] == ["cosmos", "generate", "text2image", "--json"]
    inputs = GENERATE_TOOL.actions["text2image"].Input.model_validate_json(argv[4])
    assert json.loads(inputs.prompt) == variables["scene"]


@pytest.mark.parametrize(
    ("example", "reference_filename"),
    [("car-driving", "car_driving.jpg"), ("humanoid-robot", "humanoid_robot.jpg")],
)
def test_export_bundle_and_build_valid_action_input(
    invoke, tmp_path, monkeypatch, example, reference_filename
):
    # Neither resource loading nor generated instructions may depend on the caller's cwd.
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "example"
    example_id = f"image2video.{example}"
    image_id = f"image.{example}"
    reference_dir = (
        Path(__file__).resolve().parents[2]
        / "skills/cosmos3-inference-generate-media/assets/images/image2video"
    )
    selected = result(
        invoke,
        "generate",
        "guide",
        "--id",
        example_id,
        "--output-dir",
        str(directory),
    )["resource"]
    paths = {entry["id"]: Path(entry["path"]) for entry in selected["files"]}
    assert paths[image_id].read_bytes() == (reference_dir / reference_filename).read_bytes()
    scene = json.loads(paths[example_id].read_text())
    if example == "humanoid-robot":
        subject = scene["subjects"][0]
        assert (subject["number_of_arms"], subject["number_of_legs"]) == (2, 2)
    negative = json.loads(paths["video.negative"].read_text())
    parsed = GENERATE_TOOL.actions["image2video"].Input.model_validate(
        {
            "image": str(paths[image_id]),
            "prompt": json.dumps(scene, separators=(",", ":")),
            "negative_prompt": json.dumps(negative, separators=(",", ":")),
        }
    )
    assert isinstance(parsed.prompt, str)
    assert "prompt-authoring" in paths
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    response = invoke("generate", "guide", "--id", example_id, "--output-dir", str(directory))
    assert response.exit_code == 2
    assert before == {path.name: path.read_bytes() for path in directory.iterdir()}


def test_binary_resources_are_not_rendered_inline(invoke):
    resource = result(invoke, "generate", "guide", "--id", "image.car-driving")["resource"]
    assert resource["media_type"] == "image/jpeg"
    assert "content" not in resource
    assert "--output-dir" in resource["message"]


@pytest.mark.parametrize("tool", ["vlm", "plugin", "echo"])
def test_tools_without_assets_have_successful_empty_discovery(disk, invoke, tool):
    index = result(invoke, tool, "guide")
    assert index["available"] is False
    assert index["resources"] == []
    assert "No extra" in index["message"]


def test_external_plugin_can_declare_inline_and_packaged_resources(disk, invoke):
    add_guidance(
        disk,
        """
[guidance.echo.resources.guide]
summary = "Echo usage"
content = "Repeat the user's text."

[guidance.echo.resources.sample]
summary = "Sample input"
kind = "example"
path = "sample.json"
media_type = "application/json"
related = ["guide"]
""",
    )
    (disk / "sample.json").write_text('{"text": "hello"}')
    selected = result(invoke, "echo", "guide", "--id", "sample")["resource"]
    assert selected["content"] == {"text": "hello"}
    assert result(invoke, "echo", "--text", "guide") == {"text": "guide"}


@pytest.mark.parametrize("installed", [False, True], ids=["local", "installed"])
def test_external_guidance_works_with_broken_import_and_config(
    disk, invoke, monkeypatch, runtime, tmp_path, installed
):
    add_guidance(
        disk,
        """
[guidance.echo]
actions = ["read", "write"]

[guidance.echo.resources.sample]
summary = "Sample input"
actions = ["read"]
path = "sample.json"
media_type = "application/json"
""",
    )
    payload = b'{ "text": "hello" }\n'
    (disk / "sample.json").write_bytes(payload)
    (disk / "__init__.py").write_text('raise RuntimeError("Plugin import should never run")\n')
    if installed:
        site = tmp_path / "site-packages"
        shutil.copytree(disk, site / disk.name)
        info = site / "sample_echo-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Name: sample-echo\nVersion: 1.0\n")
        (info / "entry_points.txt").write_text("[cosmos.plugins]\nsample = unit_echo\n")
        (info / "RECORD").write_text("unit_echo/cosmos-plugin.toml,,\nunit_echo/sample.json,,\n")
        distribution = next(metadata.distributions(path=[str(site)]))
        monkeypatch.setattr(
            plugins.metadata,
            "entry_points",
            lambda *, group: [entry for entry in distribution.entry_points if entry.group == group],
        )
        monkeypatch.delenv("COSMOS_PLUGIN_PATH")

    runtime.home.mkdir()
    runtime.config_path.write_text("[invalid", encoding="utf-8")
    read = result(invoke, "echo", "guide", "--action", "read")
    assert [entry["id"] for entry in read["resources"]] == ["sample"]
    assert result(invoke, "echo", "guide", "--action", "write")["resources"] == []
    assert result(invoke, "echo", "guide", "--id", "sample")["resource"]["content"] == {
        "text": "hello"
    }
    human = invoke("echo", "--human", "guide")
    assert human.exit_code == 0 and "Sample input" in human.output
    directory = tmp_path / "bundle"
    result(invoke, "echo", "guide", "--id", "sample", "--output-dir", str(directory))
    assert (directory / "sample.json").read_bytes() == payload
    assert not (runtime.home / "jobs.sqlite3").exists()


def test_external_deployment_uses_only_declared_identity_fields(disk, invoke, runtime):
    add_guidance(
        disk,
        """
[guidance.echo]
actions = ["read"]
identity_fields = ["backend"]

[guidance.echo.resources.profile]
kind = "profile"
summary = "Example deployment"
content = "Example"
applicability = {backends = ["example"], models = ["model-a"]}
""",
    )
    (disk / "__init__.py").write_text('raise RuntimeError("Plugin import should never run")\n')
    runtime.save(
        Config(settings={"echo": {"actions": {"read": {"backend": "example", "model": "model-a"}}}})
    )
    guided = result(invoke, "echo", "guide", "--action", "read", "--deployment")
    [binding] = guided["model_backend"]["deployments"]
    assert binding["backend"] == "example" and binding["model"] is None
    assert binding["profile_match"]["status"] == "partial"
    assert binding["profile_match"]["candidates"][0]["missing"] == ["model"]


def test_external_deployment_infers_actions_from_resources_and_saved_bindings(
    disk, invoke, runtime, monkeypatch
):
    monkeypatch.delenv("COSMOS_ECHO_BACKEND", raising=False)
    add_guidance(
        disk,
        """
[guidance.echo]
identity_fields = ["backend"]

[guidance.echo.resources.read-profile]
kind = "profile"
summary = "Read deployment"
content = "Read"
actions = ["read", "inspect"]
applicability = {backends = ["example"]}
""",
    )
    (disk / "__init__.py").write_text('raise RuntimeError("Plugin import should never run")\n')
    runtime.save(
        Config(
            settings={
                "echo": {
                    "backend": "example",
                    "actions": {"read": {"backend": "example"}, "write": {"backend": "other"}},
                }
            }
        )
    )
    unfiltered = result(invoke, "echo", "guide", "--deployment")
    bindings = {
        binding["action"]: binding for binding in unfiltered["model_backend"]["deployments"]
    }
    filtered = result(invoke, "echo", "guide", "--deployment", "--action", "read")
    assert filtered["model_backend"]["deployments"] == [bindings["read"]]
    assert set(bindings) == {"read", "inspect", "write"}
    assert bindings["read"]["profile_match"]["ids"] == ["read-profile"]
    assert bindings["inspect"]["profile_match"]["ids"] == ["read-profile"]
    assert bindings["write"]["backend"] == "other"
    assert bindings["write"]["profile_match"]["status"] == "none"


@pytest.mark.parametrize(
    ("actions", "manifest_flag"),
    [(["foo", "bar"], ""), ({"read": {"model": "other"}}, "actions_is_setting = true")],
    ids=["list", "mapping"],
)
def test_external_deployment_preserves_plugin_owned_actions_setting(
    disk, invoke, runtime, monkeypatch, actions, manifest_flag
):
    monkeypatch.delenv("COSMOS_ECHO_MODEL", raising=False)
    add_guidance(
        disk,
        f"""
[guidance.echo]
identity_fields = ["model"]
{manifest_flag}

[guidance.echo.resources.shared-profile]
kind = "profile"
summary = "Shared deployment"
content = "Shared"
applicability = {{models = ["model-a"]}}
""",
    )
    (disk / "__init__.py").write_text('raise RuntimeError("Plugin import should never run")\n')
    runtime.save(Config(settings={"echo": {"model": "model-a", "actions": actions}}))
    guided = result(invoke, "echo", "guide", "--deployment")
    [binding] = guided["model_backend"]["deployments"]
    assert binding["action"] == ""
    assert binding["model"] == "model-a"
    assert binding["profile_match"]["ids"] == ["shared-profile"]


@pytest.mark.parametrize(
    ("media_type", "data", "message"),
    [
        ("application/json", b'{"value":', "contains invalid JSON"),
        ("application/json", b'{"value": NaN}', "contains invalid JSON"),
        ("application/json", b'{"value": Infinity}', "contains invalid JSON"),
        ("application/json", b'{"value": -Infinity}', "contains invalid JSON"),
        ("application/json", b'{"value": 1e400}', "contains invalid JSON"),
        ("text/markdown", b"hello\xff", "has invalid UTF-8"),
    ],
)
def test_malformed_resource_names_the_resource_and_prevents_export(
    disk, invoke, tmp_path, media_type, data, message
):
    add_guidance(
        disk,
        f"""
[guidance.echo.resources.guide]
summary = "Echo usage"
content = "How to use Echo"
related = ["sample"]

[guidance.echo.resources.sample]
summary = "Example input"
path = "sample.data"
media_type = "{media_type}"
""",
    )
    (disk / "sample.data").write_bytes(data)
    assert result(invoke, "echo", "guide")["available"]
    directory = tmp_path / "bundle"
    for args in (("--id", "sample"), ("--id", "guide", "--output-dir", str(directory))):
        response = invoke("echo", "guide", *args)
        assert response.exit_code == 3, response.output
        assert json.loads(response.stdout)["error"] == {
            "code": "plugin_contract",
            "message": f"Resource 'sample' {message}",
        }
    assert not directory.exists()


def test_export_rejects_filename_collisions_before_creating_directory(disk, invoke, tmp_path):
    add_guidance(
        disk,
        """
[guidance.echo.resources.sample]
summary = "Echo usage"
content = "How to use Echo"
related = ["sample.md"]

[guidance.echo.resources."sample.md"]
summary = "A second example"
path = "sample_data"
""",
    )
    (disk / "sample_data").write_text("Second sample")
    directory = tmp_path / "bundle"
    response = invoke("echo", "guide", "--id", "sample", "--output-dir", str(directory))
    assert response.exit_code == 3, response.output
    assert json.loads(response.stdout)["error"] == {
        "code": "plugin_contract",
        "message": "Resources 'sample' and 'sample.md' share export filename 'sample.md'",
    }
    assert not directory.exists()


def test_external_guidance_cannot_read_outside_the_manifest_directory(disk, invoke, tmp_path):
    add_guidance(
        disk,
        """
[guidance.echo.resources.sample]
summary = "Sample input"
path = "sample.md"
""",
    )
    outside = tmp_path / "outside.md"
    outside.write_text("Outside the plugin package")
    (disk / "sample.md").symlink_to(outside)
    response = invoke("echo", "guide", "--id", "sample")
    assert response.exit_code == 3, response.output
    assert json.loads(response.stdout)["error"] == {
        "code": "plugin_contract",
        "message": "Invalid path for resource 'sample'",
    }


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
    response = invoke("generate", "guide", *args)
    assert response.exit_code == exit_code
    body = json.loads(response.stdout)
    assert body["error"]["code"] == code
    assert "job" not in body


@pytest.mark.parametrize(
    "args",
    [
        ("vlm", "guide", "--human"),
        ("vlm", "--human", "guide"),
        ("--human", "vlm", "guide"),
        ("plugin", "guide", "--human"),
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
        ("vlm", "--help"),
        ("generate", "--help"),
        ("generate", "text2image", "--help"),
        ("vlm", "guide", "--help"),
    ],
)
def test_help_advertises_discovery(invoke, args):
    response = invoke(*args)
    assert response.exit_code == 0, response.output
    assert "guide" in response.output


def test_discover_is_reserved_but_not_an_inference_action(invoke):
    async def run(ctx, inputs, settings):
        return Empty()

    class Conflicting(Tool):
        name = "conflict"
        summary = "Invalid action"
        actions = {"guide": Action(Empty, Empty, run)}

    with pytest.raises(ToolkitError, match="reserved"):
        plugins.validate(Conflicting(), "conflict")
    schema = result(invoke, "plugin", "schema", "--tool", "generate")
    assert "guide" not in schema["actions"]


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
