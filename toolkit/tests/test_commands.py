# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import json

import pytest

from cosmos_toolkit import Tool, discovery
from cosmos_toolkit.builtins import builtin_tools
from cosmos_toolkit.dispatch import describe, execute
from cosmos_toolkit.management import PLUGIN_TOOL
from cosmos_toolkit.runtime import Config, PluginState


def body(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["result"]


def test_manager_is_an_ordinary_tool(runtime):
    assert isinstance(PLUGIN_TOOL, Tool)
    assert discovery.resolve(runtime, "plugin") is PLUGIN_TOOL
    schema = describe(PLUGIN_TOOL)
    assert schema["actions"]["search"]["input_schema"]["properties"]["query"]["type"] == "string"
    assert set(schema["actions"]) >= {"list", "search", "info", "install", "remove", "schema"}
    assert asyncio.run(execute(runtime, "plugin", "list")) == {"plugins": []}


def test_flags_and_json_share_results_for_external_and_builtin_tools(disk, invoke):
    assert body(invoke("echo", "execute", "--text", "hi", "--count", "2")) == {"text": "hihi"}
    assert body(invoke("echo", "execute", "--json", '{"text":"hi","count":2}')) == {"text": "hihi"}
    assert body(invoke("plugin", "list", "--json", "{}"))["plugins"][0]["name"] == "sample"
    assert body(invoke("plugin", "disable", "--json", '{"name":"sample"}')) == {
        "name": "sample",
        "enabled": False,
    }
    assert body(invoke("plugin", "enable", "--name", "sample"))["enabled"] is True


def test_plugin_invoke_is_unavailable(invoke):
    assert "invoke" not in body(invoke("plugin", "schema", "--tool", "plugin"))["actions"]
    assert "invoke" not in invoke("plugin", "--help").stdout
    response = invoke("plugin", "invoke", "--json", "{}")
    assert response.exit_code == 2
    assert json.loads(response.stdout)["error"]["code"] == "invalid_input"


@pytest.mark.parametrize(
    "arguments",
    [
        ("--human", "echo", "execute", "--json", '{"text":"hello"}'),
        ("echo", "execute", "--human", "--json", '{"text":"hello"}'),
    ],
)
def test_human_output_is_opt_in_and_accepts_json_inputs(disk, invoke, arguments):
    response = invoke(*arguments)
    assert response.exit_code == 0, response.output
    assert response.stdout == "text: hello\n"
    assert body(invoke("echo", "execute", "--text", "hello")) == {"text": "hello"}


@pytest.mark.parametrize(
    "arguments",
    [
        ("--human", "plugin", "disable", "--name", "sample"),
        ("plugin", "--human", "disable", "--name", "sample"),
        ("plugin", "disable", "--human", "--name", "sample"),
    ],
)
def test_human_output_for_builtin_actions(disk, invoke, arguments):
    response = invoke(*arguments)
    assert response.exit_code == 0, response.output
    assert response.stdout == "name: sample\nenabled: no\n"


def test_human_metadata_is_available_beside_broken_imports(disk, invoke):
    (disk / "__init__.py").write_text('raise RuntimeError("must not import")')
    response = invoke("--human", "--describe")
    assert response.exit_code == 0, response.output
    assert "name: echo" in response.stdout
    assert "tools:\n  - name: plugin" in response.stdout
    response = invoke("plugin", "list", "--human")
    assert response.exit_code == 0, response.output
    assert "name: sample" in response.stdout


def test_human_output_handles_empty_collections_and_errors(invoke):
    assert invoke("plugin", "list", "--human").stdout == "plugins: (none)\n"
    response = invoke("plugin", "disable", "--human", "--json", "{}")
    assert response.exit_code == 2
    assert response.stdout == "Error [invalid_input]: Invalid input fields: name\n"
    response = invoke("--human", "plugin", "missing")
    assert response.exit_code == 2
    assert response.stdout.startswith("Error [invalid_input]: No such command")
    assert body(invoke("plugin", "list")) == {"plugins": []}


def test_human_flag_cannot_collide_with_plugin_parameters(disk, invoke):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text().replace(
            "class Input(Empty):", "class Input(Empty):\n    human: bool = False"
        )
    )
    response = invoke("echo", "execute", "--text", "hello")
    assert response.exit_code == 3
    assert json.loads(response.stdout)["error"]["code"] == "plugin_contract"


def test_metadata_and_help_do_not_import_plugins(disk, invoke):
    (disk / "__init__.py").write_text('raise RuntimeError("must not import")')
    assert invoke("--help").exit_code == 0
    assert any(tool["name"] == "echo" for tool in body(invoke("--describe"))["tools"])
    assert body(invoke("plugin", "list"))["plugins"][0]["name"] == "sample"
    result = invoke("echo", "execute", "--text", "hi")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "plugin_load"
    assert body(invoke("plugin", "disable", "--name", "sample"))["enabled"] is False


def test_settings_precedence(disk, runtime, invoke, monkeypatch):
    runtime.save(Config(settings={"echo": {"prefix": "file:"}}))
    assert body(invoke("echo", "execute", "--text", "x"))["text"] == "file:x"
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "env:")
    assert body(invoke("echo", "execute", "--text", "x"))["text"] == "env:x"
    assert body(invoke("echo", "execute", "--text", "x", "--prefix", "flag:"))["text"] == "flag:x"
    assert (
        body(invoke("echo", "execute", "--json", '{"text":"x"}', "--prefix", "json:"))["text"]
        == "json:x"
    )


def test_disable_and_enable_block_and_restore_invocation(disk, invoke):
    assert body(invoke("plugin", "disable", "--name", "sample"))["enabled"] is False
    result = invoke("echo", "execute", "--text", "hi")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "disabled"
    assert body(invoke("plugin", "enable", "--name", "sample"))["enabled"] is True
    assert body(invoke("echo", "execute", "--text", "hi")) == {"text": "hi"}


def test_schema_is_available_for_both_command_types(disk, invoke):
    external = body(invoke("plugin", "schema", "--tool", "echo"))
    builtin = body(invoke("plugin", "schema", "--tool", "plugin", "--action", "disable"))
    assert external["actions"]["execute"]["input_schema"]["required"] == ["text"]
    assert builtin["actions"]["disable"]["input_schema"]["required"] == ["name"]


@pytest.mark.parametrize(
    "args",
    [
        ("echo", "execute", "--text", "x", "--json", '{"text":"y"}'),
        ("echo", "execute", "--json", "[]"),
        ("echo", "execute", "--json", '{"text":"x","unknown":1}'),
        ("echo", "execute", "--json", '{"text":1}'),
        ("echo", "execute", "--count", "not-a-number", "--text", "x"),
        (
            "echo",
            "execute",
        ),
    ],
)
def test_invalid_input_is_one_json_error(disk, invoke, args):
    result = invoke(*args)
    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["code"] == "invalid_input"


def test_plugin_output_does_not_pollute_json(disk, invoke):
    path = disk / "__init__.py"
    text = path.read_text().replace(
        "return Output(text=", 'print("debug")\n        return Output(text='
    )
    path.write_text('print("import-debug")\n' + text)
    result = invoke("echo", "execute", "--text", "x")
    assert body(result) == {"text": "x"}
    assert "import-debug" in result.stderr and "debug" in result.stderr


def test_wrong_output_and_invalid_contract_fail(disk, invoke):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text().replace(
            "return Output(text=settings.prefix + inputs.text * inputs.count)",
            'return {"text": inputs.text}',
        )
    )
    result = invoke("echo", "execute", "--text", "x")
    assert result.exit_code == 1
    assert json.loads(result.stdout)["error"]["code"] == "output_contract"


def test_broken_tool_settings_do_not_block_management(disk, runtime, invoke):
    runtime.save(Config(settings={"echo": {"prefix": [1]}}))
    assert invoke("echo", "execute", "--text", "x").exit_code == 3
    assert invoke("plugin", "list").exit_code == 0
    assert invoke("plugin", "disable", "--name", "sample").exit_code == 0


def test_stale_plugin_can_be_removed(runtime, invoke):
    runtime.save(Config(plugins={"missing": PluginState(disabled=True)}))
    assert body(invoke("plugin", "remove", "--name", "missing"))["removed"]
    assert runtime.config().plugins == {}


def test_two_manifests_cannot_claim_a_tool(disk, invoke, monkeypatch, tmp_path):
    other = tmp_path / "other" / "unit_echo_other"
    other.mkdir(parents=True)
    (other / discovery.MANIFEST).write_text(
        (disk / discovery.MANIFEST).read_text().replace('name = "sample"', 'name = "other"')
    )
    monkeypatch.setenv("COSMOS_PLUGIN_PATH", f"{disk.parent}:{other.parent}")
    result = invoke("echo", "execute", "--text", "x")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "conflict"
    assert invoke("plugin", "list").exit_code == 0


def test_management_lock_prevents_overlapping_writes(runtime, invoke, disk):
    with runtime.locked():
        result = invoke("plugin", "disable", "--name", "sample")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "busy"
    assert not runtime.config_path.exists()


def test_secrets_are_not_flags(disk, runtime, invoke, monkeypatch):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", "from pydantic import BaseModel, SecretStr")
        .replace('prefix: str = ""', 'prefix: str = ""\n    token: SecretStr = SecretStr("hidden")')
    )
    assert "--token" not in invoke("echo", "execute", "--help").stdout
    result = invoke("echo", "execute", "--text", "x", "--token", "do-not-print")
    assert result.exit_code == 2
    assert "do-not-print" not in result.output


def test_settings_have_no_json_option(disk, invoke):
    # Settings come from their flags, COSMOS_<TOOL>_<FIELD> or config.yaml, never from JSON.
    result = invoke(
        "echo", "execute", "--json", '{"text":"x"}', "--settings-json", '{"prefix":"json:"}'
    )
    error = json.loads(result.stdout)["error"]
    assert (result.exit_code, error["message"]) == (2, "No such option '--settings-json'.")


def test_incompatible_plugin_is_not_executed(disk, invoke):
    path = disk / discovery.MANIFEST
    path.write_text(path.read_text() + "\n")
    path.write_text(path.read_text().replace("[tools]", 'requires_toolkit = ">=99"\n[tools]'))
    assert invoke("echo", "execute", "--text", "x").exit_code == 3
    assert invoke("plugin", "list").exit_code == 0


def test_numeric_environment_strings_remain_strings(disk, invoke, monkeypatch):
    monkeypatch.setenv("COSMOS_ECHO_PREFIX", "123")
    assert body(invoke("echo", "execute", "--text", "x"))["text"] == "123x"


def test_unknown_configured_settings_are_not_silently_ignored(disk, runtime, invoke):
    runtime.save(Config(settings={"echo": {"typo": "value"}}))
    result = invoke("echo", "execute", "--text", "x")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "configuration"
    assert invoke("plugin", "list").exit_code == 0


def test_execution_errors_do_not_echo_sensitive_exception_text(disk, invoke):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text().replace(
            "return Output(text=settings.prefix + inputs.text * inputs.count)",
            'raise RuntimeError("credential-do-not-echo")',
        )
    )
    result = invoke("echo", "execute", "--text", "x")
    assert result.exit_code == 1
    assert "credential-do-not-echo" not in result.output
    assert json.loads(result.stdout)["error"]["code"] == "execution"


def test_typed_secrets_are_redacted_from_outputs(disk, invoke):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", "from pydantic import BaseModel, SecretStr")
        .replace(
            "class Output(Empty):\n    text: str",
            'class Output(Empty):\n    text: str\n    token: SecretStr = SecretStr("do-not-echo")',
        )
    )
    result = invoke("echo", "execute", "--text", "x")
    assert body(result)["token"] == "[REDACTED]"
    assert "do-not-echo" not in result.output
    readable = invoke("echo", "execute", "--text", "x", "--human")
    assert readable.exit_code == 0, readable.output
    assert "token: [REDACTED]" in readable.stdout
    assert "do-not-echo" not in readable.output


def test_malformed_configuration_still_allows_metadata_help(runtime, invoke):
    runtime.home.mkdir()
    runtime.config_path.write_text("{broken json")
    assert invoke("--describe").exit_code == 0
    assert invoke("--help").exit_code == 0
    result = invoke("plugin", "list")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "configuration"


@pytest.mark.parametrize("name", builtin_tools())
def test_reserved_builtin_cannot_be_shadowed(disk, invoke, name):
    manifest = disk / discovery.MANIFEST
    manifest.write_text(manifest.read_text().replace("echo =", f"{name} ="))
    (disk / "__init__.py").write_text('raise RuntimeError("must not import")')
    listed = [tool for tool in body(invoke("--describe"))["tools"] if tool["name"] == name]
    assert listed == [{"name": name, "summary": builtin_tools()[name].summary, "plugin": None}]
    assert body(invoke("plugin", "schema", "--tool", name))["name"] == name
    result = invoke("plugin", "enable", "--name", "sample")
    assert result.exit_code == 3
    assert json.loads(result.stdout)["error"]["code"] == "conflict"


def test_schema_and_invocation_use_the_same_names_with_pydantic_aliases(disk, invoke):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", "from pydantic import BaseModel, Field")
        .replace("    text: str\n    count:", '    text: str = Field(alias="message")\n    count:')
    )
    schema = body(invoke("plugin", "schema", "--tool", "echo"))
    assert "text" in schema["actions"]["execute"]["input_schema"]["properties"]
    assert "message" not in schema["actions"]["execute"]["input_schema"]["properties"]
    assert body(invoke("echo", "execute", "--json", '{"text":"hi"}')) == {"text": "hi"}


def test_numeric_environment_secret_is_kept_as_text(disk, invoke, monkeypatch):
    path = disk / "__init__.py"
    path.write_text(
        path.read_text()
        .replace("from pydantic import BaseModel", "from pydantic import BaseModel, SecretStr")
        .replace('prefix: str = ""', 'prefix: str = ""\n    token: SecretStr')
        .replace(
            "return Output(text=settings.prefix + inputs.text * inputs.count)",
            'return Output(text="valid" if settings.token.get_secret_value() == "123" '
            'else "invalid")',
        )
    )
    monkeypatch.setenv("COSMOS_ECHO_TOKEN", "123")
    assert body(invoke("echo", "execute", "--text", "x")) == {"text": "valid"}


@pytest.mark.parametrize(
    "kind", ["literal", "env", "file", "missing", "overridden", "literal-override"]
)
@pytest.mark.parametrize("binary", [False, True])
def test_config_secret_references(runtime, tmp_path, monkeypatch, kind, binary):
    from pydantic import SecretBytes, SecretStr, create_model

    from cosmos_toolkit import ToolkitError
    from cosmos_toolkit.runtime import Config

    secret = SecretBytes if binary else SecretStr

    class Credentials(Tool):
        name = "credentials"
        Settings = create_model("Credentials", key=(secret | None, None))

    ref_file = tmp_path / "key"
    ref_file.write_bytes(b"file-value\n")
    monkeypatch.setenv("TEST_MODEL_KEY", "env-value")
    monkeypatch.delenv("COSMOS_CREDENTIALS_KEY", raising=False)
    if kind in ("overridden", "literal-override"):
        monkeypatch.setenv("COSMOS_CREDENTIALS_KEY", "override-value")
    reference = {
        "literal": "test-credential",
        "literal-override": "test-credential",
        "env": {"env": "TEST_MODEL_KEY"},
        "file": {"file": str(ref_file)},
        "overridden": {"file": str(tmp_path / "absent")},
        "missing": {"file": str(tmp_path / "absent")},
    }[kind]
    runtime.save(Config(settings={"credentials": {"key": reference}}))
    if kind in ("literal", "literal-override", "missing"):
        with pytest.raises(ToolkitError) as failure:
            runtime.settings(Credentials(), {})
        assert (failure.value.code, failure.value.exit_code) == ("configuration", 3)
        assert "test-credential" not in str(failure.value)
    else:
        expected = {"file": "file-value", "env": "env-value", "overridden": "override-value"}[kind]
        value = runtime.settings(Credentials(), {}).key.get_secret_value()
        assert value == (expected.encode() if binary else expected)


@pytest.mark.parametrize("filename", ["null", "1", "true"])
def test_cli_preserves_literal_path_flags(disk, invoke, filename):
    module = disk / "__init__.py"
    source = module.read_text().replace(
        "class Input(Empty):",
        """from pathlib import Path
class Input(Empty):
    output: Path | None = None
    output_dir: Path
    files: list[Path]""",
    )
    source = source.replace(
        "settings.prefix + inputs.text * inputs.count",
        'f"{inputs.output}/{inputs.output_dir}/{inputs.files[0]}"',
    )
    module.write_text(source)
    result = invoke(
        "echo",
        "execute",
        "--text",
        "ok",
        "--output",
        filename,
        "--output-dir",
        filename,
        "--files",
        '["part1"]',
    )
    assert body(result)["text"] == f"{filename}/{filename}/part1"
