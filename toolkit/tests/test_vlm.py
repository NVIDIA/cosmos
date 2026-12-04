# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json
from unittest.mock import PropertyMock, patch

import httpx
import pytest

from cosmos_toolkit import Context
from cosmos_toolkit.runtime import Config, PluginState


@pytest.fixture
def read_timeouts():
    return []


@pytest.fixture
def backend(monkeypatch, read_timeouts):
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://unit.test/chat")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "configured")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "test-secret")
    monkeypatch.setenv("COSMOS_VLM_TIMEOUT", "45")
    requests = []

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-secret"
        read_timeouts.append(request.extensions["timeout"]["read"])
        data = json.loads(request.content)
        requests.append(data)
        if data["model"] == "reject":
            return httpx.Response(400, json={"detail": "reduce the prompt test-secret"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "one"}, "finish_reason": "stop"}]}
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    return requests


def test_direct_and_context_chat_share_core_client(backend, read_timeouts, invoke, runtime):
    runtime.save(Config(plugins={"vlm": PluginState(disabled=True)}))
    history = [{"role": "user", "content": "hello"}]
    ctx = Context(runtime)
    assert ctx.vlm is ctx.vlm
    with patch.object(Context, "vlm", new_callable=PropertyMock, return_value=ctx.vlm) as service:
        result = invoke(
            "vlm", "--messages", json.dumps(history), "--timeout", "300", "--model", "override"
        )
        assert result.exit_code == 0 and json.loads(result.stdout)["result"]["answer"] == "one"
        service.assert_called_once_with()
    reply = asyncio.run(ctx.vlm.chat(messages=history))
    assert reply.answer == "one" and reply.effective.finish_reason == "stop"
    assert reply.effective.not_reported == ["input_tokens", "output_tokens"]
    assert backend == [{"model": m, "messages": history} for m in ("override", "configured")]
    assert read_timeouts == [300, 45]


def test_cli_error_details_and_discovery(backend, invoke, monkeypatch):
    tools = json.loads(invoke("--describe").stdout)["result"]["tools"]
    assert [t["plugin"] for t in tools if t["name"] == "vlm"] == [None]
    assert invoke("vlm").exit_code == 2
    monkeypatch.delenv("COSMOS_VLM_MODEL")
    response = invoke("vlm", "--prompt", "hi", "--model", "reject")
    assert response.exit_code == 6
    assert json.loads(response.stdout)["error"]["details"] == {
        "status": 400,
        "message": "reduce the prompt [REDACTED]",
    }
    assert "test-secret" not in response.output


def test_external_tool_can_call_vlm(backend, invoke, disk):
    module = disk / "__init__.py"
    module.write_text(
        module.read_text().replace(
            "settings.prefix + inputs.text * inputs.count",
            "(await ctx.vlm.chat(prompt=inputs.text)).answer",
        )
    )
    result = invoke("echo", "--text", "hello")
    assert result.exit_code == 0 and json.loads(result.stdout)["result"] == {"text": "one"}
    assert backend[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]


@pytest.mark.parametrize("kind", ["env", "file"])
def test_cli_restores_configured_vlm_key(kind, backend, invoke, runtime, monkeypatch, tmp_path):
    monkeypatch.delenv("COSMOS_VLM_API_KEY")
    if kind == "env":
        monkeypatch.setenv("CUSTOM_VLM_KEY", "test-secret")
        reference = {"env": "CUSTOM_VLM_KEY"}
    else:
        path = tmp_path / "vlm-key"
        path.write_text("test-secret\n")
        reference = {"file": str(path)}
    runtime.save(Config(settings={"vlm": {"api_key": reference}}))
    reply = invoke("vlm", "--prompt", "hello")
    assert reply.exit_code == 0, reply.output
    assert backend and json.loads(reply.stdout)["job"]["status"] == "completed"
    assert "test-secret" not in reply.stdout
