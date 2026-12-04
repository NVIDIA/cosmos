# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio
import json

import httpx
import pytest

from cosmos_toolkit import Context
from cosmos_toolkit.runtime import Config, PluginState


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("COSMOS_VLM_ENDPOINT", "https://unit.test/chat")
    monkeypatch.setenv("COSMOS_VLM_MODEL", "configured")
    monkeypatch.setenv("COSMOS_VLM_API_KEY", "test-secret")
    requests = []

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-secret"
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


def test_direct_and_context_chat_share_core_client(backend, invoke, runtime):
    runtime.save(Config(plugins={"vlm": PluginState(disabled=True)}))
    history = [{"role": "user", "content": "hello"}]
    result = invoke("vlm", "--messages", json.dumps(history), "--model", "override")
    assert result.exit_code == 0 and json.loads(result.stdout)["result"]["answer"] == "one"
    ctx = Context(runtime)
    assert ctx.vlm is ctx.vlm
    reply = asyncio.run(ctx.vlm.chat(messages=history))
    assert reply.answer == "one" and reply.effective.finish_reason == "stop"
    assert reply.effective.not_reported == ["input_tokens", "output_tokens"]
    assert backend == [{"model": m, "messages": history} for m in ("override", "configured")]


def test_cli_error_details_and_discovery(backend, invoke):
    tools = json.loads(invoke("--describe").stdout)["result"]["tools"]
    assert [t["plugin"] for t in tools if t["name"] == "vlm"] == [None]
    response = invoke("vlm", "--prompt", "hi", "--model", "reject")
    assert response.exit_code == 6
    assert json.loads(response.stdout)["error"]["details"] == {
        "status": 400,
        "message": "reduce the prompt [REDACTED]",
    }
    assert "test-secret" not in response.output
    assert invoke("vlm").exit_code == 2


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
