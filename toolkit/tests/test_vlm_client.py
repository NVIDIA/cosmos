# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
import asyncio

import httpx
import pytest

from cosmos_toolkit import ToolkitError
from cosmos_toolkit.vlm import VlmClient, VlmSettings


@pytest.mark.parametrize(
    ("failure", "code", "exit_code"),
    [
        (400, "backend_error", 6),
        (413, "capacity", 7),
        (429, "capacity", 7),
        (503, "capacity", 7),
        (500, "capacity", 7),
        (httpx.Response(500, json={"error": {"code": "OOM"}}), "capacity", 7),
        (httpx.Response(500, json={"detail": "oom"}), "capacity", 7),
        (httpx.Response(500, json={"error": {"code": "ROOM"}}), "backend_error", 6),
        ("invalid_json", "backend_error", 6),
        ("missing_choices", "backend_error", 6),
        (httpx.ReadTimeout, "timeout", 9),
        (httpx.ConnectError, "unreachable", 4),
        (httpx.RemoteProtocolError, "backend_error", 6),
    ],
)
def test_backend_failure(monkeypatch, failure, code, exit_code):
    settings = VlmSettings(
        endpoint="https://unit.test/chat", model="test", api_key="test-secret", timeout=371
    )

    def respond(request):
        assert request.extensions["timeout"]["read"] == 371
        if isinstance(failure, type):
            raise failure("test-secret")
        if isinstance(failure, httpx.Response):
            return failure
        if isinstance(failure, int):
            text = "CUDA out of memory" if failure == 500 else "Reduce the frame count"
            return httpx.Response(
                failure, json={"error": {"message": text + " test-secret" + "x" * 900}}
            )
        if failure == "invalid_json":
            return httpx.Response(200, content=b"test-secret")
        return httpx.Response(200, json={"choices": []})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    with pytest.raises(ToolkitError) as caught:
        asyncio.run(VlmClient(settings).chat(prompt="test"))
    error = caught.value
    assert (error.code, error.exit_code) == (code, exit_code)
    assert "test-secret" not in str(error) + str(error.details)
    if isinstance(failure, int):
        assert error.details["status"] == failure
        assert "[REDACTED]" in error.details["message"] and len(error.details["message"]) == 512
    elif isinstance(failure, str):
        assert error.details == {"status": 200}
