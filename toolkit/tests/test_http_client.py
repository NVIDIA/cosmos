# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import asyncio
import importlib.util
import json
import select
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cosmos_toolkit import http_client
from cosmos_toolkit.contracts import Context, ToolkitError
from cosmos_toolkit.execution import Execution
from cosmos_toolkit.outputs import source_file
from cosmos_toolkit.tracing import Trace

PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


class Media(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(PNG)))
        self.end_headers()
        self.wfile.write(PNG)

    def log_message(self, *args):
        pass


def exactly(sock: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("SOCKS client closed early")
        data += chunk
    return data


class Socks5(socketserver.BaseRequestHandler):
    """A no-authentication SOCKS5 CONNECT that sends every destination to one local server."""

    def handle(self):
        client = self.request
        methods = exactly(client, 2)[1]
        exactly(client, methods)
        client.sendall(b"\x05\x00")
        _, command, _, kind = exactly(client, 4)
        assert command == 1
        if kind == 3:
            host = exactly(client, exactly(client, 1)[0]).decode()
        else:
            host = socket.inet_ntoa(exactly(client, 4))
        port = int.from_bytes(exactly(client, 2), "big")
        self.server.destinations.append(f"{host}:{port}")
        with socket.create_connection(self.server.upstream) as upstream:
            client.sendall(b"\x05\x00\x00\x01" + bytes(6))
            relay(client, upstream)


def relay(*ends: socket.socket) -> None:
    while True:
        ready, _, _ = select.select(ends, [], [], 5)
        if not ready:
            return
        for end in ready:
            data = end.recv(65536)
            if not data:
                return
            (ends[1] if end is ends[0] else ends[0]).sendall(data)


@pytest.fixture
def media():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Media)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def socks(media):
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Socks5)
    server.daemon_threads = True
    server.destinations = []
    server.upstream = media.server_address
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def proxy_url(server) -> str:
    return f"socks5://127.0.0.1:{server.server_address[1]}"


def test_sync_requests_go_through_a_socks_proxy(socks, monkeypatch):
    monkeypatch.setenv("ALL_PROXY", proxy_url(socks))
    with http_client.sync_client(timeout=5) as client:
        response = client.get("http://catalog.example:8080/catalog.json")
    assert response.content == PNG
    # The proxy resolves the name, as Clash-style proxies expect.
    assert socks.destinations == ["catalog.example:8080"]


def test_media_downloads_go_through_a_socks_proxy(socks, runtime, monkeypatch):
    monkeypatch.setenv("all_proxy", proxy_url(socks).replace("socks5", "socks5h"))
    job, _ = runtime.jobstore.create("generate.image2image", {})
    ctx = Context(runtime, Execution(runtime.jobstore, job, Trace(runtime.home, job)))
    path = asyncio.run(source_file(ctx, "http://media.example/cat.png", "image"))
    assert path.read_bytes() == PNG
    assert socks.destinations == ["media.example:80"]


def test_no_proxy_hosts_are_reached_directly(media, monkeypatch):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        dead = unused.getsockname()[1]
    monkeypatch.setenv("ALL_PROXY", f"socks5://127.0.0.1:{dead}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with http_client.sync_client(timeout=5) as client:
        response = client.get(f"http://127.0.0.1:{media.server_address[1]}/")
    assert response.content == PNG


@pytest.mark.parametrize("variable", ["ALL_PROXY", "HTTPS_PROXY", "http_proxy"])
def test_unsupported_proxy_scheme_names_the_variable_without_credentials(variable, monkeypatch):
    monkeypatch.setenv(variable, "socks4://user:hunter2@proxy.example:1080")
    with pytest.raises(ToolkitError) as exc:
        http_client.sync_client()
    assert (exc.value.code, exc.value.exit_code) == ("configuration", 3)
    assert variable in str(exc.value) and "socks4" in str(exc.value)
    assert "hunter2" not in str(exc.value) and "proxy.example" not in str(exc.value)


def test_missing_socks_support_is_explained(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "socksio" else find_spec(name)
    )
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7890")
    with pytest.raises(ToolkitError, match="ALL_PROXY is a SOCKS proxy, but socksio"):
        asyncio.run(http_client.async_client().aclose())


@pytest.mark.parametrize("value", ["127.0.0.1:7890", "http://127.0.0.1:7890", "socks5h://h:1"])
def test_supported_proxies_are_accepted(value, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", value)
    http_client.sync_client().close()


def test_no_proxy_star_ignores_an_unusable_proxy(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks4://127.0.0.1:1080")
    monkeypatch.setenv("NO_PROXY", "*")
    http_client.sync_client().close()


def test_cli_reports_a_bad_proxy_instead_of_an_import_error(invoke, monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:7890/")
    result = invoke("--catalog", "https://catalog.example/catalog.json", "plugin", "search")
    assert result.exit_code == 3, result.output
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "configuration"
    assert error["message"].startswith("ALL_PROXY uses an unsupported proxy scheme (socks)")
