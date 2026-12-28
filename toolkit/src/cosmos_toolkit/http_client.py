# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""HTTP clients for every toolkit request, with the proxy settings they will use checked first.

httpx reads HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and NO_PROXY (and, without them, the macOS or
Windows system proxy) when a client is created. A setting it cannot use would otherwise surface
as a bare ImportError or ValueError from whichever command ran first.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any
from urllib.parse import urlsplit
from urllib.request import getproxies

import httpx

from .contracts import ToolkitError

PROXY_KEYS = ("http", "https", "all")  # The getproxies() entries httpx mounts.
SOCKS_SCHEMES = {"socks5", "socks5h"}
SUPPORTED = "http://, https://, socks5:// or socks5h://"


def sync_client(**options: Any) -> httpx.Client:
    check_proxies()
    return httpx.Client(**options)


def async_client(**options: Any) -> httpx.AsyncClient:
    check_proxies()
    return httpx.AsyncClient(**options)


def check_proxies() -> None:
    """Refuse a proxy httpx cannot use, naming its variable but never its URL or credentials."""
    found = getproxies()
    if any(host.strip() == "*" for host in found.get("no", "").split(",")):
        return  # httpx ignores every proxy under NO_PROXY=*.
    for key in PROXY_KEYS:
        if value := found.get(key):
            check_proxy(value if "://" in value else f"http://{value}", setting_name(key))


def check_proxy(url: str, name: str) -> None:
    try:
        scheme = httpx.Proxy(url).url.scheme
    except (ValueError, httpx.InvalidURL):
        shown = urlsplit(url).scheme or "no"
        raise ToolkitError(
            "configuration",
            f"{name} uses an unsupported proxy scheme ({shown}); use {SUPPORTED}, or unset it",
            3,
        ) from None
    if scheme in SOCKS_SCHEMES and importlib.util.find_spec("socksio") is None:
        raise ToolkitError(
            "configuration",
            f"{name} is a SOCKS proxy, but socksio is not installed; "
            "reinstall cosmos-toolkit or install httpx[socks]",
            3,
        )


def setting_name(key: str) -> str:
    """The environment variable getproxies() took a proxy from; lowercase names win, as there."""
    for name in (f"{key}_proxy", f"{key.upper()}_PROXY"):
        if os.environ.get(name):
            return name
    return "The system proxy setting"
