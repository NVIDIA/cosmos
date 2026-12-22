# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Minimal websocket client for the COSMOS3 action endpoint."""

from __future__ import annotations

import logging
import time
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client

log = logging.getLogger(__name__)


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def _unpack_array(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        )

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


class Cosmos3WebsocketClient:
    """Synchronous websocket client for COSMOS3 action inference."""

    def __init__(
        self, host: str, port: int | None = None, api_key: str | None = None
    ) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"

        self._api_key = api_key
        self._packer = msgpack.Packer(default=_pack_array)
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def _wait_for_server(self):
        log.info("Waiting for server at %s...", self._uri)
        while True:
            try:
                headers = (
                    {"Authorization": f"Api-Key {self._api_key}"}
                    if self._api_key
                    else None
                )
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                )
                metadata = msgpack.unpackb(conn.recv(), object_hook=_unpack_array)
                return conn, metadata
            except ConnectionRefusedError:
                log.info("Still waiting for server...")
                time.sleep(5)

    def infer(self, obs: dict) -> dict:
        self._ws.send(self._packer.pack(obs))
        response = self._ws.recv()
        if isinstance(response, str):  # The server sends errors as text frames.
            raise RuntimeError(f"Error in inference server:\n{response}")  # noqa: TRY004
        return msgpack.unpackb(response, object_hook=_unpack_array)

    def close(self) -> None:
        self._ws.close()
