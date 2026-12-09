# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import asyncio
import base64
import threading
import urllib.parse
from typing import Any, Optional

from loguru import logger
from openai import AsyncOpenAI
from tqdm import tqdm


def split_gateway_url(gateway_url: str) -> tuple[str, str, Optional[dict[str, str]]]:
    """Validate gateway_url and separate base_url from query parameters for AsyncOpenAI.

    Returns ``(sdk_base_url, canonical_endpoint_identity, default_query_or_none)``.
    Preserves meaningful path distinctions matching ``AsyncOpenAI`` (``/v1`` and ``/v1/``
    both resolve to ``/v1/``, while ``/v1//`` remains ``/v1//``), and routes query
    parameters through ``default_query`` so ``AsyncOpenAI`` never concatenates
    ``/chat/completions`` onto a query string.
    """
    if not isinstance(gateway_url, str) or not gateway_url.strip():
        raise ValueError("--gateway_url must be a non-empty URL")
    parsed = urllib.parse.urlsplit(gateway_url.strip())
    if not parsed.scheme or not parsed.hostname:
        raise ValueError(f"--gateway_url must include scheme and host: {gateway_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("credentials must not be embedded in --gateway_url; pass API keys via --gateway_api")
    if parsed.fragment:
        raise ValueError("--gateway_url must not contain a URL fragment")

    query_map: Optional[dict[str, str]] = None
    if parsed.query:
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate query parameter keys in --gateway_url are not supported")
        query_map = dict(pairs)

    scheme = parsed.scheme.lower()
    hostname = parsed.hostname.lower()
    host_display = f"[{hostname}]" if ":" in hostname else hostname
    port = parsed.port
    default_port = 80 if scheme == "http" else (443 if scheme == "https" else None)
    netloc = host_display if (port is None or port == default_port) else f"{host_display}:{port}"
    norm_path = parsed.path if parsed.path.endswith("/") else f"{parsed.path}/"

    canonical_endpoint = f"{scheme}://{netloc}{norm_path}"
    sdk_base_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, norm_path, "", ""))
    return sdk_base_url, canonical_endpoint, query_map


def image_bytes_to_data_url(image_bytes: bytes, image_fmt: str = "webp") -> str:
    mime_types = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
    }
    mime_type = mime_types.get(image_fmt.lower(), f"image/{image_fmt}")
    return f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('utf-8')}"


class GatewayVLM:
    def __init__(
        self,
        gateway_url: str,
        gateway_api: str,
        model_str: str,
        num_concurrency: int = 4,
        num_max_retry: int = 1,
        timeout: int = 100,
        http_client: Any = None,
    ):
        sdk_base_url, _, default_query = split_gateway_url(gateway_url)
        client_kwargs: dict[str, Any] = {
            "api_key": gateway_api,
            "base_url": sdk_base_url,
        }
        if default_query is not None:
            client_kwargs["default_query"] = default_query
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self.client = AsyncOpenAI(**client_kwargs)
        self.model_str = model_str
        self.num_concurrency = num_concurrency
        self.num_max_retry = num_max_retry
        self.timeout = timeout
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    async def query_core(self, request: dict) -> str:
        for attempt in range(self.num_max_retry):
            try:

                async def stream_response():
                    stream = await self.client.chat.completions.create(**request)
                    result = ""
                    async for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta.content is not None:
                            result += chunk.choices[0].delta.content
                    return result

                return await asyncio.wait_for(stream_response(), timeout=self.timeout)
            except KeyboardInterrupt:
                raise
            except asyncio.TimeoutError:
                if attempt == 0 or attempt == self.num_max_retry - 1:
                    logger.warning(
                        f"VLM API for {request['model']} timeout (attempt {attempt + 1}/{self.num_max_retry}): exceeded {self.timeout}s"
                    )
            except Exception as e:
                if attempt == 0 or attempt == self.num_max_retry - 1:
                    logger.warning(
                        f"VLM API for {request['model']} error (attempt {attempt + 1}/{self.num_max_retry}): {type(e).__name__}: {e}"
                    )
        logger.warning("VLM query failed after max retries")
        return ""

    def query(self, request_list: list[dict[str, Any]], pbar_desc: Optional[str] = None) -> list[str]:
        pbar = tqdm(total=len(request_list), desc=pbar_desc, disable=pbar_desc is None)

        async def coroutine_gather() -> list[str]:
            sem = asyncio.Semaphore(self.num_concurrency)

            async def process_one(req: dict[str, Any]) -> str:
                async with sem:
                    result = await self.query_core(req)
                    pbar.update(1)
                    return result

            return await asyncio.gather(*(process_one(r) for r in request_list))

        future = asyncio.run_coroutine_threadsafe(coroutine_gather(), self.loop)
        result = future.result()
        pbar.close()
        return result

    def build_request(
        self,
        system_prompt: str,
        content_prompt: str,
        image_bytes: Optional[bytes] = None,
        image_fmt: str = "webp",
        temperature: float = 0.0,
        max_tokens: int = 32768,
    ) -> dict[str, Any]:
        request = {
            "model": self.model_str,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": content_prompt},
                    ],
                },
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        extra_session_list = []
        if image_bytes is not None:
            extra_session_list.append(
                {"type": "image_url", "image_url": {"url": image_bytes_to_data_url(image_bytes, image_fmt)}}
            )
        if extra_session_list:
            request["messages"][-1]["content"].extend(extra_session_list)
        return request

    def close(self):
        try:
            asyncio.run_coroutine_threadsafe(self.client.close(), self.loop).result(timeout=5)
        except Exception:
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
