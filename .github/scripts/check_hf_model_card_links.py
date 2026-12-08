#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Validate HuggingFace model card links targeting a Cosmos GitHub repository.

Stdlib-only script (Python 3.12+) designed to run in CI for both
``NVIDIA/cosmos`` and ``NVIDIA/cosmos-framework`` (tracking
NVIDIA/cosmos-framework#470).

Capabilities:
  - Dynamically discovers public HuggingFace models matching an author/prefix
    (default: ``nvidia`` / ``Cosmos3``) with HTTP Link-header pagination and
    bounded retries on transient Hub errors (429/5xx/network errors).
  - Fetches ``README.md`` across release branches (default: ``main,fp8``) and
    tracks each card by ``(model_id, branch)``.
  - Extracts GitHub links targeting the specified repository across
    ``github.com/<owner>/<repo>/{blob,tree,raw}/<branch>/...``,
    ``raw.githubusercontent.com/<owner>/<repo>/<branch>/...`` (and
    ``refs/heads/<branch>/...``), and ``.git#subdirectory=...`` URLs.
  - Validates web/raw links using GitHub's tree-lookup semantics (rejecting
    paths that traverse symlinked directories, which return 404 on GitHub)
    while allowing in-repo symlink resolution for ``.git#subdirectory=``
    checkout-based links.
  - Validates Markdown ``#anchor`` fragments against GitHub-compatible heading
    slugs (ATX/Setext headings, duplicate suffixes, inline code, HTML anchors,
    excluding fenced code blocks, HTML comments, and YAML frontmatter).
  - Supports two enforcement modes:
      * PR regression gate (``--base-ref <sha>``): fails CI (exit 1) if any
        link is newly broken relative to ``base_sha``; pre-existing broken
        links emit warnings + job summary without blocking unrelated PRs.
      * Strict mode (``--strict``, default when ``--base-ref`` is omitted):
        fails CI (exit 1) on any broken link (ideal for ``push`` to ``main``,
        scheduled runs, and ``workflow_dispatch``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import email.utils
import json
import os
import posixpath
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

HF_API_BASE = "https://huggingface.co"
HF_ORIGIN = ("https", "huggingface.co")
DEFAULT_USER_AGENT = "cosmos-hf-model-card-link-checker/1.1"
MAX_SYMLINK_DEPTH = 32
MAX_RETRY_AFTER_S = 30.0

# Match candidate http(s) URLs in Markdown, HTML, and code snippets.
_URL_CANDIDATE_RE = re.compile(r"https?://[^\s<>\"'`]+")
# GitHub line-range fragments (#L10, #L10-L20, #L10C1-L20C5) are not headings.
_LINE_FRAGMENT_RE = re.compile(r"^L\d+(?:C\d+)?(?:-L\d+(?:C\d+)?)?$")
# Fenced code block delimiter (``` or ~~~).
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
# ATX Markdown heading (# .. ######).
_ATX_HEADING_RE = re.compile(
    r"^[ \t]{0,3}(#{1,6})(?:[ \t]+|$)(.*?)(?:[ \t]+#+[ \t]*)?$"
)
# Setext Markdown heading underline (=== or ---).
_SETEXT_UNDERLINE_RE = re.compile(r"^[ \t]{0,3}(=+|-+)[ \t]*$")
# Explicit HTML anchor ids (<a id="...">, <a name="...">, <h2 id="...">, etc.).
_HTML_ID_RE = re.compile(
    r"<(?:a|h[1-6]|div|section|span|p)\b[^>]*\b(?:id|name)=[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)
# HTTP Link header pagination (`<url>; rel="next"`).
_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
# Markdown inline image/link / HTML tag / emphasis helpers for GitHub slugify.
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INLINE_CODE_SPAN_RE = re.compile(r"(`+)([^`]*?)\1")
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDERSCORE_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_ITALIC_STAR_RE = re.compile(r"\*(.+?)\*")
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_(.+?)_(?!\w)")
_SETEXT_NON_PARAGRAPH_RE = re.compile(r"^[ \t]{0,3}(?:[-*+][ \t]+|\d+[.)][ \t]+|>|#)")
_YAML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+\s*:")


class HubFetchError(RuntimeError):
    """Raised when HuggingFace Hub requests fail after retries."""


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization headers when redirected across origins."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_parts = urllib.parse.urlsplit(req.full_url)
        new_parts = urllib.parse.urlsplit(redirected.full_url)
        if (old_parts.scheme.lower(), old_parts.netloc.lower()) != (
            new_parts.scheme.lower(),
            new_parts.netloc.lower(),
        ):
            redirected.remove_header("Authorization")
            redirected.unredirected_hdrs.pop("Authorization", None)
        return redirected


_HTTP_OPENER = urllib.request.build_opener(_SameOriginAuthRedirectHandler())


@dataclass(frozen=True)
class RepoLink:
    """A single repository link extracted from a HuggingFace model card."""

    model_id: str
    card_branch: str
    url: str
    target_kind: Literal["file", "dir", "any"]
    source_kind: Literal["web", "git_subdir"]
    rel_path: str
    anchor: str | None = None

    @property
    def identity(self) -> tuple[str, str, str]:
        """Stable key used to diff broken links between base and head refs."""
        return (self.model_id, self.card_branch, self.url)


@dataclass(frozen=True)
class BrokenLink:
    """Validation failure for an extracted repository link."""

    link: RepoLink
    reason: str


def _parse_retry_after(header_val: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date), clamped."""
    if not header_val:
        return None
    header_val = header_val.strip()
    try:
        delay = float(header_val)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(header_val)
            delay = dt.timestamp() - time.time()
        except (TypeError, ValueError):
            return None
    return max(0.0, min(delay, MAX_RETRY_AFTER_S))


def _is_hf_same_origin(url: str) -> bool:
    """Return True iff *url* is an HTTPS URL on huggingface.co."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return (parsed.scheme.lower(), parsed.netloc.lower()) == HF_ORIGIN


def _http_get(
    url: str,
    *,
    token: str | None = None,
    timeout: float = 20.0,
    retries: int = 3,
    backoff_base: float = 1.0,
) -> tuple[bytes, dict[str, str]]:
    """GET *url* with bounded retries on transient 429/5xx/network errors."""
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if token and _is_hf_same_origin(url):
        headers["Authorization"] = f"Bearer {token}"

    last_err: Exception | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers=headers)
        try:
            with _HTTP_OPENER.open(req, timeout=timeout) as resp:
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return body, resp_headers
        except urllib.error.HTTPError as exc:
            # Propagate 4xx (except 429) immediately to caller.
            if exc.code < 500 and exc.code != 429:
                raise
            last_err = exc
            retry_after = _parse_retry_after(
                exc.headers.get("Retry-After") if exc.headers else None
            )
            if attempt + 1 < attempts:
                delay = (
                    retry_after
                    if retry_after is not None
                    else backoff_base * (2**attempt)
                )
                time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < attempts:
                time.sleep(backoff_base * (2**attempt))

    raise HubFetchError(f"GET {url} failed after {attempts} attempt(s): {last_err}")


def discover_hf_models(
    *,
    author: str,
    prefix: str,
    token: str | None = None,
    timeout: float = 20.0,
    retries: int = 3,
    include_private: bool = False,
) -> list[str]:
    """Discover public HuggingFace models under ``author`` whose name starts with ``prefix``."""
    params = urllib.parse.urlencode({"author": author, "search": prefix, "limit": 500})
    next_url: str | None = f"{HF_API_BASE}/api/models?{params}"
    expected_prefix = f"{author}/{prefix}".lower()
    seen: set[str] = set()
    seen_urls: set[str] = set()
    models: list[str] = []

    while next_url:
        if next_url in seen_urls:
            raise HubFetchError(
                f"HuggingFace Hub pagination cycle detected at {next_url}"
            )
        seen_urls.add(next_url)
        if not _is_hf_same_origin(next_url):
            raise HubFetchError(
                f"Refusing to follow non-HuggingFace pagination URL: {next_url}"
            )
        try:
            body, headers = _http_get(
                next_url, token=token, timeout=timeout, retries=retries
            )
        except urllib.error.HTTPError as exc:
            raise HubFetchError(
                f"HuggingFace Hub discovery failed ({next_url}): HTTP {exc.code}"
            ) from exc
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HubFetchError(
                f"Malformed JSON from HuggingFace Hub discovery ({next_url}): {exc}"
            ) from exc
        if not isinstance(payload, list):
            raise HubFetchError(
                f"Unexpected HuggingFace API response type: {type(payload).__name__}"
            )
        for item in payload:
            if not isinstance(item, dict):
                continue
            if not include_private and item.get("private") is True:
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str):
                continue
            if model_id.lower().startswith(expected_prefix) and model_id not in seen:
                seen.add(model_id)
                models.append(model_id)

        link_header = headers.get("link", "")
        match = _LINK_NEXT_RE.search(link_header)
        next_url = match.group(1) if match else None

    models.sort()
    return models


def fetch_hf_model_card(
    model_id: str,
    *,
    branch: str = "main",
    token: str | None = None,
    timeout: float = 20.0,
    retries: int = 3,
) -> str | None:
    """Fetch ``README.md`` for *model_id* at *branch*; return ``None`` on 404."""
    encoded_model = urllib.parse.quote(model_id, safe="/")
    encoded_branch = urllib.parse.quote(branch, safe="")
    url = f"{HF_API_BASE}/{encoded_model}/raw/{encoded_branch}/README.md"
    try:
        body, _ = _http_get(url, token=token, timeout=timeout, retries=retries)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise HubFetchError(f"Failed to fetch {url}: HTTP {exc.code}") from exc
    return body.decode("utf-8", errors="replace")


def _strip_url_trailing_punctuation(raw_url: str) -> str:
    """Trim trailing prose punctuation, Markdown emphasis, and unmatched delimiters."""
    url = raw_url
    while url:
        if url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
            continue
        if url.endswith("]") and url.count("]") > url.count("["):
            url = url[:-1]
            continue
        if url.endswith("}") and url.count("}") > url.count("{"):
            url = url[:-1]
            continue
        if url[-1] in ".,;:!?'\"*":
            url = url[:-1]
            continue
        break
    return url


def _is_valid_rel_path(rel_path: str) -> bool:
    """Return True if *rel_path* is non-empty and does not escape repository root."""
    if not rel_path or rel_path.startswith("/"):
        return False
    parts = [p for p in rel_path.split("/") if p]
    if not parts:
        return False
    depth = 0
    for part in parts:
        if part == ".":
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                return False
        else:
            depth += 1
    return depth >= 0


def _normalize_rel_path(rel_path: str) -> str | None:
    """Normalize a repo-relative POSIX path without extra percent-decoding."""
    cleaned = rel_path.strip("/")
    if not _is_valid_rel_path(cleaned):
        return None
    norm = posixpath.normpath(cleaned)
    if norm in ("", ".") or norm.startswith("../") or norm == "..":
        return None
    return norm


def _parse_subdirectory_fragment(fragment: str) -> str | None:
    """Extract ``subdirectory=<path>`` from a pip git URL fragment (single decode)."""
    for pair in fragment.split("&"):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        if key == "subdirectory":
            decoded = urllib.parse.unquote(value).strip("/")
            return decoded or None
    return None


def _parse_github_ref_and_path(
    parts: list[str], default_branch: str
) -> tuple[str, str] | None:
    """Parse ``<ref>/<path...>`` or ``refs/heads/<ref>/<path...>`` segments."""
    if len(parts) >= 4 and parts[0] == "refs" and parts[1] == "heads":
        ref = parts[2]
        rest = parts[3:]
        valid_ref = ref == default_branch
    elif len(parts) >= 2:
        ref = parts[0]
        rest = parts[1:]
        valid_ref = ref in (default_branch, "HEAD")
    else:
        return None

    if not valid_ref or not rest:
        return None
    # Decode each path segment exactly once.
    decoded_rest = "/".join(urllib.parse.unquote(seg) for seg in rest)
    return ref, decoded_rest


def extract_repo_links(
    markdown: str,
    *,
    model_id: str,
    target_repo: str,
    card_branch: str = "main",
    default_branch: str = "main",
) -> list[RepoLink]:
    """Extract links in *markdown* that point into *target_repo* (``owner/repo``)."""
    owner, repo = target_repo.split("/", 1)
    owner_l = owner.lower()
    repo_l = repo.lower()

    results: list[RepoLink] = []
    seen_urls: set[str] = set()

    for match in _URL_CANDIDATE_RE.finditer(markdown):
        url = _strip_url_trailing_punctuation(match.group(0))
        if not url or url in seen_urls:
            continue

        try:
            parsed = urllib.parse.urlsplit(url)
        except ValueError:
            continue

        host = (parsed.hostname or "").lower()
        path_parts = [p for p in parsed.path.split("/") if p]
        fragment = parsed.fragment or None

        target_kind: Literal["file", "dir", "any"] | None = None
        source_kind: Literal["web", "git_subdir"] = "web"
        rel_path: str | None = None
        anchor: str | None = None

        if host in ("github.com", "www.github.com"):
            if len(path_parts) < 2 or path_parts[0].lower() != owner_l:
                continue
            repo_seg = path_parts[1].lower()

            # Case 1: https://github.com/<owner>/<repo>.git#subdirectory=<path>
            if repo_seg == f"{repo_l}.git" and len(path_parts) == 2:
                if not fragment:
                    continue
                subdir = _parse_subdirectory_fragment(fragment)
                if not subdir:
                    continue
                target_kind = "dir"
                source_kind = "git_subdir"
                rel_path = subdir
            # Case 2: https://github.com/<owner>/<repo>/{blob,tree,raw}/<branch>/<path>
            elif repo_seg == repo_l and len(path_parts) >= 4:
                action = path_parts[2].lower()
                if action not in ("blob", "tree", "raw"):
                    continue
                ref_and_path = _parse_github_ref_and_path(
                    path_parts[3:], default_branch
                )
                if ref_and_path is None:
                    continue
                _, rel_path = ref_and_path
                source_kind = "web"
                if action == "raw":
                    target_kind = "file"
                else:
                    # GitHub redirects blob/<dir> <-> tree/<file>, so accept either
                    # while still disallowing traversal through symlinked directories.
                    target_kind = "any"
                if (
                    action in ("blob", "tree")
                    and fragment
                    and not _LINE_FRAGMENT_RE.match(fragment)
                ):
                    anchor = urllib.parse.unquote(fragment)
            else:
                continue

        elif host == "raw.githubusercontent.com":
            if (
                len(path_parts) < 4
                or path_parts[0].lower() != owner_l
                or path_parts[1].lower() != repo_l
            ):
                continue
            ref_and_path = _parse_github_ref_and_path(path_parts[2:], default_branch)
            if ref_and_path is None:
                continue
            _, rel_path = ref_and_path
            target_kind = "file"
            source_kind = "web"
        else:
            continue

        assert target_kind is not None and rel_path is not None
        seen_urls.add(url)
        results.append(
            RepoLink(
                model_id=model_id,
                card_branch=card_branch,
                url=url,
                target_kind=target_kind,
                source_kind=source_kind,
                rel_path=rel_path,
                anchor=anchor,
            )
        )

    return results


def _strip_markdown_inline(text: str) -> str:
    """Strip Markdown inline formatting while keeping literal inline code text."""
    code_placeholders: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_placeholders)
        code_placeholders.append(match.group(2))
        return f"\x00CODE{idx}\x00"

    cleaned = _INLINE_CODE_SPAN_RE.sub(_stash_code, text.strip())
    cleaned = _MD_IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_REF_LINK_RE.sub(r"\1", cleaned)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = _BOLD_STAR_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDERSCORE_RE.sub(r"\1", cleaned)

    for idx, literal in enumerate(code_placeholders):
        cleaned = cleaned.replace(f"\x00CODE{idx}\x00", literal)
    return cleaned


def github_slugify(heading_text: str) -> str:
    """Compute a GitHub-compatible Markdown heading anchor slug."""
    cleaned = _strip_markdown_inline(heading_text).lower()
    # Keep Unicode word characters (including underscore), spaces, and hyphens.
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    return re.sub(r" ", "-", cleaned)


def _strip_yaml_frontmatter(lines: list[str]) -> list[str]:
    """Drop leading YAML frontmatter (`---` ... `---` / `...`) if present."""
    if not lines or lines[0].strip() != "---":
        return lines
    has_yaml_key = False
    for idx in range(1, len(lines)):
        stripped = lines[idx].strip()
        if stripped in ("---", "..."):
            return lines[idx + 1 :] if has_yaml_key else lines
        if _ATX_HEADING_RE.match(lines[idx]):
            return lines
        if _YAML_KEY_RE.match(stripped):
            has_yaml_key = True
    return lines


def _strip_comments_from_line(line: str) -> tuple[str, bool]:
    """Scan *line* left-to-right, stripping HTML comments outside inline code spans."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            ticks_end = i
            while ticks_end < n and line[ticks_end] == "`":
                ticks_end += 1
            delim = line[i:ticks_end]
            # Find matching closing backtick run of exact length (CommonMark code span).
            search = ticks_end
            close_pos = -1
            while search < n:
                pos = line.find(delim, search)
                if pos == -1:
                    break
                before_ok = pos == ticks_end or line[pos - 1] != "`"
                after_idx = pos + len(delim)
                after_ok = after_idx == n or line[after_idx] != "`"
                if before_ok and after_ok:
                    close_pos = after_idx
                    break
                search = pos + 1
            if close_pos != -1:
                out.append(line[i:close_pos])
                i = close_pos
                continue
            out.append(delim)
            i = ticks_end
            continue

        if line.startswith("<!--", i):
            end = line.find("-->", i + 4)
            if end == -1:
                return "".join(out), True
            i = end + 3
            continue

        out.append(line[i])
        i += 1
    return "".join(out), False


def _strip_html_comments_outside_fences(markdown: str) -> str:
    """Remove HTML comments outside fenced code blocks (without letting fences inside comments break state)."""
    lines = _strip_yaml_frontmatter(markdown.splitlines())
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_comment = False

    for line in lines:
        if in_comment:
            end_idx = line.find("-->")
            if end_idx == -1:
                continue
            line = line[end_idx + 3 :]
            in_comment = False

        if not in_fence:
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append(line)
                continue
        else:
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if (
                    marker[0] == fence_char
                    and len(marker) >= fence_len
                    and line.strip() == marker
                ):
                    in_fence = False
            out_lines.append(line)
            continue

        cleaned, opened_multiline = _strip_comments_from_line(line)
        if opened_multiline:
            in_comment = True
        out_lines.append(cleaned)

    return "\n".join(out_lines)


def extract_markdown_anchors(markdown: str) -> set[str]:
    """Extract all valid lowercase anchor targets from a Markdown document."""
    sanitized = _strip_html_comments_outside_fences(markdown)
    anchors: set[str] = set()
    used_slugs: set[str] = set()
    in_fence = False
    fence_char = ""
    fence_len = 0

    lines = sanitized.splitlines()
    for idx, line in enumerate(lines):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif (
                marker[0] == fence_char
                and len(marker) >= fence_len
                and line.strip() == marker
            ):
                in_fence = False
            continue

        if in_fence:
            continue

        for html_match in _HTML_ID_RE.finditer(line):
            anchors.add(html_match.group(1).strip().lower())

        heading_text: str | None = None
        atx_match = _ATX_HEADING_RE.match(line)
        if atx_match:
            heading_text = atx_match.group(2)
        elif (
            idx + 1 < len(lines)
            and line.strip()
            and not _SETEXT_NON_PARAGRAPH_RE.match(line)
            and _SETEXT_UNDERLINE_RE.match(lines[idx + 1])
        ):
            heading_text = line.strip()

        if heading_text is not None:
            base = github_slugify(heading_text)
            if not base:
                continue
            slug = base
            if slug in used_slugs:
                suffix = 1
                while f"{base}-{suffix}" in used_slugs:
                    suffix += 1
                slug = f"{base}-{suffix}"
            used_slugs.add(slug)
            anchors.add(slug)

    return anchors


class RepoSnapshot:
    """Read-only view of a repository at either the working tree or a git ref."""

    def __init__(self, repo_root: Path, git_ref: str | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.git_ref = git_ref
        self._anchor_cache: dict[str, set[str]] = {}
        self._entries: dict[
            str, str
        ] = {}  # rel_path -> mode ("100644", "120000", "160000", ...)
        self._dirs: set[str] = {""}
        self._symlink_cache: dict[str, str] = {}

        if git_ref is not None:
            self._load_git_tree(git_ref)

    def _load_git_tree(self, git_ref: str) -> None:
        proc = subprocess.run(
            ["git", "-C", str(self.repo_root), "ls-tree", "-r", "-z", git_ref],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to read git tree for ref {git_ref!r}: {err}")

        for record in proc.stdout.split(b"\x00"):
            if not record:
                continue
            meta, _, path_bytes = record.partition(b"\t")
            mode = meta.decode("ascii", errors="replace").split(" ", 1)[0]
            rel_path = path_bytes.decode("utf-8", errors="surrogateescape")
            self._entries[rel_path] = mode
            parent = posixpath.dirname(rel_path)
            while parent and parent not in self._dirs:
                self._dirs.add(parent)
                parent = posixpath.dirname(parent)

    def _read_git_blob(self, rel_path: str) -> bytes:
        assert self.git_ref is not None
        spec = f"{self.git_ref}:{rel_path}"
        proc = subprocess.run(
            ["git", "-C", str(self.repo_root), "show", spec],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to read git blob {spec!r}: {err}")
        return proc.stdout

    def _read_symlink_target_git(self, rel_path: str) -> str:
        target = self._symlink_cache.get(rel_path)
        if target is None:
            # Preserve exact symlink bytes (do not strip trailing whitespace).
            target = self._read_git_blob(rel_path).decode(
                "utf-8", errors="surrogateescape"
            )
            self._symlink_cache[rel_path] = target
        return target

    def resolve_web(self, rel_path: str) -> tuple[str | None, str | None, str | None]:
        """Lookup *rel_path* using GitHub web/raw tree semantics (no symlink traversal).

        Returns ``(kind, norm_path, error_reason)`` where *kind* is one of
        ``"file"``, ``"symlink"``, ``"dir"``, or ``None``.
        """
        norm = _normalize_rel_path(rel_path)
        if norm is None:
            return None, None, f"path not found: {rel_path}"

        parts = norm.split("/")
        if ".git" in parts:
            return None, None, f"path not found: {rel_path}"

        if self.git_ref is not None:
            cur = ""
            for idx, part in enumerate(parts):
                cur = f"{cur}/{part}" if cur else part
                is_last = idx == len(parts) - 1
                mode = self._entries.get(cur)
                if not is_last:
                    if mode == "120000":
                        return (
                            None,
                            None,
                            f"path traverses symlink '{cur}' (GitHub returns 404 for symlinked directories)",
                        )
                    if cur not in self._dirs:
                        return None, None, f"path not found: {rel_path}"
                else:
                    if cur in self._dirs:
                        return "dir", cur, None
                    if mode == "120000":
                        return "symlink", cur, None
                    if mode is not None:
                        return "file", cur, None
                    return None, None, f"path not found: {rel_path}"
            return None, None, f"path not found: {rel_path}"

        # Working-tree mode: inspect each component without following symlinks.
        cur_path = self.repo_root
        prefix_parts: list[str] = []
        for idx, part in enumerate(parts):
            cur_path = cur_path / part
            prefix_parts.append(part)
            is_last = idx == len(parts) - 1
            if not is_last:
                if cur_path.is_symlink():
                    prefix = "/".join(prefix_parts)
                    return (
                        None,
                        None,
                        f"path traverses symlink '{prefix}' (GitHub returns 404 for symlinked directories)",
                    )
                if not cur_path.is_dir():
                    return None, None, f"path not found: {rel_path}"
            else:
                if cur_path.is_symlink():
                    return "symlink", norm, None
                if cur_path.is_dir():
                    return "dir", norm, None
                if cur_path.is_file():
                    return "file", norm, None
                return None, None, f"path not found: {rel_path}"
        return None, None, f"path not found: {rel_path}"

    def resolve_checkout(self, rel_path: str) -> tuple[str | None, str | None]:
        """Resolve *rel_path* allowing in-repo symlinks (for checkout consumers like pip)."""
        cleaned = rel_path.strip("/")
        if not cleaned or rel_path.startswith("/"):
            return None, None

        if self.git_ref is not None:
            return self._resolve_git_path_with_symlinks(cleaned)

        if ".git" in [p for p in cleaned.split("/") if p]:
            return None, None
        candidate = self.repo_root / cleaned
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            return None, None
        try:
            rel_obj = resolved.relative_to(self.repo_root)
        except ValueError:
            return None, None
        rel_resolved = "" if rel_obj == Path(".") else rel_obj.as_posix()
        if rel_resolved and ".git" in rel_resolved.split("/"):
            return None, None
        if resolved.is_dir():
            return "dir", rel_resolved
        if resolved.is_file():
            return "file", rel_resolved
        return None, None

    def _resolve_git_path_with_symlinks(
        self, rel_path: str
    ) -> tuple[str | None, str | None]:
        """Resolve POSIX path segments left-to-right, expanding symlinks before collapsing ``..``."""
        queue: list[str] = [p for p in rel_path.split("/") if p]
        resolved: list[str] = []
        expansions = 0

        while queue:
            part = queue.pop(0)
            if part == ".":
                continue
            if part == "..":
                if not resolved:
                    return None, None
                resolved.pop()
                continue
            if part == ".git":
                return None, None

            resolved.append(part)
            cur = "/".join(resolved)
            mode = self._entries.get(cur)
            if mode == "120000":
                expansions += 1
                if expansions > MAX_SYMLINK_DEPTH:
                    return None, None
                target = self._read_symlink_target_git(cur)
                if not target or target.startswith("/"):
                    return None, None
                resolved.pop()
                target_parts = [p for p in target.split("/") if p]
                queue = target_parts + queue
            elif queue and cur not in self._dirs:
                return None, None

        cur = "/".join(resolved)
        if not cur:
            return "dir", ""
        if cur in self._dirs:
            return "dir", cur
        if cur in self._entries:
            return "file", cur
        return None, None

    def read_text(self, resolved_rel_path: str) -> str:
        if self.git_ref is not None:
            return self._read_git_blob(resolved_rel_path).decode(
                "utf-8", errors="replace"
            )
        return (self.repo_root / resolved_rel_path).read_text(
            encoding="utf-8", errors="replace"
        )

    def get_anchors(self, resolved_rel_path: str) -> set[str]:
        cached = self._anchor_cache.get(resolved_rel_path)
        if cached is not None:
            return cached
        anchors = extract_markdown_anchors(self.read_text(resolved_rel_path))
        self._anchor_cache[resolved_rel_path] = anchors
        return anchors

    def find_dir_readme(self, resolved_dir: str) -> str | None:
        """Return the real README.md inside *resolved_dir* (no symlink traversal)."""
        for name in ("README.md", "readme.md", "Readme.md"):
            candidate = f"{resolved_dir}/{name}" if resolved_dir else name
            kind, resolved, _ = self.resolve_web(candidate)
            if kind == "file" and resolved is not None:
                return resolved
        return None


def validate_link(link: RepoLink, snapshot: RepoSnapshot) -> BrokenLink | None:
    """Validate *link* against *snapshot*; return ``BrokenLink`` on failure."""
    if link.source_kind == "git_subdir":
        kind, resolved = snapshot.resolve_checkout(link.rel_path)
        if kind is None or resolved is None:
            return BrokenLink(link, f"path not found: {link.rel_path}")
        if kind != "dir":
            return BrokenLink(link, f"expected directory, found file: {link.rel_path}")
        return None

    kind, resolved, err = snapshot.resolve_web(link.rel_path)
    if kind is None or resolved is None:
        return BrokenLink(link, err or f"path not found: {link.rel_path}")

    if link.target_kind == "file" and kind == "dir":
        return BrokenLink(link, f"expected file, found directory: {link.rel_path}")
    if link.target_kind == "dir" and kind != "dir":
        return BrokenLink(link, f"expected directory, found {kind}: {link.rel_path}")

    if link.anchor:
        anchor_target = link.anchor.lower()
        md_file: str | None = None
        if kind == "dir":
            md_file = snapshot.find_dir_readme(resolved)
            if md_file is None:
                return BrokenLink(
                    link, f"anchor #{link.anchor} requires README.md in {link.rel_path}"
                )
        elif kind == "symlink":
            return BrokenLink(
                link,
                f"anchor #{link.anchor} cannot resolve on symlink blob: {link.rel_path}",
            )
        elif resolved.lower().endswith((".md", ".markdown")):
            md_file = resolved

        if md_file is not None:
            anchors = snapshot.get_anchors(md_file)
            if anchor_target not in anchors:
                return BrokenLink(link, f"anchor #{link.anchor} not found in {md_file}")

    return None


def validate_links(links: list[RepoLink], snapshot: RepoSnapshot) -> list[BrokenLink]:
    """Validate all *links* against *snapshot*."""
    broken: list[BrokenLink] = []
    for link in links:
        failure = validate_link(link, snapshot)
        if failure is not None:
            broken.append(failure)
    return broken


def _escape_gha(msg: str) -> str:
    return msg.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _format_md_code_cell(text: str) -> str:
    """Format *text* as a literal GFM table cell code span without altering URLs or paths."""
    flat = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    longest_run = max((len(m.group(0)) for m in re.finditer(r"`+", flat)), default=0)
    fence = "`" * (longest_run + 1)
    if (
        flat.startswith("`")
        or flat.endswith("`")
        or (flat.startswith(" ") and flat.endswith(" ") and flat.strip())
    ):
        return f"{fence} {flat} {fence}"
    return f"{fence}{flat}{fence}"


def _emit_annotation(level: Literal["error", "warning"], title: str, msg: str) -> None:
    print(f"::{level} title={_escape_gha(title)}::{_escape_gha(msg)}")


def _render_broken_table(items: list[BrokenLink]) -> list[str]:
    lines = [
        "| Model Card | Branch | Link | Reason |",
        "| --- | --- | --- | --- |",
    ]
    for item in items:
        model = _format_md_code_cell(item.link.model_id)
        branch = _format_md_code_cell(item.link.card_branch)
        url = _format_md_code_cell(item.link.url)
        reason = _format_md_code_cell(item.reason)
        lines.append(f"| {model} | {branch} | {url} | {reason} |")
    return lines


def format_step_summary(
    *,
    target_repo: str,
    cards_scanned: int,
    links_checked: int,
    newly_broken: list[BrokenLink],
    preexisting_broken: list[BrokenLink],
    fixed_count: int,
    base_ref: str | None,
    warn_only: bool = False,
) -> str:
    """Format a Markdown report suitable for ``$GITHUB_STEP_SUMMARY``."""
    lines = [
        f"## HuggingFace Model Card Link Check (`{target_repo}`)",
        "",
        f"- **Model cards scanned:** {cards_scanned}",
        f"- **Target links validated:** {links_checked}",
    ]
    if base_ref:
        lines.append(f"- **Comparison base:** `{base_ref}`")
        lines.append(f"- **Newly broken links (blocking):** {len(newly_broken)}")
        lines.append(
            f"- **Pre-existing broken links (warning):** {len(preexisting_broken)}"
        )
        if fixed_count:
            lines.append(
                f"- **Pre-existing broken links fixed by this PR:** {fixed_count}"
            )
    elif warn_only:
        lines.append(f"- **Broken links (warn-only):** {len(preexisting_broken)}")
    else:
        lines.append(f"- **Broken links:** {len(newly_broken)}")

    if newly_broken:
        heading = "### Newly broken links" if base_ref else "### Broken links"
        lines.extend(["", f"{heading} ({len(newly_broken)})", ""])
        lines.extend(_render_broken_table(newly_broken))

    if preexisting_broken:
        heading = (
            "### Pre-existing broken links (already broken on base branch)"
            if base_ref
            else "### Broken links (warn-only)"
        )
        lines.extend(["", f"{heading} ({len(preexisting_broken)})", ""])
        lines.extend(_render_broken_table(preexisting_broken))

    if not newly_broken and not preexisting_broken:
        lines.extend(["", "All validated HuggingFace model card links are healthy."])

    return "\n".join(lines) + "\n"


def _parse_local_card_name(stem: str) -> tuple[str, str]:
    """Parse ``<model_id>[@<branch>]`` from a local ``--cards-dir`` filename stem."""
    if "@" in stem:
        model_part, branch = stem.rsplit("@", 1)
        return model_part, branch or "main"
    return stem, "main"


def _load_cards_from_dir(cards_dir: Path) -> list[tuple[str, str, str]]:
    """Load local Markdown fixtures from *cards_dir* for offline testing."""
    cards: list[tuple[str, str, str]] = []
    for md_file in sorted(cards_dir.glob("*.md")):
        model_id, branch = _parse_local_card_name(md_file.stem)
        cards.append((model_id, branch, md_file.read_text(encoding="utf-8")))
    return cards


def _parse_branches(raw_branches: str) -> list[str]:
    branches: list[str] = []
    for item in raw_branches.split(","):
        branch = item.strip()
        if branch and branch not in branches:
            branches.append(branch)
    return branches or ["main"]


def _fetch_all_cards(
    models: list[str],
    *,
    branches: list[str],
    token: str | None,
    timeout: float,
    retries: int,
    max_workers: int,
) -> tuple[list[tuple[str, str, str]], int]:
    """Fetch README.md for all ``(model_id, branch)`` pairs in parallel.

    Returns ``(cards, missing_404_count)``.
    """
    cards: list[tuple[str, str, str]] = []
    missing_404 = 0
    jobs = [(model_id, branch) for model_id in models for branch in branches]

    def _worker(job: tuple[str, str]) -> tuple[str, str, str | None]:
        model_id, branch = job
        return (
            model_id,
            branch,
            fetch_hf_model_card(
                model_id,
                branch=branch,
                token=token,
                timeout=timeout,
                retries=retries,
            ),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {pool.submit(_worker, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            model_id, branch, content = future.result()
            if content is not None:
                cards.append((model_id, branch, content))
            else:
                missing_404 += 1

    cards.sort(key=lambda item: (item[0], item[1]))
    return cards, missing_404


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate HuggingFace model card links pointing into a Cosmos GitHub repo.",
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Target GitHub repository in 'owner/repo' form (e.g. NVIDIA/cosmos-framework).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Path to the local checkout of the target repository (default: cwd).",
    )
    parser.add_argument(
        "--head-ref",
        default=None,
        help="Git ref to validate instead of the working tree (e.g. HEAD).",
    )
    parser.add_argument(
        "--default-branch",
        default="main",
        help="Repository branch name matched in GitHub URLs (default: main).",
    )
    parser.add_argument(
        "--hf-author",
        default="nvidia",
        help="HuggingFace Hub author/organization to scan (default: nvidia).",
    )
    parser.add_argument(
        "--hf-prefix",
        default="Cosmos3",
        help="Case-insensitive model name prefix under --hf-author (default: Cosmos3).",
    )
    parser.add_argument(
        "--card-branches",
        default="main,fp8",
        help="Comma-separated HuggingFace model card branches to fetch (default: main,fp8).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Explicit HuggingFace model IDs to check instead of Hub discovery.",
    )
    parser.add_argument(
        "--cards-dir",
        type=Path,
        default=None,
        help="Read local *.md model cards from this directory instead of querying HuggingFace.",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help=(
            "Git ref of the PR base commit. When set, only links newly broken relative "
            "to --base-ref fail CI; pre-existing broken links emit warnings."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any broken link (default when --base-ref is not provided).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Never fail on broken links (emit warnings instead; Hub outages still exit 2).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP request timeout in seconds (default: 20).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Max HTTP retry attempts on transient 429/5xx/network errors (default: 3).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel workers for fetching model cards (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if "/" not in args.repo:
        print(
            f"ERROR: --repo must be in 'owner/repo' format, got: {args.repo!r}",
            file=sys.stderr,
        )
        return 2

    token = os.environ.get("HF_TOKEN") or None
    branches = _parse_branches(args.card_branches)

    try:
        if args.cards_dir is not None:
            cards = _load_cards_from_dir(args.cards_dir)
            missing_404 = 0
            if not cards:
                raise HubFetchError(
                    f"No *.md model card files found in {args.cards_dir}"
                )
        else:
            models = (
                list(args.models)
                if args.models
                else discover_hf_models(
                    author=args.hf_author,
                    prefix=args.hf_prefix,
                    token=token,
                    timeout=args.timeout,
                    retries=args.retries,
                )
            )
            if not models:
                raise HubFetchError(
                    f"No HuggingFace models discovered for author={args.hf_author!r}, prefix={args.hf_prefix!r}"
                )
            cards, missing_404 = _fetch_all_cards(
                models,
                branches=branches,
                token=token,
                timeout=args.timeout,
                retries=args.retries,
                max_workers=args.workers,
            )
            if not cards:
                raise HubFetchError(
                    f"Discovered {len(models)} HuggingFace model(s) across branches {branches}, "
                    f"but fetched 0 README.md cards (404s={missing_404})."
                )
    except HubFetchError as exc:
        _emit_annotation("error", "HuggingFace Hub fetch failed", str(exc))
        return 2

    all_links: list[RepoLink] = []
    for model_id, branch, md in cards:
        all_links.extend(
            extract_repo_links(
                md,
                model_id=model_id,
                target_repo=args.repo,
                card_branch=branch,
                default_branch=args.default_branch,
            )
        )

    head_snapshot = RepoSnapshot(args.repo_root, git_ref=args.head_ref)
    head_broken = validate_links(all_links, head_snapshot)

    newly_broken: list[BrokenLink] = []
    preexisting_broken: list[BrokenLink] = []
    fixed_count = 0

    if args.base_ref and not args.strict:
        base_snapshot = RepoSnapshot(args.repo_root, git_ref=args.base_ref)
        base_broken_ids = {
            b.link.identity for b in validate_links(all_links, base_snapshot)
        }
        head_broken_ids = {b.link.identity for b in head_broken}
        fixed_count = len(base_broken_ids - head_broken_ids)
        for item in head_broken:
            if item.link.identity in base_broken_ids:
                preexisting_broken.append(item)
            else:
                newly_broken.append(item)
    elif args.warn_only:
        preexisting_broken = head_broken
    else:
        newly_broken = head_broken

    summary_md = format_step_summary(
        target_repo=args.repo,
        cards_scanned=len(cards),
        links_checked=len(all_links),
        newly_broken=newly_broken,
        preexisting_broken=preexisting_broken,
        fixed_count=fixed_count,
        base_ref=args.base_ref if (args.base_ref and not args.strict) else None,
        warn_only=args.warn_only,
    )

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write(summary_md)

    print(
        f"Scanned {len(cards)} HuggingFace model card(s) (missing_404={missing_404}), "
        f"validated {len(all_links)} link(s) targeting {args.repo} "
        f"(errors={len(newly_broken)}, preexisting_warnings={len(preexisting_broken)}, fixed={fixed_count})."
    )
    for item in preexisting_broken:
        label = "[pre-existing] " if (args.base_ref and not args.strict) else ""
        _emit_annotation(
            "warning",
            "Pre-existing broken HF model card link"
            if (args.base_ref and not args.strict)
            else "Broken HF model card link (warn-only)",
            f"{label}{item.link.model_id} ({item.link.card_branch}): {item.link.url} -> {item.reason}",
        )
    for item in newly_broken:
        _emit_annotation(
            "error",
            "Broken HF model card link",
            f"{item.link.model_id} ({item.link.card_branch}): {item.link.url} -> {item.reason}",
        )

    if args.warn_only:
        return 0
    return 1 if newly_broken else 0


if __name__ == "__main__":
    sys.exit(main())
