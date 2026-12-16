# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for .github/scripts/check_hf_model_card_links.py (stdlib-only)."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Self
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_model_card_links as checker


def _run_git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _commit_all(repo: Path, message: str) -> str:
    _run_git(repo, "add", "-A")
    _run_git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-m",
        message,
    )
    return _run_git(repo, "rev-parse", "HEAD")


def _run_main_isolated(argv: list[str], *, summary_file: Path | None = None) -> tuple[int, str, str]:
    """Run ``checker.main`` without leaking annotations or step summaries into CI."""
    env_updates = {"GITHUB_STEP_SUMMARY": str(summary_file) if summary_file else ""}
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with (
        mock.patch.dict(os.environ, env_updates, clear=False),
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
        rc = checker.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


class _FakeHTTPResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class ExtractLinksTests(unittest.TestCase):
    def test_extracts_case_insensitive_blob_tree_raw_and_subdirectory_links(self) -> None:
        md = """
        - **[Skill](https://github.com/NVIDIA/cosmos-framework/blob/main/skills/demo/SKILL.md#Quickstart--Setup)**
        - [Dir](https://github.com/nvidia/Cosmos-Framework/tree/main/packages/cosmos-eval)
        - [HeadBlob](https://github.com/NVIDIA/cosmos-framework/blob/HEAD/docs/guide.md)
        - [HeadRaw](https://raw.githubusercontent.com/NVIDIA/cosmos-framework/HEAD/README.md)
        - [Raw](https://raw.githubusercontent.com/NVIDIA/cosmos-framework/refs/heads/main/README.md)
        - [DoubleEncoded](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/p%2520q.md)
        - ```pip install "git+https://github.com/NVIDIA/cosmos-framework.git#subdirectory=packages/pkg%2B1"```
        - [LineRef](https://github.com/NVIDIA/cosmos-framework/blob/main/README.md#L10-L20)
        - [BareRoot](https://github.com/NVIDIA/cosmos-framework)
        - [OtherBranch](https://github.com/NVIDIA/cosmos-framework/blob/release-1.0/README.md)
        - [PinnedSHA](https://github.com/NVIDIA/cosmos-framework/blob/deadbeefdeadbeefdeadbeefdeadbeefdeadbeef/README.md)
        - [IPv6Unrelated](https://[2001:db8::1]/not-a-repo)
        - [OtherRepo](https://github.com/NVIDIA/cosmos/blob/main/README.md)
        """
        links = checker.extract_repo_links(md, model_id="nvidia/Cosmos3-Nano", target_repo="NVIDIA/cosmos-framework")
        got = {(link.source_kind, link.target_kind, link.rel_path, link.anchor) for link in links}
        self.assertEqual(
            got,
            {
                ("web", "any", "skills/demo/SKILL.md", "Quickstart--Setup"),
                ("web", "any", "packages/cosmos-eval", None),
                ("web", "any", "docs/guide.md", None),
                ("web", "file", "README.md", None),
                ("web", "any", "docs/p%20q.md", None),
                ("git_subdir", "dir", "packages/pkg+1", None),
                ("web", "any", "README.md", None),
            },
        )

    def test_cosmos_target_does_not_match_cosmos_framework_or_cosmos3(self) -> None:
        md = """
        https://github.com/NVIDIA/cosmos-framework/blob/main/README.md
        https://github.com/NVIDIA/cosmos3/blob/main/README.md
        https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference/SKILL.md
        """
        links = checker.extract_repo_links(md, model_id="nvidia/Cosmos3-Nano", target_repo="NVIDIA/cosmos")
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0].rel_path, "skills/cosmos3-inference/SKILL.md")


class MarkdownAnchorTests(unittest.TestCase):
    def test_slugify_inline_code_duplicates_fences_comments_and_frontmatter(self) -> None:
        md = """---
title: Demo Skill
description: Frontmatter line immediately before closing dashes
---

# Quickstart & Setup!

<!--
```markdown
still inside comment
```
## Commented Out Heading
-->

## Using `code_snippet` with _italic_, **bold**, and [GitHub][gh]

- List item before thematic break
---

## Foo

## Foo

## Foo-1

```markdown
## Heading Inside Code Fence
```

Setext Heading
--------------

<a id="custom-html-anchor"></a>
"""
        anchors = checker.extract_markdown_anchors(md)
        self.assertIn("quickstart--setup", anchors)
        self.assertIn("using-code_snippet-with-italic-bold-and-github", anchors)
        self.assertIn("foo", anchors)
        self.assertIn("foo-1", anchors)
        self.assertIn("foo-1-1", anchors)
        self.assertIn("setext-heading", anchors)
        self.assertIn("custom-html-anchor", anchors)
        self.assertNotIn("heading-inside-code-fence", anchors)
        self.assertNotIn("commented-out-heading", anchors)
        self.assertNotIn("list-item-before-thematic-break", anchors)
        self.assertNotIn("description-frontmatter-line-immediately-before-closing-dashes", anchors)

        # Two thematic breaks around a real heading must NOT be treated as YAML frontmatter.
        thematic_md = "---\n\n# Real Heading Between Breaks\n\n---\n"
        self.assertIn("real-heading-between-breaks", checker.extract_markdown_anchors(thematic_md))

        # Literal `<!--` inside inline code must NOT open a comment, and `-->` inside a comment closes it even in backticks.
        code_comment_md = "## Show `<!--` literally\n\n<!-- docs mention the token `-->`\n\n## Next section\n"
        code_comment_anchors = checker.extract_markdown_anchors(code_comment_md)
        self.assertIn("show----literally", code_comment_anchors)
        self.assertIn("next-section", code_comment_anchors)

        # Summary cells render underscores and ampersands verbatim inside code spans.
        summary = checker.format_step_summary(
            target_repo="NVIDIA/cosmos",
            cards_scanned=1,
            links_checked=1,
            newly_broken=[
                checker.BrokenLink(
                    checker.RepoLink(
                        "m",
                        "main",
                        "https://github.com/NVIDIA/cosmos/blob/main/a?x=1&y=2",
                        "any",
                        "web",
                        "docs/_draft_/README.md",
                    ),
                    "path not found: docs/_draft_/README.md",
                )
            ],
            preexisting_broken=[],
            fixed_count=0,
            base_ref=None,
        )
        self.assertIn("`https://github.com/NVIDIA/cosmos/blob/main/a?x=1&y=2`", summary)
        self.assertIn("`path not found: docs/_draft_/README.md`", summary)
        self.assertNotIn("&amp;", summary)


class ValidationAndRegressionModeTests(unittest.TestCase):
    def test_web_links_reject_symlink_directory_traversal_while_git_subdir_allows_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _run_git(repo, "init", "-q")

            (repo / "skills" / "demo").mkdir(parents=True)
            (repo / "skills" / "demo" / "SKILL.md").write_text("# Demo\n\n## Run\n", encoding="utf-8")
            (repo / ".agents" / "skills").mkdir(parents=True)
            os.symlink("../../skills/demo", repo / ".agents" / "skills" / "demo")

            (repo / "packages" / "pkg-real").mkdir(parents=True)
            (repo / "packages" / "pkg-real" / "pyproject.toml").write_text("", encoding="utf-8")
            os.symlink("pkg-real", repo / "packages" / "pkg-link")

            # Symlink with a trailing space, chained `..` across symlink, root `.`, and loop.
            (repo / "dir-space ").mkdir()
            (repo / "dir-space " / "ok.txt").write_text("hi", encoding="utf-8")
            os.symlink("dir-space ", repo / "link-space")
            (repo / "actual" / "deep").mkdir(parents=True)
            (repo / "actual" / "deep" / ".keep").write_text("", encoding="utf-8")
            (repo / "actual" / "pkg").mkdir(parents=True)
            (repo / "actual" / "pkg" / ".keep").write_text("", encoding="utf-8")
            os.symlink("actual/deep", repo / "deep-link")
            os.symlink("deep-link/../pkg", repo / "pkg-through-symlink")
            os.symlink(".", repo / "root-link")
            os.symlink("loop-b", repo / "loop-a")
            os.symlink("loop-a", repo / "loop-b")

            head_sha = _commit_all(repo, "init")

            for ref in (None, head_sha):
                snap = checker.RepoSnapshot(repo, git_ref=ref)
                # GitHub web URL traversing a symlinked directory returns 404 -> must FAIL.
                symlink_web = checker.RepoLink("m", "main", "u1", "any", "web", ".agents/skills/demo/SKILL.md", "run")
                failure = checker.validate_link(symlink_web, snap)
                self.assertIsNotNone(failure)
                assert failure is not None
                self.assertIn("traverses symlink", failure.reason)

                # Canonical path (including /tree/ pointing to a file, which GitHub redirects) -> PASS.
                canonical_web = checker.RepoLink("m", "main", "u2", "any", "web", "skills/demo/SKILL.md", "run")
                self.assertIsNone(checker.validate_link(canonical_web, snap))

                # .git/config must NEVER be accepted even in working-tree mode.
                git_internal = checker.RepoLink("m", "main", "u3", "any", "web", ".git/config")
                self.assertIsNotNone(checker.validate_link(git_internal, snap))

                # pip git#subdirectory traverses symlinks safely in both git and working-tree modes.
                for target in ("packages/pkg-link", "link-space", "pkg-through-symlink", "root-link"):
                    git_subdir_ok = checker.RepoLink("m", "main", f"u-{target}", "dir", "git_subdir", target)
                    self.assertIsNone(checker.validate_link(git_subdir_ok, snap), msg=f"ref={ref}, target={target}")

                # Symlink loop must be reported cleanly as missing, never raise RuntimeError.
                git_subdir_loop = checker.RepoLink("m", "main", "u6", "dir", "git_subdir", "loop-a")
                self.assertIsNotNone(checker.validate_link(git_subdir_loop, snap))

    def test_pr_regression_gate_head_ref_and_multi_branch_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            repo.mkdir()
            _run_git(repo, "init", "-q")

            (repo / "skills" / "demo").mkdir(parents=True)
            (repo / "skills" / "demo" / "SKILL.md").write_text(
                "# Demo\n\n## Existing Section\n\n## Render WSM Controls\n",
                encoding="utf-8",
            )
            (repo / "packages" / "pkg-a").mkdir(parents=True)
            (repo / "packages" / "pkg-a" / "README.md").write_text("# Package A\n", encoding="utf-8")
            base_sha = _commit_all(repo, "base")

            # PR removes packages/pkg-a and drops "## Existing Section".
            (repo / "packages" / "pkg-a" / "README.md").unlink()
            (repo / "packages" / "pkg-a").rmdir()
            (repo / "skills" / "demo" / "SKILL.md").write_text(
                "# Demo\n\n## Render WSM Controls\n",
                encoding="utf-8",
            )
            head_sha = _commit_all(repo, "pr-change")

            cards_dir = tmp_path / "cards"
            cards_dir.mkdir()
            (cards_dir / "nvidia__Cosmos3-Demo@main.md").write_text(
                "https://github.com/NVIDIA/cosmos-framework/blob/main/skills/demo/SKILL.md#render-wsm-controls\n"
                "https://github.com/NVIDIA/cosmos-framework/blob/main/skills/demo/SKILL.md#existing-section\n"
                "https://github.com/NVIDIA/cosmos-framework/blob/main/docs/already_missing.md\n"
                "https://github.com/NVIDIA/cosmos-framework/blob/main/../../etc/passwd\n",
                encoding="utf-8",
            )
            (cards_dir / "nvidia__Cosmos3-Demo@fp8.md").write_text(
                "https://github.com/NVIDIA/cosmos-framework.git#subdirectory=packages/pkg-a\n",
                encoding="utf-8",
            )

            summary_pr = tmp_path / "summary_pr.md"
            rc, out, _ = _run_main_isolated(
                [
                    "--repo",
                    "NVIDIA/cosmos-framework",
                    "--repo-root",
                    str(repo),
                    "--cards-dir",
                    str(cards_dir),
                    "--base-ref",
                    base_sha,
                    "--head-ref",
                    head_sha,
                ],
                summary_file=summary_pr,
            )
            self.assertEqual(rc, 1)
            self.assertIn("::error title=Broken HF model card link::", out)
            summary_text = summary_pr.read_text(encoding="utf-8")
            self.assertIn("### Newly broken links (2)", summary_text)
            self.assertIn("### Pre-existing broken links (already broken on base branch) (2)", summary_text)
            self.assertIn("`fp8`", summary_text)

            # Strict mode fails on all 4 broken links.
            summary_strict = tmp_path / "summary_strict.md"
            rc_strict, _, _ = _run_main_isolated(
                [
                    "--repo",
                    "NVIDIA/cosmos-framework",
                    "--repo-root",
                    str(repo),
                    "--cards-dir",
                    str(cards_dir),
                    "--head-ref",
                    head_sha,
                    "--strict",
                ],
                summary_file=summary_strict,
            )
            self.assertEqual(rc_strict, 1)
            self.assertIn("### Broken links (4)", summary_strict.read_text(encoding="utf-8"))

            # Warn-only mode labels findings cleanly and exits 0.
            summary_warn = tmp_path / "summary_warn.md"
            rc_warn, _, _ = _run_main_isolated(
                [
                    "--repo",
                    "NVIDIA/cosmos-framework",
                    "--repo-root",
                    str(repo),
                    "--cards-dir",
                    str(cards_dir),
                    "--head-ref",
                    head_sha,
                    "--warn-only",
                ],
                summary_file=summary_warn,
            )
            self.assertEqual(rc_warn, 0)
            warn_text = summary_warn.read_text(encoding="utf-8")
            self.assertIn("### Broken links (warn-only) (4)", warn_text)
            self.assertNotIn("already broken on base branch", warn_text)

    def test_tree_link_with_anchor_checks_directory_readme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "guide").mkdir()
            (repo / "guide" / "README.md").write_text("# Guide\n\n## Walkthrough\n", encoding="utf-8")
            snap = checker.RepoSnapshot(repo)
            ok_link = checker.RepoLink("m", "main", "u1", "dir", "web", "guide", "walkthrough")
            bad_link = checker.RepoLink("m", "main", "u2", "dir", "web", "guide", "missing-heading")
            broken = checker.validate_links([ok_link, bad_link], snap)
            self.assertEqual(len(broken), 1)
            self.assertEqual(broken[0].link.url, "u2")


class HubDiscoveryAndSecurityTests(unittest.TestCase):
    def test_discover_paginates_filters_private_and_retries_503(self) -> None:
        calls: list[str] = []

        def fake_open(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            calls.append(req.full_url)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    503,
                    "Service Unavailable",
                    hdrs={"Retry-After": "1"},
                    fp=io.BytesIO(b""),
                )
            if "cursor=p2" not in req.full_url:
                body = json.dumps(
                    [
                        {"id": "nvidia/Cosmos3-Nano", "private": False},
                        {"id": "nvidia/Cosmos3-Secret", "private": True},
                        {"id": "nvidia/Other-Model", "private": False},
                    ]
                ).encode("utf-8")
                return _FakeHTTPResponse(
                    body,
                    headers={"Link": '<https://huggingface.co/api/models?cursor=p2>; rel="next"'},
                )
            body = json.dumps([{"id": "nvidia/Cosmos3-Super", "private": False}]).encode("utf-8")
            return _FakeHTTPResponse(body, headers={})

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open), mock.patch("time.sleep"):
            models = checker.discover_hf_models(author="nvidia", prefix="Cosmos3", retries=3)

        self.assertEqual(models, ["nvidia/Cosmos3-Nano", "nvidia/Cosmos3-Super"])
        self.assertEqual(len(calls), 3)

    def test_rejects_cross_origin_pagination_and_strips_auth_on_redirect(self) -> None:
        def fake_open(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"),
                headers={"Link": '<https://evil.example/next>; rel="next"'},
            )

        with (
            mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open),
            self.assertRaises(checker.HubFetchError),
        ):
            checker.discover_hf_models(author="nvidia", prefix="Cosmos3", token="secret-tok")

        handler = checker._SameOriginAuthRedirectHandler()
        orig_req = urllib.request.Request(
            "https://huggingface.co/nvidia/Cosmos3-Nano/raw/main/README.md",
            headers={"Authorization": "Bearer secret-tok"},
        )
        redirected = handler.redirect_request(
            orig_req,
            io.BytesIO(b""),
            302,
            "Found",
            {},
            "https://cdn.other-domain.example/readme",
        )
        self.assertIsNotNone(redirected)
        assert redirected is not None
        self.assertIsNone(redirected.get_header("Authorization"))

    def test_zero_fetched_cards_returns_exit_code_2(self) -> None:
        def fake_open(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            if "/api/models" in req.full_url:
                return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"))
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b""))

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open):
            rc, out, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--card-branches", "main,fp8", "--retries", "1"]
            )
        self.assertEqual(rc, 2)
        self.assertIn("fetched 0 README.md cards", out)

    def test_hub_network_failure_and_malformed_json_return_exit_code_2(self) -> None:
        def fail_urlopen(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            raise urllib.error.URLError("network unreachable")

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fail_urlopen), mock.patch("time.sleep"):
            rc, _, _ = _run_main_isolated(["--repo", "NVIDIA/cosmos-framework", "--retries", "2"])
        self.assertEqual(rc, 2)

        def bad_json(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(b"not-valid-json")

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=bad_json):
            rc_json, out_json, _ = _run_main_isolated(["--repo", "NVIDIA/cosmos-framework", "--retries", "1"])
        self.assertEqual(rc_json, 2)
        self.assertIn("Malformed JSON", out_json)

        # Discovery 403 and pagination cycles must also exit 2 cleanly (never hang or crash).
        def forbidden(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", hdrs=None, fp=io.BytesIO(b""))

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=forbidden):
            rc_403, out_403, _ = _run_main_isolated(["--repo", "NVIDIA/cosmos-framework", "--retries", "1"])
        self.assertEqual(rc_403, 2)
        self.assertIn("HTTP 403", out_403)

        def self_cycle(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"),
                headers={"Link": f'<{req.full_url}>; rel="next"'},
            )

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=self_cycle):
            rc_cycle, out_cycle, _ = _run_main_isolated(["--repo", "NVIDIA/cosmos-framework", "--retries", "1"])
        self.assertEqual(rc_cycle, 2)
        self.assertIn("pagination cycle", out_cycle)

        # Branch names containing '/' must be percent-encoded as %2F.
        seen_urls: list[str] = []

        def capture_branch_url(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
            seen_urls.append(req.full_url)
            return _FakeHTTPResponse(b"# Card\n")

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=capture_branch_url):
            card = checker.fetch_hf_model_card("nvidia/Cosmos3-Nano", branch="spectralflight/shim")
        self.assertEqual(card, "# Card\n")
        self.assertEqual(
            seen_urls,
            ["https://huggingface.co/nvidia/Cosmos3-Nano/raw/spectralflight%2Fshim/README.md"],
        )

        # Empty --cards-dir exits 2 rather than reporting healthy (even with --warn-on-hf-unavailable).
        with tempfile.TemporaryDirectory() as empty_dir:
            rc_empty, _, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--cards-dir", empty_dir, "--warn-on-hf-unavailable"]
            )
        self.assertEqual(rc_empty, 2)

    def test_warn_on_hf_unavailable_skips_total_outage_but_blocks_confirmed_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            repo.mkdir()
            _run_git(repo, "init", "-q")
            (repo / "docs").mkdir()
            (repo / "docs" / "good.md").write_text("# Good\n", encoding="utf-8")
            (repo / "docs" / "removed.md").write_text("# Removed\n", encoding="utf-8")
            base_sha = _commit_all(repo, "base")

            (repo / "docs" / "removed.md").unlink()
            head_sha = _commit_all(repo, "drop-file")

            # 1. Total discovery outage with --warn-on-hf-unavailable -> warn & exit 0 (strict still exits 2).
            def fail_all(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(b""))

            summary_skip = tmp_path / "summary_skip.md"
            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fail_all), mock.patch("time.sleep"):
                rc_pr, out_pr, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--retries",
                        "2",
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_skip,
                )
                rc_strict, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--strict",
                        "--retries",
                        "2",
                    ]
                )
            self.assertEqual(rc_pr, 0)
            self.assertIn("::warning title=HuggingFace Hub unavailable — validation skipped::", out_pr)
            skip_md = summary_skip.read_text(encoding="utf-8")
            self.assertIn("Skipped (HuggingFace Hub unavailable after retries)", skip_md)
            self.assertEqual(rc_strict, 2)

            # 2. Partial outage: card A succeeds with a CONFIRMED regression, card B fails with 503 -> MUST exit 1!
            def partial_with_regression(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(
                        json.dumps([{"id": "nvidia/Cosmos3-A"}, {"id": "nvidia/Cosmos3-B"}]).encode("utf-8")
                    )
                if "Cosmos3-A/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/removed.md\n")
                if "Cosmos3-B/raw/main/README.md" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(b""))
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            summary_partial_fail = tmp_path / "summary_partial_fail.md"
            with (
                mock.patch.object(checker._HTTP_OPENER, "open", side_effect=partial_with_regression),
                mock.patch("time.sleep"),
            ):
                rc_reg, out_reg, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--card-branches",
                        "main",
                        "--retries",
                        "1",
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_partial_fail,
                )
            self.assertEqual(rc_reg, 1)
            self.assertIn("::error title=Broken HF model card link::", out_reg)
            self.assertIn("::warning title=HuggingFace Hub unavailable — partial validation skipped::", out_reg)

            # 3. Partial outage with NO broken links among fetched cards -> warn & exit 0 (never falsely claims full health).
            def partial_healthy(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(
                        json.dumps([{"id": "nvidia/Cosmos3-A"}, {"id": "nvidia/Cosmos3-B"}]).encode("utf-8")
                    )
                if "Cosmos3-A/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/good.md\n")
                if "Cosmos3-B/raw/main/README.md" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(b""))
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            summary_partial_ok = tmp_path / "summary_partial_ok.md"
            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=partial_healthy), mock.patch("time.sleep"):
                rc_ok, out_ok, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--card-branches",
                        "main",
                        "--retries",
                        "2",
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_partial_ok,
                )
            self.assertEqual(rc_ok, 0)
            self.assertIn("::warning title=HuggingFace Hub unavailable — partial validation skipped::", out_ok)
            partial_md = summary_partial_ok.read_text(encoding="utf-8")
            self.assertIn("Partial (HuggingFace Hub unavailable after retries)", partial_md)
            self.assertNotIn("All validated HuggingFace model card links are healthy.", partial_md)

            # 4. All-404 card fetches (no Hub outage) still exit 2 even with --warn-on-hf-unavailable.
            def all_404(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-A"}]).encode("utf-8"))
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=all_404):
                rc_404, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--card-branches",
                        "main",
                        "--retries",
                        "1",
                        "--warn-on-hf-unavailable",
                    ]
                )
            self.assertEqual(rc_404, 2)

            # 5. Cross-origin pagination URL is a security error (exit 2), NOT skipped by --warn-on-hf-unavailable.
            def cross_origin(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                return _FakeHTTPResponse(
                    json.dumps([{"id": "nvidia/Cosmos3-A"}]).encode("utf-8"),
                    headers={"Link": '<https://evil.example/next>; rel="next"'},
                )

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=cross_origin):
                rc_sec, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--warn-on-hf-unavailable",
                    ]
                )
            self.assertEqual(rc_sec, 2)

            # 6. Pagination outage on page 2 MUST preserve page 1 models and still block confirmed regressions!
            def page2_outage(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url and "cursor=p2" not in req.full_url:
                    return _FakeHTTPResponse(
                        json.dumps([{"id": "nvidia/Cosmos3-Page1"}]).encode("utf-8"),
                        headers={"Link": '<https://huggingface.co/api/models?cursor=p2>; rel="next"'},
                    )
                if "cursor=p2" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", hdrs={}, fp=io.BytesIO(b""))
                if "Cosmos3-Page1/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/removed.md\n")
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=page2_outage), mock.patch("time.sleep"):
                rc_p2, out_p2, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--card-branches",
                        "main",
                        "--retries",
                        "2",
                        "--warn-on-hf-unavailable",
                    ]
                )
            self.assertEqual(rc_p2, 1)
            self.assertIn("::error title=Broken HF model card link::", out_p2)
            self.assertIn("::warning title=HuggingFace Hub unavailable — partial validation skipped::", out_p2)

            # 7. Permanent HTTP 4xx errors (400/404 on discovery, 422 on collection) stay fatal (exit 2)
            #    even when --warn-on-hf-unavailable is set!
            for code in (400, 404):

                def perm_discovery_err(
                    req: urllib.request.Request, timeout: float = 0, err_code: int = code
                ) -> _FakeHTTPResponse:
                    raise urllib.error.HTTPError(req.full_url, err_code, "Bad Request", hdrs={}, fp=io.BytesIO(b""))

                with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=perm_discovery_err):
                    rc_perm, _, _ = _run_main_isolated(
                        [
                            "--repo",
                            "NVIDIA/cosmos-framework",
                            "--repo-root",
                            str(repo),
                            "--head-ref",
                            head_sha,
                            "--warn-on-hf-unavailable",
                        ]
                    )
                self.assertEqual(rc_perm, 2, msg=f"HTTP {code} must stay fatal")

            def collection_422(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-A"}]).encode("utf-8"))
                if "/api/collections/" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 422, "Unprocessable Entity", hdrs={}, fp=io.BytesIO(b""))
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=collection_422):
                rc_422, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--hf-collection",
                        "nvidia/bad-col",
                        "--warn-on-hf-unavailable",
                    ]
                )
            self.assertEqual(rc_422, 2)

            # 8. Truncated HTTP response (http.client.IncompleteRead) is retried and handled as HubUnavailableError.
            class _TruncatedResponse(_FakeHTTPResponse):
                def read(self) -> bytes:
                    raise http.client.IncompleteRead(b"partial")

            trunc_calls = 0

            def truncated_once(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                nonlocal trunc_calls
                trunc_calls += 1
                if trunc_calls == 1:
                    return _TruncatedResponse(b"")
                return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-A"}]).encode("utf-8"))

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=truncated_once), mock.patch("time.sleep"):
                models = checker.discover_hf_models(author="nvidia", prefix="Cosmos3", retries=2)
            self.assertEqual(models, ["nvidia/Cosmos3-A"])
            self.assertEqual(trunc_calls, 2)

            def always_truncated(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                return _TruncatedResponse(b"")

            summary_trunc = tmp_path / "summary_trunc.md"
            with (
                mock.patch.object(checker._HTTP_OPENER, "open", side_effect=always_truncated),
                mock.patch("time.sleep"),
            ):
                rc_trunc, out_trunc, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--retries",
                        "2",
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_trunc,
                )
            self.assertEqual(rc_trunc, 0)
            self.assertIn("::warning title=HuggingFace Hub unavailable — validation skipped::", out_trunc)
            self.assertIn(
                "Skipped (HuggingFace Hub unavailable after retries)", summary_trunc.read_text(encoding="utf-8")
            )

            # 9. --hub-budget enforces a bounded deadline so slow 503+Retry-After loops cannot time out the CI job,
            #    while still validating already-fetched cards and reporting skipped cards cleanly.
            now = [1000.0]

            def fake_monotonic() -> float:
                return now[0]

            def budget_exhausting_hub(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(
                        json.dumps([{"id": "nvidia/Cosmos3-A"}, {"id": "nvidia/Cosmos3-B"}]).encode("utf-8")
                    )
                if "Cosmos3-A/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/good.md\n")
                if "Cosmos3-B/raw/main/README.md" in req.full_url:
                    now[0] += 15.0
                    raise urllib.error.HTTPError(
                        req.full_url,
                        503,
                        "Service Unavailable",
                        hdrs={"Retry-After": "30"},
                        fp=io.BytesIO(b""),
                    )
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            sleep_calls: list[float] = []
            summary_budget = tmp_path / "summary_budget.md"
            with (
                mock.patch.object(checker._HTTP_OPENER, "open", side_effect=budget_exhausting_hub),
                mock.patch("time.monotonic", side_effect=fake_monotonic),
                mock.patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)),
            ):
                rc_budget, out_budget, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--card-branches",
                        "main",
                        "--workers",
                        "1",
                        "--retries",
                        "3",
                        "--hub-budget",
                        "20",
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_budget,
                )
            self.assertEqual(rc_budget, 0)
            self.assertEqual(sleep_calls, [])
            self.assertIn("time budget exhausted", out_budget)
            budget_md = summary_budget.read_text(encoding="utf-8")
            self.assertIn("Partial (HuggingFace Hub time budget exhausted)", budget_md)
            self.assertNotIn("after retries", budget_md)

            # 10. Real loopback slow-stream HTTP server (1 byte every 70ms) MUST abort at the wall-clock deadline!
            class _SlowDripHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    self.send_response(200)
                    self.send_header("Content-Length", "12")
                    self.end_headers()
                    for _ in range(12):
                        try:
                            self.wfile.write(b"a")
                            self.wfile.flush()
                        except OSError:
                            return
                        time.sleep(0.07)

                def log_message(self, format: str, *args: object) -> None:
                    return None

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowDripHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                t0 = time.monotonic()
                with self.assertRaises(checker.HubUnavailableError) as slow_exc:
                    checker._http_get(
                        f"http://127.0.0.1:{port}/slow",
                        timeout=5.0,
                        retries=2,
                        deadline=t0 + 0.18,
                    )
                elapsed = time.monotonic() - t0
                self.assertTrue(slow_exc.exception.budget_exhausted)
                self.assertLess(elapsed, 0.5, msg=f"Slow-stream read exceeded deadline: {elapsed:.3f}s")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)

            # 11. Truncated fixed-length HTTP body (premature EOF with deadline) MUST raise IncompleteRead / retry
            #     and NEVER silently pass a truncated card as healthy!
            class _TruncatedFixedLengthHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    self.send_response(200)
                    self.send_header("Content-Length", "200")
                    self.end_headers()
                    self.wfile.write(b"# Healthy\n")
                    self.wfile.flush()

                def log_message(self, format: str, *args: object) -> None:
                    return None

            trunc_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedFixedLengthHandler)
            trunc_port = trunc_server.server_address[1]
            trunc_thread = threading.Thread(target=trunc_server.serve_forever, daemon=True)
            trunc_thread.start()
            try:
                with self.assertRaises(checker.HubUnavailableError) as trunc_exc:
                    checker._http_get(
                        f"http://127.0.0.1:{trunc_port}/truncated",
                        timeout=5.0,
                        retries=2,
                        backoff_base=0.01,
                        deadline=time.monotonic() + 5.0,
                    )
                self.assertEqual(trunc_exc.exception.outage_kind, "retries_exhausted")
            finally:
                trunc_server.shutdown()
                trunc_server.server_close()
                trunc_thread.join(timeout=2.0)

            # 12. Slow-drip response headers MUST abort at the wall-clock deadline AND the CLI subprocess itself
            #     must exit promptly (daemon worker threads must not block interpreter shutdown).
            class _SlowHeadersHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    try:
                        self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                        self.wfile.flush()
                        for i in range(12):
                            time.sleep(0.1)
                            self.wfile.write(f"X-Drip-{i}: 1\r\n".encode("ascii"))
                            self.wfile.flush()
                        self.wfile.write(b"Content-Length: 2\r\n\r\n[]")
                        self.wfile.flush()
                    except OSError:
                        return

                def log_message(self, format: str, *args: object) -> None:
                    return None

            hdr_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHeadersHandler)
            hdr_port = hdr_server.server_address[1]
            hdr_thread = threading.Thread(target=hdr_server.serve_forever, daemon=True)
            hdr_thread.start()
            try:
                script_dir = str(Path(__file__).resolve().parent)
                sub_summary = tmp_path / "summary_slow_headers.md"
                sub_code = (
                    f"import sys; sys.path.insert(0, {script_dir!r}); "
                    "import check_hf_model_card_links as c; "
                    f"c.HF_API_BASE = 'http://127.0.0.1:{hdr_port}'; "
                    "c.HF_ORIGIN = ('http', '127.0.0.1:"
                    f"{hdr_port}'); "
                    "sys.exit(c.main(["
                    f"'--repo', 'NVIDIA/cosmos-framework', '--repo-root', {str(repo)!r}, "
                    f"'--head-ref', {head_sha!r}, '--base-ref', {base_sha!r}, "
                    "'--models', 'nvidia/Cosmos3-Slow', '--card-branches', 'main', "
                    "'--hub-budget', '0.2', '--retries', '2', '--warn-on-hf-unavailable']))"
                )
                sub_env = dict(os.environ, GITHUB_STEP_SUMMARY=str(sub_summary))
                t0 = time.monotonic()
                proc = subprocess.run(
                    [sys.executable, "-c", sub_code],
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                sub_elapsed = time.monotonic() - t0
                self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
                self.assertLess(sub_elapsed, 0.8, msg=f"CLI subprocess hung at exit: {sub_elapsed:.3f}s")
                hdr_md = sub_summary.read_text(encoding="utf-8")
                self.assertIn("Skipped (HuggingFace Hub time budget exhausted)", hdr_md)
                self.assertNotIn("after retries", hdr_md)
            finally:
                hdr_server.shutdown()
                hdr_server.server_close()
                hdr_thread.join(timeout=2.0)

            # 12b. Chunked-body discovery dripping a chunk-size line must ALSO abort promptly at --hub-budget
            #      without blocking the deadline thread on BufferedReader.close()!
            class _SlowChunkedDiscoveryHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    try:
                        self.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        self.wfile.flush()
                        for ch in b"0000000000000002":
                            time.sleep(0.06)
                            self.wfile.write(bytes([ch]))
                            self.wfile.flush()
                        self.wfile.write(b"\r\n[]\r\n0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        return

                def log_message(self, format: str, *args: object) -> None:
                    return None

            chunk_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowChunkedDiscoveryHandler)
            chunk_port = chunk_server.server_address[1]
            chunk_thread = threading.Thread(target=chunk_server.serve_forever, daemon=True)
            chunk_thread.start()
            try:
                script_dir = str(Path(__file__).resolve().parent)
                chunk_summary = tmp_path / "summary_slow_chunked.md"
                chunk_code = (
                    f"import sys; sys.path.insert(0, {script_dir!r}); "
                    "import check_hf_model_card_links as c; "
                    f"c.HF_API_BASE = 'http://127.0.0.1:{chunk_port}'; "
                    "c.HF_ORIGIN = ('http', '127.0.0.1:"
                    f"{chunk_port}'); "
                    "sys.exit(c.main(["
                    f"'--repo', 'NVIDIA/cosmos-framework', '--repo-root', {str(repo)!r}, "
                    f"'--head-ref', {head_sha!r}, '--base-ref', {base_sha!r}, "
                    "'--hub-budget', '0.2', '--retries', '2', '--warn-on-hf-unavailable']))"
                )
                sub_env = dict(os.environ, GITHUB_STEP_SUMMARY=str(chunk_summary))
                t0 = time.monotonic()
                proc_chunk = subprocess.run(
                    [sys.executable, "-c", chunk_code],
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                chunk_elapsed = time.monotonic() - t0
                self.assertEqual(proc_chunk.returncode, 0, msg=proc_chunk.stdout + proc_chunk.stderr)
                self.assertLess(
                    chunk_elapsed,
                    0.7,
                    msg=f"Chunked discovery blocked past --hub-budget: {chunk_elapsed:.3f}s",
                )
                chunk_md = chunk_summary.read_text(encoding="utf-8")
                self.assertIn("Skipped (HuggingFace Hub time budget exhausted)", chunk_md)
                self.assertNotIn("after retries", chunk_md)
            finally:
                chunk_server.shutdown()
                chunk_server.server_close()
                chunk_thread.join(timeout=2.0)

            # 13. Single-attempt malformed JSON and pagination cycles MUST report invalid response, NOT "after retries".
            def malformed_200(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                return _FakeHTTPResponse(b"not-json")

            summary_bad_json = tmp_path / "summary_bad_json.md"
            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=malformed_200):
                rc_bj, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_bad_json,
                )
            self.assertEqual(rc_bj, 0)
            bj_md = summary_bad_json.read_text(encoding="utf-8")
            self.assertIn("Skipped (HuggingFace Hub returned an invalid response)", bj_md)
            self.assertNotIn("after retries", bj_md)

            def cycle_200(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                return _FakeHTTPResponse(
                    json.dumps([]).encode("utf-8"),
                    headers={"Link": f'<{req.full_url}>; rel="next"'},
                )

            summary_cycle = tmp_path / "summary_cycle.md"
            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=cycle_200):
                rc_cy, _, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--base-ref",
                        base_sha,
                        "--warn-on-hf-unavailable",
                    ],
                    summary_file=summary_cycle,
                )
            self.assertEqual(rc_cy, 0)
            cy_md = summary_cycle.read_text(encoding="utf-8")
            self.assertIn("Skipped (HuggingFace Hub returned an invalid response)", cy_md)
            self.assertNotIn("after retries", cy_md)

    def test_cosmos4_collection_skips_401_403_and_activates_automatically_when_public(self) -> None:
        self.assertEqual(
            checker.parse_collection_slug(
                "https://huggingface.co/collections/nvidia/cosmos4-6afd586e691da3dc0d7c2258/"
            ),
            "nvidia/cosmos4-6afd586e691da3dc0d7c2258",
        )
        self.assertEqual(
            checker.parse_collection_slug("nvidia/cosmos4-6afd586e691da3dc0d7c2258"),
            "nvidia/cosmos4-6afd586e691da3dc0d7c2258",
        )
        with self.assertRaises(ValueError):
            checker.parse_collection_slug("https://evil.example/collections/nvidia/cosmos4")
        with self.assertRaises(ValueError):
            checker.parse_collection_slug("bad-slug-without-owner")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            repo.mkdir()
            _run_git(repo, "init", "-q")
            (repo / "docs").mkdir()
            (repo / "docs" / "c3.md").write_text("# C3\n", encoding="utf-8")
            (repo / "docs" / "c4.md").write_text("# C4\n", encoding="utf-8")
            head_sha = _commit_all(repo, "init")

            # 1. Private Cosmos4 collection (HTTP 401/403) skips cleanly even in --strict mode.
            for status_code in (401, 403):
                summary_priv = tmp_path / f"summary_priv_{status_code}.md"

                def private_collection(
                    req: urllib.request.Request, timeout: float = 0, code: int = status_code
                ) -> _FakeHTTPResponse:
                    if "/api/models" in req.full_url and "search=Cosmos3" in req.full_url:
                        return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"))
                    if "/api/models" in req.full_url and "search=Cosmos4" in req.full_url:
                        return _FakeHTTPResponse(json.dumps([]).encode("utf-8"))
                    if "/api/collections/nvidia/cosmos4-6afd586e691da3dc0d7c2258" in req.full_url:
                        raise urllib.error.HTTPError(req.full_url, code, "Unauthorized", hdrs={}, fp=io.BytesIO(b""))
                    if "Cosmos3-Nano/raw/main/README.md" in req.full_url:
                        return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/c3.md\n")
                    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

                with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=private_collection):
                    rc, out, _ = _run_main_isolated(
                        [
                            "--repo",
                            "NVIDIA/cosmos-framework",
                            "--repo-root",
                            str(repo),
                            "--head-ref",
                            head_sha,
                            "--hf-prefix",
                            "Cosmos3,Cosmos4",
                            "--hf-collection",
                            "nvidia/cosmos4-6afd586e691da3dc0d7c2258",
                            "--card-branches",
                            "main",
                            "--strict",
                        ],
                        summary_file=summary_priv,
                    )
                self.assertEqual(rc, 0)
                self.assertIn("Skipping private/inaccessible HuggingFace collection", out)
                self.assertIn("Skipped private/inaccessible collections", summary_priv.read_text(encoding="utf-8"))

            # 2. Once Cosmos4 collection becomes public (HTTP 200), its model cards activate automatically
            #    (ignoring non-model datasets/spaces and private items) and broken links are caught!
            def public_collection(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url and "search=Cosmos3" in req.full_url:
                    return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"))
                if "/api/models" in req.full_url and "search=Cosmos4" in req.full_url:
                    return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos4-Nano"}]).encode("utf-8"))
                if "/api/collections/nvidia/cosmos4-6afd586e691da3dc0d7c2258" in req.full_url:
                    payload = {
                        "slug": "nvidia/cosmos4-6afd586e691da3dc0d7c2258",
                        "private": False,
                        "items": [
                            {"type": "model", "id": "nvidia/Cosmos4-Nano", "private": False},
                            {"type": "model", "id": "nvidia/Cosmos-NextGen-Special", "private": False},
                            {"type": "model", "id": "nvidia/Cosmos4-Private", "private": True},
                            {"type": "dataset", "id": "nvidia/Cosmos4-Bench", "private": False},
                            {"type": "space", "id": "nvidia/Cosmos4-Demo", "private": False},
                        ],
                    }
                    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))
                if "Cosmos3-Nano/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/c3.md\n")
                if "Cosmos4-Nano/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/c4.md\n")
                if "Cosmos-NextGen-Special/raw/main/README.md" in req.full_url:
                    return _FakeHTTPResponse(b"https://github.com/NVIDIA/cosmos-framework/blob/main/docs/missing.md\n")
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=public_collection):
                rc_pub, out_pub, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--hf-prefix",
                        "Cosmos3,Cosmos4",
                        "--hf-collection",
                        "https://huggingface.co/collections/nvidia/cosmos4-6afd586e691da3dc0d7c2258",
                        "--card-branches",
                        "main",
                        "--strict",
                    ]
                )
            self.assertEqual(rc_pub, 1)
            self.assertIn("Scanned 3 HuggingFace model card(s)", out_pub)
            self.assertIn("nvidia/Cosmos-NextGen-Special", out_pub)
            self.assertIn("docs/missing.md", out_pub)

            # 3. Authenticated 404 on a private collection falls back to anonymous probe -> 401 -> skips cleanly.
            def auth_404_anon_401(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/collections/" in req.full_url:
                    code = 404 if req.get_header("Authorization") else 401
                    raise urllib.error.HTTPError(req.full_url, code, "Hidden", hdrs={}, fp=io.BytesIO(b""))
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=auth_404_anon_401):
                col_models, skipped = checker.discover_hf_collection_models(
                    "nvidia/cosmos4-6afd586e691da3dc0d7c2258",
                    token="hf_unrelated_user_token",
                )
            self.assertEqual(col_models, [])
            self.assertEqual(skipped, "HTTP 401")

            # 4. Collection HTTP 404 (typo in slug) exits 2 rather than silently skipping.
            def missing_collection(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
                if "/api/models" in req.full_url:
                    return _FakeHTTPResponse(json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"))
                if "/api/collections/" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs={}, fp=io.BytesIO(b""))
                return _FakeHTTPResponse(b"")

            with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=missing_collection):
                rc_404, out_404, _ = _run_main_isolated(
                    [
                        "--repo",
                        "NVIDIA/cosmos-framework",
                        "--repo-root",
                        str(repo),
                        "--head-ref",
                        head_sha,
                        "--hf-collection",
                        "nvidia/typo-collection",
                        "--warn-on-hf-unavailable",
                    ]
                )
            self.assertEqual(rc_404, 2)
            self.assertIn("not found", out_404)


if __name__ == "__main__":
    unittest.main()
