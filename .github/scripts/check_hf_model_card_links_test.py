# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for .github/scripts/check_hf_model_card_links.py (stdlib-only)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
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


def _run_main_isolated(
    argv: list[str], *, summary_file: Path | None = None
) -> tuple[int, str, str]:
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
    def test_extracts_case_insensitive_blob_tree_raw_and_subdirectory_links(
        self,
    ) -> None:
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
        links = checker.extract_repo_links(
            md, model_id="nvidia/Cosmos3-Nano", target_repo="NVIDIA/cosmos-framework"
        )
        got = {
            (link.source_kind, link.target_kind, link.rel_path, link.anchor)
            for link in links
        }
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
        links = checker.extract_repo_links(
            md, model_id="nvidia/Cosmos3-Nano", target_repo="NVIDIA/cosmos"
        )
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0].rel_path, "skills/cosmos3-inference/SKILL.md")


class MarkdownAnchorTests(unittest.TestCase):
    def test_slugify_inline_code_duplicates_fences_comments_and_frontmatter(
        self,
    ) -> None:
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
        self.assertNotIn(
            "description-frontmatter-line-immediately-before-closing-dashes", anchors
        )

        # Two thematic breaks around a real heading must NOT be treated as YAML frontmatter.
        thematic_md = "---\n\n# Real Heading Between Breaks\n\n---\n"
        self.assertIn(
            "real-heading-between-breaks", checker.extract_markdown_anchors(thematic_md)
        )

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
    def test_web_links_reject_symlink_directory_traversal_while_git_subdir_allows_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _run_git(repo, "init", "-q")

            (repo / "skills" / "demo").mkdir(parents=True)
            (repo / "skills" / "demo" / "SKILL.md").write_text(
                "# Demo\n\n## Run\n", encoding="utf-8"
            )
            (repo / ".agents" / "skills").mkdir(parents=True)
            os.symlink("../../skills/demo", repo / ".agents" / "skills" / "demo")

            (repo / "packages" / "pkg-real").mkdir(parents=True)
            (repo / "packages" / "pkg-real" / "pyproject.toml").write_text(
                "", encoding="utf-8"
            )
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
                symlink_web = checker.RepoLink(
                    "m",
                    "main",
                    "u1",
                    "any",
                    "web",
                    ".agents/skills/demo/SKILL.md",
                    "run",
                )
                failure = checker.validate_link(symlink_web, snap)
                self.assertIsNotNone(failure)
                assert failure is not None
                self.assertIn("traverses symlink", failure.reason)

                # Canonical path (including /tree/ pointing to a file, which GitHub redirects) -> PASS.
                canonical_web = checker.RepoLink(
                    "m", "main", "u2", "any", "web", "skills/demo/SKILL.md", "run"
                )
                self.assertIsNone(checker.validate_link(canonical_web, snap))

                # .git/config must NEVER be accepted even in working-tree mode.
                git_internal = checker.RepoLink(
                    "m", "main", "u3", "any", "web", ".git/config"
                )
                self.assertIsNotNone(checker.validate_link(git_internal, snap))

                # pip git#subdirectory traverses symlinks safely in both git and working-tree modes.
                for target in (
                    "packages/pkg-link",
                    "link-space",
                    "pkg-through-symlink",
                    "root-link",
                ):
                    git_subdir_ok = checker.RepoLink(
                        "m", "main", f"u-{target}", "dir", "git_subdir", target
                    )
                    self.assertIsNone(
                        checker.validate_link(git_subdir_ok, snap),
                        msg=f"ref={ref}, target={target}",
                    )

                # Symlink loop must be reported cleanly as missing, never raise RuntimeError.
                git_subdir_loop = checker.RepoLink(
                    "m", "main", "u6", "dir", "git_subdir", "loop-a"
                )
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
            (repo / "packages" / "pkg-a" / "README.md").write_text(
                "# Package A\n", encoding="utf-8"
            )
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
            self.assertIn(
                "### Pre-existing broken links (already broken on base branch) (2)",
                summary_text,
            )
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
            self.assertIn(
                "### Broken links (4)", summary_strict.read_text(encoding="utf-8")
            )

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
            (repo / "guide" / "README.md").write_text(
                "# Guide\n\n## Walkthrough\n", encoding="utf-8"
            )
            snap = checker.RepoSnapshot(repo)
            ok_link = checker.RepoLink(
                "m", "main", "u1", "dir", "web", "guide", "walkthrough"
            )
            bad_link = checker.RepoLink(
                "m", "main", "u2", "dir", "web", "guide", "missing-heading"
            )
            broken = checker.validate_links([ok_link, bad_link], snap)
            self.assertEqual(len(broken), 1)
            self.assertEqual(broken[0].link.url, "u2")


class HubDiscoveryAndSecurityTests(unittest.TestCase):
    def test_discover_paginates_filters_private_and_retries_503(self) -> None:
        calls: list[str] = []

        def fake_open(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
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
                    headers={
                        "Link": '<https://huggingface.co/api/models?cursor=p2>; rel="next"'
                    },
                )
            body = json.dumps(
                [{"id": "nvidia/Cosmos3-Super", "private": False}]
            ).encode("utf-8")
            return _FakeHTTPResponse(body, headers={})

        with (
            mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open),
            mock.patch("time.sleep"),
        ):
            models = checker.discover_hf_models(
                author="nvidia", prefix="Cosmos3", retries=3
            )

        self.assertEqual(models, ["nvidia/Cosmos3-Nano", "nvidia/Cosmos3-Super"])
        self.assertEqual(len(calls), 3)

    def test_rejects_cross_origin_pagination_and_strips_auth_on_redirect(self) -> None:
        def fake_open(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"),
                headers={"Link": '<https://evil.example/next>; rel="next"'},
            )

        with (
            mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open),
            self.assertRaises(checker.HubFetchError),
        ):
            checker.discover_hf_models(
                author="nvidia", prefix="Cosmos3", token="secret-tok"
            )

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
        def fake_open(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            if "/api/models" in req.full_url:
                return _FakeHTTPResponse(
                    json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8")
                )
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")
            )

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fake_open):
            rc, out, _ = _run_main_isolated(
                [
                    "--repo",
                    "NVIDIA/cosmos-framework",
                    "--card-branches",
                    "main,fp8",
                    "--retries",
                    "1",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("fetched 0 README.md cards", out)

    def test_hub_network_failure_and_malformed_json_return_exit_code_2(self) -> None:
        def fail_urlopen(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            raise urllib.error.URLError("network unreachable")

        with (
            mock.patch.object(checker._HTTP_OPENER, "open", side_effect=fail_urlopen),
            mock.patch("time.sleep"),
        ):
            rc, _, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--retries", "2"]
            )
        self.assertEqual(rc, 2)

        def bad_json(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(b"not-valid-json")

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=bad_json):
            rc_json, out_json, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--retries", "1"]
            )
        self.assertEqual(rc_json, 2)
        self.assertIn("Malformed JSON", out_json)

        # Discovery 403 and pagination cycles must also exit 2 cleanly (never hang or crash).
        def forbidden(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            raise urllib.error.HTTPError(
                req.full_url, 403, "Forbidden", hdrs=None, fp=io.BytesIO(b"")
            )

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=forbidden):
            rc_403, out_403, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--retries", "1"]
            )
        self.assertEqual(rc_403, 2)
        self.assertIn("HTTP 403", out_403)

        def self_cycle(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                json.dumps([{"id": "nvidia/Cosmos3-Nano"}]).encode("utf-8"),
                headers={"Link": f'<{req.full_url}>; rel="next"'},
            )

        with mock.patch.object(checker._HTTP_OPENER, "open", side_effect=self_cycle):
            rc_cycle, out_cycle, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--retries", "1"]
            )
        self.assertEqual(rc_cycle, 2)
        self.assertIn("pagination cycle", out_cycle)

        # Branch names containing '/' must be percent-encoded as %2F.
        seen_urls: list[str] = []

        def capture_branch_url(
            req: urllib.request.Request, timeout: float = 0
        ) -> _FakeHTTPResponse:
            seen_urls.append(req.full_url)
            return _FakeHTTPResponse(b"# Card\n")

        with mock.patch.object(
            checker._HTTP_OPENER, "open", side_effect=capture_branch_url
        ):
            card = checker.fetch_hf_model_card(
                "nvidia/Cosmos3-Nano", branch="spectralflight/shim"
            )
        self.assertEqual(card, "# Card\n")
        self.assertEqual(
            seen_urls,
            [
                "https://huggingface.co/nvidia/Cosmos3-Nano/raw/spectralflight%2Fshim/README.md"
            ],
        )

        # Empty --cards-dir exits 2 rather than reporting healthy.
        with tempfile.TemporaryDirectory() as empty_dir:
            rc_empty, _, _ = _run_main_isolated(
                ["--repo", "NVIDIA/cosmos-framework", "--cards-dir", empty_dir]
            )
        self.assertEqual(rc_empty, 2)


if __name__ == "__main__":
    unittest.main()
