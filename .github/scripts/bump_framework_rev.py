# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check or move the cosmos-framework revision the inference skills are pinned to.

The skills install cosmos-framework at one validated revision. It appears as the
COSMOS_FRAMEWORK_REV default in the clone cells, in `git checkout <rev>` lines, in
cosmos-framework blob/tree/media links and in eval prompts that name the revision.

    python .github/scripts/bump_framework_rev.py --check
    python .github/scripts/bump_framework_rev.py NEW_REV [--framework-repo PATH]

With --framework-repo (a local cosmos-framework clone that has NEW_REV), every
linked path is also checked to exist at the new revision.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills"
SHA = r"[0-9a-f]{40}"
DEFAULT = re.compile(r"""COSMOS_FRAMEWORK_REV(?:=["']?(?!\$)|:-)([^"'\s}]+)""")
FRAMEWORK_URL = (
    r"(?i:github\.com/NVIDIA/cosmos-framework/(?:blob|tree)|"
    r"media\.githubusercontent\.com/media/NVIDIA/cosmos-framework|"
    r"raw\.githubusercontent\.com/NVIDIA/cosmos-framework)"
)
# Capture the reference *before* validating it. Matching only a SHA would silently
# ignore a link to a moving branch next to hundreds of correctly pinned links.
URL_REV = re.compile(FRAMEWORK_URL + r"""/([^/\s)`"'<>#?]+)""")
PATTERNS = [
    DEFAULT,
    # `git checkout <rev>` on a line about the framework checkout (not the TensorRT-LLM source pins).
    re.compile(rf"^(?=[^\n]*(?:cosmos-framework|FRAMEWORK))[^\n]*\bcheckout ({SHA})", re.M),
    URL_REV,
    re.compile(rf"cosmos-framework\.git at revision ({SHA})"),
]
LINK = re.compile(FRAMEWORK_URL + rf"""/{SHA}/([^\s)`"'<>#?]+)""")


def skill_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "skills"], cwd=ROOT, check=True, capture_output=True, text=True)
    files = [ROOT / name for name in listed.stdout.splitlines()]
    return [path for path in files if path.is_file() and not path.is_symlink() and path.suffix in {".md", ".config", ".json", ".py", ".sh"}]


def pinned_revisions() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in skill_files():
        text = path.read_text(encoding="utf-8")
        for pattern in PATTERNS:
            for match in pattern.finditer(text):
                rev = match.group(1)
                if not re.fullmatch(SHA, rev):
                    line = text.count("\n", 0, match.start()) + 1
                    raise SystemExit(f"{path.relative_to(ROOT)}:{line}: expected full cosmos-framework SHA, got {rev!r}.")
                found.setdefault(rev, []).append(str(path.relative_to(ROOT)))
    return found


def check() -> str:
    found = pinned_revisions()
    if len(found) != 1:
        for rev, paths in sorted(found.items()):
            print(f"{rev}: {len(paths)} occurrence(s), e.g. {sorted(set(paths))[:3]}", file=sys.stderr)
        raise SystemExit(f"Expected one pinned cosmos-framework revision, found {len(found)}.")
    (rev, paths), = found.items()
    print(f"cosmos-framework pinned at {rev}: {len(paths)} occurrence(s) in {len(set(paths))} file(s).")
    return rev


def check_links(rev: str, framework_repo: Path) -> None:
    missing = set()
    for path in skill_files():
        for match in LINK.finditer(path.read_text(encoding="utf-8")):
            target = match.group(1).rstrip(".,;:")
            if "$" in target or "<" in target:  # shell or placeholder template, not a concrete path
                continue
            probe = subprocess.run(["git", "-C", str(framework_repo), "cat-file", "-e", f"{rev}:{target}"], capture_output=True)
            if probe.returncode:
                missing.add(target)
    if missing:
        raise SystemExit("Linked paths missing at %s:\n  %s" % (rev, "\n  ".join(sorted(missing))))
    print(f"All linked cosmos-framework paths exist at {rev}.")


def bump(new: str) -> None:
    old = check()
    if old == new:
        print("Already pinned there.")
        return
    for path in skill_files():
        text = path.read_text(encoding="utf-8")
        updated = text
        for pattern in PATTERNS:
            updated = pattern.sub(lambda m: m.group(0).replace(old, new), updated)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
    check()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new_rev", nargs="?", help="full 40-character cosmos-framework commit to pin")
    parser.add_argument("--check", action="store_true", help="only verify that one revision is pinned everywhere")
    parser.add_argument("--framework-repo", type=Path, help="local cosmos-framework clone used to verify linked paths")
    args = parser.parse_args()
    if args.check == bool(args.new_rev):
        parser.error("pass either --check or NEW_REV")
    if args.new_rev and not re.fullmatch(SHA, args.new_rev):
        parser.error("NEW_REV must be a full 40-character lowercase commit SHA")
    if args.new_rev:
        bump(args.new_rev)
    rev = check()
    if args.framework_repo:
        check_links(rev, args.framework_repo)


if __name__ == "__main__":
    main()
