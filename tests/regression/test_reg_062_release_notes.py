"""Regression tests for issue #62: the release notes lost all code names."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
_WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))
# Values that nobody outside can choose. All others have to come through ``env``.
_SAFE = r"(matrix\.[\w-]+|github\.base_ref|github\.ref)"
_UNSAFE = re.compile(r"\$\{\{(?!\s*" + _SAFE + r"\s*\}\})")


def _notes(version: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/release.py", "notes", version],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
    )


def _shell_lines(text: str) -> list[str]:
    """Return the lines of all ``run`` steps of a workflow."""
    found, block = [], None
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        if block is not None and line.strip() and indent <= block:
            block = None
        start = re.match(r"\s*(?:- )?run:", line)
        if start:
            block = line.index("run:")
        if block is not None:
            found.append(line)
    return found


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("v0.1.0", "- `BaseSFAEstimator` abstract"),
        ("v0.2.0", "`X[::-1]`"),
        ("v0.3.0", "`StoNED`, a"),
    ],
)
def test_notes_keep_code_names(version: str, expected: str) -> None:
    """Only the section of the version is printed, with its backticks."""
    done = _notes(version)
    assert done.returncode == 0, done.stderr
    assert expected in done.stdout
    assert "\n## [" not in done.stdout


def test_notes_need_an_entry() -> None:
    """A release without notes stops."""
    done = _notes("v99.0.0")
    assert done.returncode != 0
    assert "CHANGELOG.md has no entry" in done.stderr


@pytest.mark.parametrize("path", _WORKFLOWS, ids=lambda path: path.name)
def test_workflows_insert_no_text_into_the_shell(path: Path) -> None:
    """Such text has to come through ``env``, or the shell runs parts of it."""
    lines = _shell_lines(path.read_text(encoding="utf-8"))
    assert [line.strip() for line in lines if _UNSAFE.search(line)] == []


def test_the_check_finds_an_inserted_title() -> None:
    """The check above reads single commands and blocks, but not ``env``."""
    unsafe = "echo ${{ github.event.pull_request.title }}"
    env = "        env:\n          TITLE: ${{ github.event.pull_request.title }}\n"
    block = (
        f"      - name: x\n{env}        run: |\n          true\n\n          {unsafe}\n"
    )
    assert [x for x in _shell_lines(block) if _UNSAFE.search(x)] == [
        f"          {unsafe}"
    ]
    assert any(_UNSAFE.search(x) for x in _shell_lines(f"      - run: {unsafe}\n"))


@pytest.mark.parametrize(
    "value",
    [
        "github.ref_name",
        "needs.build.outputs.tag",
        "format('{0}', github.event.x)",
        "github['event'].x",
        "github.ref || github.event.x",
    ],
)
def test_the_check_allows_only_listed_values(value: str) -> None:
    """Other ways to insert the same text are found too."""
    assert _UNSAFE.search("echo ${{ " + value + " }}")
    assert not _UNSAFE.search("echo ${{ matrix.extra }} ${{ github.ref }}")


def test_publishing_runs_as_its_own_workflow() -> None:
    """PyPI does not support reusable workflows as trusted publishers."""
    release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    start = (ROOT / ".github/workflows/auto-release.yml").read_text(encoding="utf-8")
    assert "workflow_call" not in release
    assert "workflow_dispatch:" in release
    assert 'gh workflow run release.yml --ref "$TAG" -f tag="$TAG"' in start
    assert "actions: write" in start
