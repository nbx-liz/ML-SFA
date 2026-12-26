"""Checks of the Markdown documentation, shared by the tests in this folder.

Every check takes text or a path and returns what it finds, so that the tests can
also run it on a changed copy and see that it fails.
"""

from __future__ import annotations

import builtins
import re
from dataclasses import dataclass
from pathlib import Path
from types import CodeType

ROOT = Path(__file__).parents[2]
GITHUB = "https://github.com/nbx-liz/ML-SFA/blob/main/"

# Fence info strings. Anything else is an error, so that no block is skipped
# without notice.
RUN = "python"
EXTRAS = {
    "python torch": ("torch",),
    "python pymc": ("pymc", "pymc_bart"),
    "python clarabel": ("clarabel",),
}
RAISES = re.compile(r"python raises ([A-Za-z]+Error)")
# Blocks that are shown but not run, and the only page that may have them.
NOT_RUN = {"python signature": "api.md", "python old": "migration.md"}
OTHER = {"bash"}

_FENCE = re.compile(r"^ *(`{3,}|~{3,})(.*)$")
# Links with a title, reference links and their definitions, HTML links.
_OTHER_LINKS = re.compile(
    r"\]\([^)\s]+\s[^)]*\)|\]\[[^\]]*\]|^ *\[[^\]]+\]:.*$|<a\s[^>]*>", re.M
)
_NEEDS_EXTRAS = re.compile(r"NNFrontierSFA|BARTFrontierSFA|StoNED|\btorch\b|\bpymc")


@dataclass(frozen=True)
class Block:
    """A fenced code block; ``line`` is the line of its first line of code."""

    kind: str
    line: int
    source: str


def split(text: str) -> tuple[list[Block], str]:
    """Return the code blocks of a page, and the page without them."""
    blocks: list[Block] = []
    prose: list[str] = []
    fence = kind = ""
    body: list[str] = []
    start = 0
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE.match(line)
        if not fence:
            if match:
                fence, kind = match.group(1), match.group(2).strip()
                body, start = [], number + 1
            else:
                prose.append(line)
        elif match and match.group(1).startswith(fence) and not match.group(2).strip():
            blocks.append(Block(kind, start, "\n".join(body) + "\n"))
            fence = ""
        else:
            body.append(line)
    if fence:
        msg = f"The code block that starts before line {start} is not closed."
        raise ValueError(msg)
    return blocks, "\n".join(prose)


def fence_problems(page: str, text: str) -> list[str]:
    """Report unknown kinds of blocks, and blocks in a place they must not be."""
    problems = []
    for block in split(text)[0]:
        where = f"{page}:{block.line}"
        if block.kind in NOT_RUN:
            if NOT_RUN[block.kind] != page:
                allowed = NOT_RUN[block.kind]
                problems.append(f"{where}: {block.kind!r} only in {allowed}")
        elif block.kind == RUN or RAISES.fullmatch(block.kind):
            if _NEEDS_EXTRAS.search(block.source):
                problems.append(f"{where}: needs an extra, mark it as such")
        elif block.kind not in EXTRAS and block.kind not in OTHER:
            problems.append(f"{where}: unknown kind of block {block.kind!r}")
    return problems


def _compile(source: str, path: Path) -> CodeType:
    # Without this module's own ``from __future__`` import: a reader has none.
    return compile(source, str(path), "exec", dont_inherit=True)


def run_block(path: Path, block: Block, namespace: dict[str, object]) -> None:
    """Run a block; errors point to the line of the page.

    A ``python raises X`` block must raise ``X`` in its last statement.
    """
    source = "\n" * (block.line - 1) + block.source
    expected = RAISES.fullmatch(block.kind)
    if expected is None:
        exec(_compile(source, path), namespace)
        return
    name = expected.group(1)
    lines = source.splitlines(keepends=True)
    # The last line that is not indented and does not close a bracket.
    last = max(i for i, line in enumerate(lines) if line[:1] not in " \t)]}#\n")
    exec(_compile("".join(lines[:last]), path), namespace)
    code = _compile("\n" * last + "".join(lines[last:]), path)
    try:
        exec(code, namespace)
    except Exception as raised:
        error = getattr(builtins, name, None)
        if error is not None and isinstance(raised, error):
            return
        if name in [cls.__name__ for cls in type(raised).__mro__]:
            return
        raise
    msg = f"{path.name}:{block.line}: expected {name}, but nothing was raised."
    raise AssertionError(msg)


def runs(block: Block) -> bool:
    """Whether ``run_page`` runs a block."""
    return block.kind == RUN or RAISES.fullmatch(block.kind) is not None


def run_page(path: Path) -> int:
    """Run the blocks without extras in order, in one namespace."""
    namespace: dict[str, object] = {"__name__": "__main__"}
    count = 0
    for block in split(path.read_text(encoding="utf-8"))[0]:
        if runs(block):
            run_block(path, block, namespace)
            count += 1
    return count


def slug(heading: str) -> str:
    """Return the anchor that GitHub gives to a heading."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Return all anchors of a page."""
    found: set[str] = set()
    for heading in re.findall(r"^#{1,6} +(.*)$", split(text)[1], re.M):
        name, number = slug(heading), 0
        while (anchor := f"{name}-{number}" if number else name) in found:
            number += 1
        found.add(anchor)
    return found


def link_problems(path: Path, root: Path) -> list[str]:
    """Report links to files or anchors of the repository that do not exist."""
    prose = re.sub(r"`[^`\n]*`", "", split(path.read_text(encoding="utf-8"))[1])
    # Other forms of links would not be checked, so they are errors.
    problems = [
        f"{path.name}: {link}: write links as [text](target)"
        for link in _OTHER_LINKS.findall(prose)
    ]
    for link in re.findall(r"\]\(([^)\s]+)\)", prose):
        if link.startswith(GITHUB):
            target, _, anchor = link[len(GITHUB) :].partition("#")
            file = root / target
        elif re.match(r"[a-z]+:", link):
            continue
        else:
            target, _, anchor = link.partition("#")
            file = path.parent / target if target else path
        if not file.exists():
            problems.append(f"{path.name}: {link}: no such file")
        elif (
            anchor
            and file.suffix == ".md"
            and anchor not in anchors(file.read_text(encoding="utf-8"))
        ):
            problems.append(f"{path.name}: {link}: no such heading")
    return problems
