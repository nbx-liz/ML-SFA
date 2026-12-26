"""Checks of the notebooks, shared by the tests in this folder.

Every check takes a path and returns or raises what it finds, so that the tests
can also run it on a changed copy and see that it fails.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import nbformat
from nbclient import NotebookClient

from ..docs._markdown import ROOT, link_problems

MAX_BYTES = 300_000
# Modules of the extras that a notebook needs, by its number.
EXTRAS = {"06": ("torch",), "07": ("pymc", "pymc_bart")}
_NEEDS_EXTRAS = re.compile(r"NNFrontierSFA|BARTFrontierSFA|^(from|import) (torch|pymc)")
_LOCAL_PATH = re.compile(r"/home/|/tmp/|/Users/|/private/var/|C:\\")


def notebooks_in(folder: Path) -> list[Path]:
    """Return the notebooks of a folder, in order."""
    return sorted(folder.glob("*.ipynb"))


def numbering_problems(folder: Path) -> list[str]:
    """Report a set that is not at least eight notebooks numbered from 01."""
    numbers = [path.name.split("_")[0] for path in notebooks_in(folder)]
    expected = [f"{n:02d}" for n in range(1, max(len(numbers), 8) + 1)]
    return [] if numbers == expected else [f"found {numbers}, expected {expected}"]


def index_problems(folder: Path) -> list[str]:
    """Report notebooks missing from README.md, and entries without a notebook."""
    text = (folder / "README.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"\]\(([^)\s#/]+\.ipynb)\)", text))
    found = {path.name for path in notebooks_in(folder)}
    return [f"{name}: not in README.md" for name in sorted(found - listed)] + [
        f"{name}: listed, but there is no such file" for name in sorted(listed - found)
    ]


def _strings(value: Any) -> Iterator[str]:
    """All strings of a notebook, except image data."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not key.startswith("image/"):
                yield from _strings(item)


def stored_problems(path: Path) -> list[str]:
    """Report what must not be in the stored notebook."""
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    problems = []
    if path.stat().st_size > MAX_BYTES:
        problems.append(f"larger than {MAX_BYTES} bytes")
    if set(notebook.metadata) - {"kernelspec", "language_info"}:
        problems.append("unexpected notebook metadata")
    if notebook.metadata.get("kernelspec", {}).get("name") != "python3":
        problems.append("kernelspec is not python3")
    if any(cell.metadata for cell in notebook.cells):
        problems.append("cell metadata, for example timing")
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    counts = [cell.execution_count for cell in code]
    if counts != list(range(1, len(code) + 1)):
        problems.append(f"execution counts are not 1, 2, ...: {counts}")
    for output in (output for cell in code for output in cell.outputs):
        if output.output_type == "error":
            problems.append(f"stored error: {output.ename}")
        elif output.output_type == "stream" and output.name != "stdout":
            problems.append(f"stored stderr: {output.text[:80]!r}")
    for text in _strings(notebook):
        if found := _LOCAL_PATH.search(text):
            start = max(found.start() - 20, 0)
            problems.append(f"local path: {text[start : found.end() + 20]!r}")
    return problems


def undeclared_extras(path: Path) -> list[str]:
    """Report a notebook that needs an extra which ``EXTRAS`` does not name."""
    notebook = nbformat.read(path, as_version=4)
    needs = any(
        _NEEDS_EXTRAS.search(line)
        for cell in notebook.cells
        if cell.cell_type == "code"
        for line in cell.source.splitlines()
    )
    declared = path.name.split("_")[0] in EXTRAS
    return [f"{path.name}: add it to EXTRAS"] if needs and not declared else []


def make_mirror(target: Path, root: Path = ROOT) -> Path:
    """Copy what notebooks link to, so that relative links can be checked."""
    for folder in ("docs", "notebooks"):
        shutil.copytree(root / folder, target / folder)
    shutil.copy(root / "README.md", target / "README.md")
    return target


def notebook_link_problems(name: str, mirror: Path) -> list[str]:
    """Report broken links in the text cells of a notebook of the mirror."""
    notebook = nbformat.read(mirror / "notebooks" / name, as_version=4)
    text = "\n\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    page = mirror / "notebooks" / f"{Path(name).stem}.md"
    page.write_text(text, encoding="utf-8")
    return link_problems(page, mirror)


def execute(path: Path, workdir: Path, environ: dict[str, str]) -> None:
    """Run a notebook in a fresh kernel; a failing cell raises.

    The file is not changed. ``environ`` is added to the environment of the
    kernel.
    """
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=300,
        resources={"metadata": {"path": str(workdir)}},
    )
    client.execute(env={**os.environ, **environ})


def kernel_environment(workdir: Path) -> dict[str, str]:
    """Environment of a kernel that uses this checkout and no user settings."""
    paths = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    return {
        "PYTHONPATH": os.pathsep.join(p for p in paths if p),
        "IPYTHONDIR": str(workdir / "ipython"),
        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        "OMP_NUM_THREADS": "1",
    }
