"""The notebooks run, their stored outputs are clean, and their links work."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

# The jobs of compatibility.yml for single extras do not install these.
nbformat = pytest.importorskip("nbformat")
pytest.importorskip("ipykernel")
CellExecutionError = pytest.importorskip("nbclient.exceptions").CellExecutionError

from ..docs._markdown import GITHUB, ROOT, link_problems  # noqa: E402
from ._checks import (  # noqa: E402
    EXTRAS,
    MAX_BYTES,
    execute,
    index_problems,
    kernel_environment,
    make_mirror,
    notebook_link_problems,
    notebooks_in,
    numbering_problems,
    stored_problems,
    undeclared_extras,
)

FOLDER = ROOT / "notebooks"
NOTEBOOKS = notebooks_in(FOLDER)


def test_there_are_at_least_eight_numbered_notebooks() -> None:
    """The search for notebooks does not come back empty or short."""
    assert numbering_problems(FOLDER) == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs(path: Path, tmp_path: Path) -> None:
    """Each notebook runs from the top in a fresh kernel."""
    for module in EXTRAS.get(path.name.split("_")[0], ()):
        pytest.importorskip(module)
    execute(path, tmp_path, kernel_environment(tmp_path))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_stored_notebook_is_clean(path: Path) -> None:
    """Stored outputs are in order, without errors, warnings or local paths."""
    assert stored_problems(path) == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_extras_are_declared(path: Path) -> None:
    """Only notebooks named in ``EXTRAS`` need an extra."""
    assert undeclared_extras(path) == []


def test_index_lists_every_notebook() -> None:
    """notebooks/README.md and the folder agree."""
    assert index_problems(FOLDER) == []


def test_links_of_the_index() -> None:
    """The links of notebooks/README.md lead somewhere."""
    assert link_problems(FOLDER / "README.md", ROOT) == []


@pytest.fixture(scope="module")
def mirror(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of the pages and notebooks, for the check of the links."""
    return make_mirror(tmp_path_factory.mktemp("mirror"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_links_of_notebook(path: Path, mirror: Path) -> None:
    """Relative links and links to the main branch lead somewhere."""
    assert notebook_link_problems(path.name, mirror) == []


# The checks above must be able to fail: run them on changed copies.


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """A changeable copy of the folder of notebooks and of what it links to."""
    return make_mirror(tmp_path) / "notebooks"


def _code_cells(notebook: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def _add_output(**fields: object) -> Callable[[nbformat.NotebookNode], None]:
    def change(notebook: nbformat.NotebookNode) -> None:
        _code_cells(notebook)[0].outputs.append(nbformat.v4.new_output(**fields))

    return change


def _swap_counts(notebook: nbformat.NotebookNode) -> None:
    first, second = _code_cells(notebook)[:2]
    first.execution_count, second.execution_count = 2, 1


def _no_count(notebook: nbformat.NotebookNode) -> None:
    _code_cells(notebook)[0].execution_count = None


def _timing(notebook: nbformat.NotebookNode) -> None:
    _code_cells(notebook)[0].metadata["execution"] = {"iopub.status.idle": "now"}


def _other_kernel(notebook: nbformat.NotebookNode) -> None:
    notebook.metadata.kernelspec.name = "my-env"


def _extra_metadata(notebook: nbformat.NotebookNode) -> None:
    notebook.metadata["widgets"] = {}


def _too_large(notebook: nbformat.NotebookNode) -> None:
    notebook.cells.append(nbformat.v4.new_markdown_cell("x" * MAX_BYTES))


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            _add_output(
                output_type="error", ename="ValueError", evalue="", traceback=[]
            ),
            "stored error",
        ),
        (
            _add_output(output_type="stream", name="stderr", text="UserWarning"),
            "stored stderr",
        ),
        (
            _add_output(output_type="stream", name="stdout", text="/home/me/x.py"),
            "local path",
        ),
        (
            _add_output(output_type="stream", name="stdout", text="/tmp/x"),
            "local path",
        ),
        (
            _add_output(output_type="stream", name="stdout", text="C:\\Users\\me"),
            "local path",
        ),
        (_swap_counts, "execution counts"),
        (_no_count, "execution counts"),
        (_timing, "cell metadata"),
        (_other_kernel, "kernelspec"),
        (_extra_metadata, "unexpected notebook metadata"),
        (_too_large, "larger than"),
    ],
)
def test_a_dirty_notebook_is_reported(
    copy: Path, change: Callable[[nbformat.NotebookNode], None], problem: str
) -> None:
    """Each thing that must not be stored is found."""
    path = notebooks_in(copy)[0]
    notebook = nbformat.read(path, as_version=4)
    change(notebook)
    nbformat.write(notebook, path)
    assert any(problem in found for found in stored_problems(path))


def test_a_missing_notebook_is_reported(copy: Path) -> None:
    """Seven notebooks are not enough, and the index names the lost one."""
    lost = notebooks_in(copy)[7]
    lost.unlink()
    assert numbering_problems(copy)
    assert index_problems(copy) == [f"{lost.name}: listed, but there is no such file"]


def test_a_notebook_outside_the_index_is_reported(copy: Path) -> None:
    """A new notebook must be listed."""
    shutil.copy(notebooks_in(copy)[0], copy / "09_new.ipynb")
    assert index_problems(copy) == ["09_new.ipynb: not in README.md"]


@pytest.mark.parametrize(
    "link",
    ["../docs/nothing.md", f"{GITHUB}docs/nothing.md", "../docs/guide.md#nothing"],
)
def test_a_broken_link_is_reported(copy: Path, link: str) -> None:
    """Links that lead nowhere are found."""
    path = notebooks_in(copy)[0]
    notebook = nbformat.read(path, as_version=4)
    notebook.cells.append(nbformat.v4.new_markdown_cell(f"[see]({link})"))
    nbformat.write(notebook, path)
    assert notebook_link_problems(path.name, copy.parent)


def test_an_undeclared_extra_is_reported(tmp_path: Path) -> None:
    """A notebook cannot need an extra without being skippable."""
    path = tmp_path / "01_x.ipynb"
    cell = nbformat.v4.new_code_cell("from ml_sfa.models import NNFrontierSFA")
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    assert undeclared_extras(path)


def test_a_failing_cell_fails_the_run(tmp_path: Path) -> None:
    """An error in a notebook is not ignored."""
    path = tmp_path / "broken.ipynb"
    cell = nbformat.v4.new_code_cell("assert 1 == 2")
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), path)
    with pytest.raises(CellExecutionError, match="AssertionError"):
        execute(path, tmp_path, kernel_environment(tmp_path))


def test_a_broken_link_of_the_index_is_reported(copy: Path) -> None:
    """The check of the index can fail too."""
    page = copy / "README.md"
    page.write_text(page.read_text(encoding="utf-8") + "\n[x](nothing.md)\n")
    assert link_problems(page, copy.parent)
