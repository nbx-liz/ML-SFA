"""Run the Python examples of the documentation pages.

``test_readme_examples.py`` has further checks for the README.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ._markdown import (
    EXTRAS,
    ROOT,
    RUN,
    Block,
    fence_problems,
    run_block,
    run_page,
    split,
)

PAGES = sorted((ROOT / "docs").glob("*.md"))
WITH_EXAMPLES = [
    page
    for page in PAGES
    if any(b.kind == RUN for b in split(page.read_text(encoding="utf-8"))[0])
]
EXTRAS_BLOCKS = [
    (page, block)
    for page in [ROOT / "README.md", *PAGES]
    for block in split(page.read_text(encoding="utf-8"))[0]
    if block.kind in EXTRAS
]


@pytest.mark.parametrize("page", [ROOT / "README.md", *PAGES], ids=lambda p: p.name)
def test_every_block_has_a_known_kind(page: Path) -> None:
    """No block is skipped without notice."""
    assert fence_problems(page.name, page.read_text(encoding="utf-8")) == []


def test_the_pages_with_examples_are_found() -> None:
    """The search for examples does not come back empty."""
    names = {page.name for page in WITH_EXAMPLES}
    assert names >= {"guide.md", "api.md", "faq.md", "migration.md", "add-model.md"}


@pytest.mark.parametrize("page", WITH_EXAMPLES, ids=lambda p: p.name)
def test_page_examples_run(page: Path) -> None:
    """The blocks of a page run in order, as a reader would run them."""
    assert run_page(page) > 0


@pytest.mark.parametrize(
    ("page", "block"),
    EXTRAS_BLOCKS,
    ids=[f"{page.name}:{block.line}" for page, block in EXTRAS_BLOCKS],
)
def test_example_with_extras_runs(page: Path, block: Block) -> None:
    """Each of these blocks runs on its own."""
    for module in EXTRAS[block.kind]:
        pytest.importorskip(module)
    run_block(page, block, {"__name__": "__main__"})


def test_there_are_examples_with_extras() -> None:
    """Both extras have an example that runs."""
    assert {block.kind for _, block in EXTRAS_BLOCKS} == set(EXTRAS)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("```python\nassert 1 == 2\n```\n", AssertionError),
        ("```python\nundefined_name\n```\n", NameError),
        ("```python\ndef f(x: Undefined): ...\n```\n", NameError),
        ("```python raises ValueError\nx = 1\n```\n", AssertionError),
        ("```python raises ValueError\nraise KeyError(1)\n```\n", KeyError),
    ],
)
def test_a_broken_example_fails(
    tmp_path: Path, text: str, error: type[Exception]
) -> None:
    """The runner reports examples that no longer do what the page says."""
    page = tmp_path / "page.md"
    page.write_text(text)
    with pytest.raises(error):
        run_page(page)


@pytest.mark.parametrize(
    "text",
    [
        "```py\nx\n```\n",
        "```\nx\n```\n",
        "~~~python ignore\nx\n~~~\n",
        "```python signature\nf()\n```\n",
        "```python\nfrom ml_sfa.models import NNFrontierSFA\n```\n",
    ],
)
def test_a_block_that_would_be_skipped_is_reported(text: str) -> None:
    """Unknown or misplaced kinds of blocks are errors."""
    assert fence_problems("guide.md", text)
