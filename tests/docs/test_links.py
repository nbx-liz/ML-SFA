"""Links between the pages of the repository work."""

from __future__ import annotations

from pathlib import Path

import pytest

from ._markdown import GITHUB, ROOT, link_problems

PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted(ROOT.glob("docs/*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_resolve(page: Path) -> None:
    assert link_problems(page, ROOT) == []


@pytest.mark.parametrize("name", ["guide", "api", "faq", "migration", "add-model"])
def test_readme_links_to_every_page(name: str) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"({GITHUB}docs/{name}.md)" in readme


@pytest.mark.parametrize(
    "text",
    [
        '[a](missing.md "title")',
        "[a][x]",
        "[x]: missing.md",
        '<a href="missing.md">a</a>',
    ],
)
def test_a_form_that_is_not_checked_is_reported(tmp_path: Path, text: str) -> None:
    page = tmp_path / "page.md"
    page.write_text(f"# Page\n\n{text}\n")
    assert link_problems(page, tmp_path)


@pytest.mark.parametrize(
    "link",
    ["missing.md", "other.md#no-such-heading", "#nowhere", f"{GITHUB}docs/none.md"],
)
def test_a_broken_link_is_reported(tmp_path: Path, link: str) -> None:
    (tmp_path / "other.md").write_text("# A heading\n")
    page = tmp_path / "page.md"
    page.write_text(f"# Page\n\n[ok](other.md#a-heading) [broken]({link})\n")
    assert len(link_problems(page, tmp_path)) == 1
