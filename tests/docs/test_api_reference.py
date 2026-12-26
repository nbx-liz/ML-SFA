"""``docs/api.md`` matches the public names and their signatures."""

from __future__ import annotations

import importlib
from functools import cached_property

import pytest

from ._api import MODULES, problems, sections
from ._markdown import ROOT

TEXT = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
NAMES = {
    name: module
    for module in MODULES
    for name in importlib.import_module(module).__all__
}
NEEDS = {
    "NNFrontierSFA": ("torch",),
    "BARTFrontierSFA": ("pymc", "pymc_bart"),
    "StoNED": ("clarabel",),
}


def _get(name: str) -> object:
    for extra in NEEDS.get(name, ()):
        pytest.importorskip(extra)
    return getattr(importlib.import_module(NAMES[name]), name)


def test_every_public_name_has_a_section_and_no_other() -> None:
    assert sorted(sections(TEXT)) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_section_matches_the_code(name: str) -> None:
    assert problems(name, _get(name), TEXT) == []


def test_a_new_member_must_be_documented(monkeypatch: pytest.MonkeyPatch) -> None:
    """Methods of all kinds and properties cannot be added without the page."""
    cls = _get("ParametricSFA")
    for member in (classmethod(len), property(len), cached_property(len)):
        with monkeypatch.context() as patch:
            patch.setattr(cls, "extra", member, raising=False)
            assert any("extra" in p for p in problems("ParametricSFA", cls, TEXT))


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        pytest.param("ParametricSFA", "max_iter=1000,", "max_iter=500,", id="default"),
        pytest.param("ParametricSFA", "| `1000` |", "| `500` |", id="table"),
        pytest.param("simulate_sfa", "seed=42,", "seed=42.0,", id="default-type"),
        pytest.param("coverage_rate", "(true_values,", "(truth,", id="name"),
        pytest.param(
            "ParametricSFA",
            "    *,\n    cost=False,\n    max_iter",
            "    cost=False,\n    max_iter",
            id="keyword-only",
        ),
        pytest.param(
            "ParametricSFA",
            "ParametricSFA.coef_table(alpha=0.05)\n",
            "",
            id="method",
        ),
        pytest.param("ParametricSFA", "`coef_names_`", "names", id="attribute"),
        pytest.param(
            "ParametricSFA", "| `coef_` |", "| `coef_`, `none_` |", id="invented"
        ),
        pytest.param("KernelSFA", "### KernelSFA", "### Kernel", id="section"),
    ],
)
def test_a_changed_page_fails(name: str, old: str, new: str) -> None:
    """Each kind of difference is reported."""
    section = sections(TEXT)[name]
    assert old in section
    changed = TEXT.replace(section, section.replace(old, new, 1), 1)
    assert problems(name, _get(name), changed)
