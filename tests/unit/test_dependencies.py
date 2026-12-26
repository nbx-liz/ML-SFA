"""The declared dependencies are those that the package imports (#60)."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[2]
_PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]
_DISTRIBUTIONS = {"sklearn": "scikit-learn", "pymc_bart": "pymc-bart"}
# Imported directly, but they come with PyMC and PyMC-BART in matching versions.
_FROM_BART = {"pytensor", "numba"}


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[^\w-]", text, maxsplit=1)[0] for text in requirements}


def _imported() -> set[str]:
    """Return the distributions that any module imports, also inside functions."""
    modules = set()
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(node.module.split(".")[0])
    modules -= sys.stdlib_module_names | {"ml_sfa"}
    return {_DISTRIBUTIONS.get(name, name) for name in modules}


def test_required_dependencies_are_imported() -> None:
    """Nobody has to install a package that the code does not use."""
    assert _names(_PROJECT["dependencies"]) - _imported() == set()


def test_imported_packages_are_declared() -> None:
    """Every import is a required dependency or belongs to an extra."""
    declared = _names(_PROJECT["dependencies"])
    for extra in _PROJECT["optional-dependencies"].values():
        declared |= _names(extra)
    assert _imported() - declared - _FROM_BART == set()
