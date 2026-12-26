"""Compare ``docs/api.md`` with the code."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
import textwrap
from functools import cached_property
from types import FunctionType
from typing import Any

from ._markdown import split

MODULES = ("ml_sfa.models", "ml_sfa.data", "ml_sfa.evaluation")
# ``name(parameters)`` from the start of a line to a parenthesis at the end of one.
_ENTRY = re.compile(r"^([A-Za-z_][\w.]*)(\((?:.|\n)*?\))$", re.M)

_PROPERTIES = (property, cached_property)
_MEMBERS = (FunctionType, classmethod, staticmethod)

Parameters = list[tuple[str, str, Any]]


def sections(text: str) -> dict[str, str]:
    """Return the text of every ``### name`` section."""
    found: dict[str, str] = {}
    name = None
    fenced = False
    for line in text.splitlines(keepends=True):
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("#"):
            name = line[4:].strip() if line.startswith("### ") else None
            if name:
                found[name] = ""
        if name:
            found[name] += line
    return found


def entries(section: str) -> dict[str, Parameters]:
    """Return the parameters of every entry of the ``python signature`` blocks."""
    found = {}
    for block in split(section)[0]:
        if block.kind != "python signature":
            continue
        rest = _ENTRY.sub("", block.source).strip()
        if rest:
            msg = f"Signature block has text that is not an entry: {rest!r}"
            raise ValueError(msg)
        for match in _ENTRY.finditer(block.source):
            node = ast.parse(f"def _{match.group(2)}: pass").body[0]
            assert isinstance(node, ast.FunctionDef)
            found[match.group(1)] = _from_arguments(node.args)
    return found


def _from_arguments(args: ast.arguments) -> Parameters:
    empty = inspect.Parameter.empty
    defaults: list[Any] = [empty] * (len(args.args) - len(args.defaults))
    defaults += [ast.literal_eval(d) for d in args.defaults]
    found = [(a.arg, "positional", d) for a, d in zip(args.args, defaults, strict=True)]
    for arg, value in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        default = empty if value is None else ast.literal_eval(value)
        found.append((arg.arg, "keyword", default))
    return found


def table(section: str) -> list[tuple[str, Any]] | None:
    """Return names and defaults of the parameter table of a section."""
    match = re.search(
        r"^\| Parameter \| Type \| Default \| Meaning \|\n\|[-| ]+\|\n((?:\|.*\n)*)",
        section,
        re.M,
    )
    if match is None:
        return None
    rows = []
    for line in match.group(1).splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        default = cells[2].strip("`")
        rows.append(
            (
                cells[0].strip("`"),
                inspect.Parameter.empty
                if default == "required"
                else ast.literal_eval(default),
            )
        )
    return rows


def documented_attributes(section: str) -> set[str]:
    """Return the names in the first column of the attribute table."""
    match = re.search(
        r"^\| Attribute \| Meaning \|\n\|[-| ]+\|\n((?:\|.*\n)*)", section, re.M
    )
    if match is None:
        return set()
    cells = [line.split("|")[1] for line in match.group(1).splitlines()]
    return {name for cell in cells for name in re.findall(r"`(\w+)`", cell)}


def actual(obj: Any) -> Parameters:
    """Return the parameters of a class or function, without ``self``."""
    keyword = inspect.Parameter.KEYWORD_ONLY
    return [
        (p.name, "keyword" if p.kind == keyword else "positional", p.default)
        for p in inspect.signature(obj).parameters.values()
        if p.name != "self"
    ]


def _same(a: list[tuple[Any, ...]], b: list[tuple[Any, ...]]) -> bool:
    """Compare parameter lists; ``1`` and ``1.0`` are different defaults."""
    return [(*x, type(x[-1])) for x in a] == [(*y, type(y[-1])) for y in b]


def _ours(cls: type) -> list[type]:
    return [c for c in cls.__mro__ if c.__module__.startswith("ml_sfa.")]


def public_methods(cls: type) -> set[str]:
    """Return the methods that the classes of this library define."""
    return {
        name
        for c in _ours(cls)
        for name, value in vars(c).items()
        if isinstance(value, _MEMBERS) and not name.startswith("_")
    }


def public_properties(cls: type) -> set[str]:
    """Return the properties; the page lists them with the attributes."""
    return {
        name
        for c in _ours(cls)
        for name, value in vars(c).items()
        if isinstance(value, _PROPERTIES) and not name.startswith("_")
    }


def fitted_attributes(cls: type) -> set[str]:
    """Return the public attributes ending in ``_`` that ``fit`` assigns."""
    found: set[str] = set()
    for c in _ours(cls):
        fit = vars(c).get("fit")
        if fit is None:
            continue
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fit)))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and ast.unparse(node.value) == "self"
                and node.attr.endswith("_")
                and not node.attr.startswith("_")
            ):
                found.add(node.attr)
    if found:
        found.add("feature_names_in_")  # set by scikit-learn's validate_data
    return found


def problems(name: str, obj: Any, text: str) -> list[str]:
    """Report where the section of *name* differs from *obj*."""
    section = sections(text).get(name)
    if section is None:
        return [f"{name}: no section"]
    found = []
    documented = entries(section)
    expected = actual(obj)
    if name not in documented:
        found.append(f"{name}: no signature")
    elif not _same(documented[name], expected):
        found.append(f"{name}: signature {documented[name]} differs from {expected}")
    rows = table(section)
    plain = [(p[0], p[2]) for p in expected]
    if rows is None:
        found.append(f"{name}: no parameter table")
    elif not _same(rows, plain):
        found.append(f"{name}: parameter table {rows} differs from {plain}")
    if not inspect.isclass(obj):
        return found
    methods = set() if dataclasses.is_dataclass(obj) else public_methods(obj)
    for method in sorted(methods):
        entry = documented.get(f"{name}.{method}")
        if entry is None:
            found.append(f"{name}.{method}: not documented")
        elif not _same(entry, actual(getattr(obj, method))):
            found.append(f"{name}.{method}: signature differs from the code")
    for entry_name in documented:
        owner, _, method = entry_name.partition(".")
        if owner != name or (method and method not in methods):
            found.append(f"{name}: documents {entry_name}, which does not exist")
    attributes = fitted_attributes(obj) | public_properties(obj)
    listed = documented_attributes(section)
    for attribute in sorted(attributes ^ listed):
        where = "code" if attribute in attributes else "page"
        found.append(f"{name}.{attribute}: attribute only in the {where}")
    return found
