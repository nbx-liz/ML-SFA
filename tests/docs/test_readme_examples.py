"""Run the Python examples of the README."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_README = Path(__file__).parents[2] / "README.md"
_EXAMPLES = re.findall(r"^```python\n(.*?)^```$", _README.read_text(), re.M | re.S)


def test_readme_has_examples() -> None:
    """The extraction pattern still finds every Python block."""
    assert len(_EXAMPLES) == _README.read_text().count("```python")
    assert _EXAMPLES


@pytest.mark.parametrize("source", _EXAMPLES, ids=range(len(_EXAMPLES)))
def test_readme_example_runs(source: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Each block runs on its own and prints finite results."""
    exec(compile(source, str(_README), "exec"), {"__name__": "__main__"})
    output = capsys.readouterr().out
    assert output
    assert "nan" not in output
