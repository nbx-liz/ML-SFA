"""Run the Python examples of the README."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_README = Path(__file__).parents[2] / "README.md"
_EXAMPLES = re.findall(
    r"^```python\n(.*?)^```$", _README.read_text(encoding="utf-8"), re.M | re.S
)


def test_every_python_block_is_run() -> None:
    """No code block is written in a form that the extraction misses."""
    fences = re.findall(
        r"^\s*(?:```+|~~~+).*$", _README.read_text(encoding="utf-8"), re.M
    )
    opening = [fence.strip() for fence in fences[::2]]
    assert set(opening) <= {"```python", "```bash"}
    assert opening.count("```python") == len(_EXAMPLES) > 0


@pytest.mark.parametrize("source", _EXAMPLES, ids=range(len(_EXAMPLES)))
def test_readme_example_runs(source: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Each block runs on its own and prints finite results."""
    exec(compile(source, str(_README), "exec"), {"__name__": "__main__"})
    output = capsys.readouterr().out
    assert output
    assert not re.search(r"\b(nan|inf)\b", output)
