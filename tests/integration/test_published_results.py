"""Published log-likelihoods of a cost frontier for 123 electricity firms (#59).

The data and the reference values are those of FronPy, see ``tests/data/README.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_sfa.models import ParametricSFA

ROOT = Path(__file__).parents[2]
_REFERENCE = {"half-normal": 66.86490654, "exponential": 67.96088434}


@pytest.mark.parametrize("inefficiency", sorted(_REFERENCE))
def test_electricity_costs(inefficiency: str) -> None:
    """Column 0 is the log cost, column 1 the constant, the others are logarithms."""
    data = np.loadtxt(ROOT / "tests/data/electricity.csv", delimiter=",")
    assert data.shape == (123, 6)
    model = ParametricSFA(inefficiency=inefficiency, cost=True)
    model.fit(np.exp(data[:, 2:]), data[:, 0])
    assert model.log_likelihood() == pytest.approx(_REFERENCE[inefficiency], abs=1e-6)


def test_page_has_the_reference_values() -> None:
    """``docs/validation.md`` shows the values that are tested here."""
    page = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    for value in _REFERENCE.values():
        assert f"| {value:.6f} | {value:.6f} |" in page
