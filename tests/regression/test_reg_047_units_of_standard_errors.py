"""Regression test for issue #47: false warning when y has extreme units."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models.parametric import ParametricSFA


@pytest.mark.parametrize("scale", [1e-9, 1e-4, 1e12])
@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
@pytest.mark.parametrize("cost", [False, True])
def test_standard_errors_follow_the_units_of_y(
    scale: float, inefficiency: Any, cost: bool
) -> None:
    """Other units of ``y`` only change the units of the standard errors."""
    ds = simulate_sfa(
        n_obs=300,
        n_inputs=2,
        inefficiency_dist=inefficiency,
        sigma_v=0.15,
        sigma_u=0.3,
        cost=cost,
        seed=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        errors = [
            ParametricSFA(inefficiency=inefficiency, cost=cost)
            .fit(ds.X, ds.y * unit)
            .coef_table()["std_error"]
            .to_numpy()
            for unit in (1.0, scale)
        ]
    assert np.isfinite(errors[0]).all()
    np.testing.assert_allclose(errors[1] / scale, errors[0], rtol=1e-3)
