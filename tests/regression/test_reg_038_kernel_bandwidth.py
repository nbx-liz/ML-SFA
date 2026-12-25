"""Regression tests for issue #38: KernelSFA was too local and used X in levels."""

from __future__ import annotations

import numpy as np
import pytest

from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models import KernelSFA, ParametricSFA


@pytest.mark.parametrize("cost", [False, True])
def test_error_is_close_to_translog(cost: bool) -> None:
    """The median ratio was 1.40 (production) and 1.31 (cost) before."""
    ratios = []
    for seed in range(5):
        ds = simulate_sfa(
            n_obs=100, n_inputs=2, sigma_v=0.15, sigma_u=0.3, cost=cost, seed=seed
        )
        errors = [
            np.sqrt(
                np.mean((model.fit(ds.X, ds.y).efficiency(ds.X, ds.y) - ds.te) ** 2)
            )
            for model in (
                KernelSFA(cost=cost, seed=0),
                ParametricSFA("translog", cost=cost),
            )
        ]
        ratios.append(errors[0] / errors[1])
    assert np.median(ratios) < 1.15


@pytest.mark.parametrize("bandwidth", ["auto", "scott", 0.5])
def test_units_of_the_inputs_do_not_matter(bandwidth: float | str) -> None:
    """The model uses ln X, so a unit only shifts the inputs.

    Rounding moves the end point of some local fits, by about 0.01 at most.
    """
    ds = simulate_sfa(n_obs=60, n_inputs=2, seed=0)
    units = np.array([1e6, 1e-6])
    model = KernelSFA(bandwidth=bandwidth, seed=0)
    expected = model.fit(ds.X, ds.y).efficiency(ds.X, ds.y)
    result = model.fit(ds.X * units, ds.y).efficiency(ds.X * units, ds.y)
    assert np.mean(np.abs(result - expected)) < 2e-3
    assert np.max(np.abs(result - expected)) < 0.05


def test_scott_and_numbers() -> None:
    """``bandwidth_`` holds Scott's rule for ln X, or the given number."""
    ds = simulate_sfa(n_obs=50, n_inputs=2, seed=0)
    scott = KernelSFA(bandwidth="scott", seed=0).fit(ds.X, ds.y).bandwidth_
    np.testing.assert_allclose(scott, 50 ** (-1 / 6) * np.log(ds.X).std(axis=0))
    number = KernelSFA(bandwidth=0.7, seed=0).fit(ds.X, ds.y).bandwidth_
    np.testing.assert_array_equal(number, [0.7, 0.7])


def test_auto_bandwidth_follows_the_shape_of_the_frontier() -> None:
    """Wide for a line in ln X, narrow for strong bends."""
    rng = np.random.default_rng(0)
    ln_x = np.log(rng.uniform(1.0, 10.0, size=(200, 1)))
    errors = rng.normal(0.0, 0.1, 200) - np.abs(rng.normal(0.0, 0.3, 200))
    factors = [
        KernelSFA()._compute_bandwidth(ln_x, f + errors)
        / KernelSFA(bandwidth="scott")._compute_bandwidth(ln_x, f)
        for f in (0.5 * ln_x[:, 0], np.sin(3.0 * ln_x[:, 0]))
    ]
    np.testing.assert_allclose(np.ravel(factors), [4.5, 1.0])


def test_strong_bends_are_followed() -> None:
    """A fixed wide bandwidth has 1.5 times the error of translog here."""
    ratios = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.uniform(1.0, 10.0, size=(200, 1))
        u = np.abs(rng.normal(0.0, 0.3, 200))
        frontier = 0.5 * np.log(X[:, 0]) + 0.4 * np.sin(3.0 * np.log(X[:, 0]))
        y = frontier + rng.normal(0.0, 0.05, 200) - u
        errors = [
            np.sqrt(np.mean((model.fit(X, y).efficiency(X, y) - np.exp(-u)) ** 2))
            for model in (KernelSFA(seed=0), ParametricSFA("translog"))
        ]
        ratios.append(errors[0] / errors[1])
    assert np.median(ratios) < 0.8


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_inputs_must_be_positive(value: float) -> None:
    """The logarithm needs positive inputs."""
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    X = ds.X.copy()
    X[3, 1] = value
    model = KernelSFA(seed=0)
    with pytest.raises(ValueError, match="strictly positive"):
        model.fit(X, ds.y)
    assert not hasattr(model, "_frontier_hat")


def test_other_inputs_in_small_units_are_noticed() -> None:
    """An absolute tolerance took all inputs below 1e-8 for the training data."""
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    X = ds.X * 1e-12
    model = KernelSFA(seed=0).fit(X, ds.y)
    with pytest.raises(NotImplementedError, match="out-of-sample"):
        model.predict(X[::-1])
