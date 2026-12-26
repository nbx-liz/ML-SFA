"""Regression tests for issue #24: KernelSFA ignored arguments and failed fits."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models import kernel_frontier
from ml_sfa.models.kernel_frontier import KernelSFA


@pytest.mark.parametrize(
    ("params", "supported"),
    [
        ({"inefficiency": "exponential"}, "half-normal"),
        ({"inefficiency": "truncated-normal"}, "half-normal"),
        ({"kernel": "epanechnikov"}, "gaussian"),
        ({"bandwidth": "silverman"}, "scott"),
        ({"bandwidth": "0.5"}, "scott"),
        ({"bandwidth": 0.0}, "positive"),
        ({"bandwidth": -1.0}, "positive"),
        ({"bandwidth": float("nan")}, "positive"),
        ({"bandwidth": float("inf")}, "positive"),
        ({"bandwidth": True}, "positive"),
        ({"bandwidth": None}, "positive"),
        ({"bandwidth": np.array([1.0, 2.0])}, "positive"),
        ({"bandwidth": [1.0, 2.0]}, "positive"),
        ({"bandwidth": 10**400}, "positive"),
        ({"bandwidth": np.float32("inf")}, "positive"),
        ({"inefficiency": np.array(["half-normal", "exponential"])}, "half-normal"),
        ({"kernel": np.array(["gaussian", "uniform"])}, "gaussian"),
    ],
)
def test_unsupported_values_raise(params: dict[str, object], supported: str) -> None:
    """The error names what is supported; the constructor stays silent."""
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    model = KernelSFA(**params)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=supported) as error:
        model.fit(ds.X, ds.y)
    assert next(iter(params)) in str(error.value)
    assert not hasattr(model, "_frontier_hat")


@pytest.mark.parametrize("bandwidth", [2, np.float32(2.0), np.int64(2)])
def test_numeric_bandwidth_types(bandwidth: float) -> None:
    """Integers and NumPy scalars are valid bandwidths."""
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    expected = KernelSFA(bandwidth=2.0, seed=0).fit(ds.X, ds.y).predict(ds.X)
    result = KernelSFA(bandwidth=bandwidth, seed=0).fit(ds.X, ds.y).predict(ds.X)
    np.testing.assert_allclose(result, expected)


def test_failed_local_fit_uses_fallback() -> None:
    """L-BFGS-B stops at a worse point than its start for this observation."""
    ds = simulate_sfa(n_obs=300, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=0)
    index = 179
    model = KernelSFA(bandwidth="scott", seed=0)
    rng = np.random.default_rng(0)
    rng.normal(size=(index, 5))  # draws used by the observations before it
    h = model._compute_bandwidth(ds.X, ds.y)
    _, sigma_v, sigma_u, log_likelihood = model._fit_local(ds.X, ds.y, index, h, rng)
    assert -1.0 < log_likelihood < 5.0
    assert 0.0 < sigma_v < 1.0
    assert 0.0 < sigma_u < 1.0


def test_fallback_keeps_the_better_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worse Nelder-Mead result does not replace the first one."""
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    start = np.array([1.0, 0.0, 0.0, -1.0, -1.0])
    outcomes = {
        "L-BFGS-B": OptimizeResult(x=start, fun=1.0, success=False),
        "Nelder-Mead": OptimizeResult(x=start + 1.0, fun=2.0, success=True),
    }
    monkeypatch.setattr(
        kernel_frontier, "minimize", lambda *_, method, **__: outcomes[method]
    )
    model = KernelSFA(seed=0)
    h = model._compute_bandwidth(ds.X, ds.y)
    fit = model._fit_local(ds.X, ds.y, 0, h, np.random.default_rng(0))
    assert fit[0] == 1.0
    assert fit[3] == -1.0


def test_no_information_criteria() -> None:
    """The local likelihoods do not add up to the likelihood of a model."""
    ds = simulate_sfa(n_obs=30, n_inputs=2, seed=0)
    summary = KernelSFA(seed=0).fit(ds.X, ds.y).summary()
    assert np.isnan(summary.aic)
    assert np.isnan(summary.bic)
    assert np.isfinite(summary.log_likelihood)
