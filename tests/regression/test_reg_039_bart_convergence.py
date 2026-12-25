"""Regression tests for issue #39: BARTFrontierSFA did not converge."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pm = pytest.importorskip("pymc")

import pytensor  # noqa: E402
import pytensor.tensor as pt  # noqa: E402
import xarray as xr  # noqa: E402

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models import bart_frontier  # noqa: E402
from ml_sfa.models._bart_error import (  # noqa: E402
    composite_error_logp,
    draw_inefficiency,
    mean_inefficiency,
)
from ml_sfa.models.bart_frontier import BARTFrontierSFA  # noqa: E402
from ml_sfa.models.parametric import _nll_exponential, _nll_half_normal  # noqa: E402
from ml_sfa.utils.distributions import Exponential, HalfNormal  # noqa: E402

_NLL = {"half-normal": _nll_half_normal, "exponential": _nll_exponential}
_DISTRIBUTION = {"half-normal": HalfNormal(), "exponential": Exponential()}


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("sigmas", [(0.2, 0.4), (0.5, 0.05), (0.01, 0.5)])
def test_likelihood_matches_the_parametric_model(
    inefficiency: str, cost: bool, sigmas: tuple[float, float]
) -> None:
    """The likelihood of the sampler is the one of ``ParametricSFA``."""
    epsilon = np.linspace(-1.0, 1.0, 21)
    result = composite_error_logp(epsilon if cost else -epsilon, *sigmas, inefficiency)
    params = np.array([0.0, *np.log(sigmas)])
    expected = -_NLL[inefficiency](params, np.ones((21, 1)), epsilon, cost)
    assert float(result.sum().eval()) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
@pytest.mark.parametrize("sigmas", [(1e-4, 1.0), (1.0, 1e-4)])
def test_likelihood_is_finite_for_extreme_scales(
    inefficiency: str, sigmas: tuple[float, float]
) -> None:
    """The sampler visits such values during tuning."""
    result = composite_error_logp(np.array([-3.0, 0.0, 3.0]), *sigmas, inefficiency)
    assert np.isfinite(result.eval()).all()


def _value_and_gradient(inefficiency: str) -> tuple[Any, Any]:
    """Log-likelihood of five errors and its gradient, for the log scales."""
    log_sigmas = pt.dvector("log_sigmas")
    sigma_v, sigma_u = pt.exp(log_sigmas[0]), pt.exp(log_sigmas[1])
    shortfall = np.array([-3.0, -0.1, 0.0, 0.1, 3.0])
    total = composite_error_logp(shortfall, sigma_v, sigma_u, inefficiency).sum()
    return (
        pytensor.function([log_sigmas], total),
        pytensor.function([log_sigmas], pytensor.grad(total, log_sigmas)),
    )


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
def test_gradient_matches_finite_differences(inefficiency: str) -> None:
    """A wrong gradient would mislead the sampler without an error."""
    value, gradient = _value_and_gradient(inefficiency)
    step = 1e-3
    for sigmas in [(0.2, 0.4), (0.5, 0.05), (0.05, 0.5)]:
        at = np.log(sigmas)
        expected = [
            (value(at + d) - value(at - d)) / (2.0 * step) for d in step * np.eye(2)
        ]
        np.testing.assert_allclose(gradient(at), expected, rtol=1e-4)


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
def test_gradient_is_finite_for_extreme_scales(inefficiency: str) -> None:
    """One infinite gradient would stop a chain."""
    _, gradient = _value_and_gradient(inefficiency)
    for sigmas in [(1e-4, 1.0), (1.0, 1e-4), (1e-3, 1e-3)]:
        assert np.isfinite(gradient(np.log(sigmas))).all()


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
def test_draws_have_the_exact_conditional_mean(inefficiency: str) -> None:
    """``u`` given the error, as in the JLMS estimator."""
    epsilon = np.array([-1.0, -0.2, 0.0, 0.3, 1.0])
    shape = (4, 10_000)
    draws = draw_inefficiency(
        np.broadcast_to(-epsilon, (*shape, 5)),
        np.full(shape, 0.2),
        np.full(shape, 0.4),
        inefficiency,
        np.random.default_rng(0),
    )
    assert draws.shape == (*shape, 5)
    assert draws.min() >= 0.0
    expected = _DISTRIBUTION[inefficiency].conditional_mean(epsilon, 0.2, 0.4)
    np.testing.assert_allclose(draws.mean(axis=(0, 1)), expected, atol=0.004)


@pytest.mark.parametrize("inefficiency", ["half-normal", "exponential"])
def test_draws_are_finite_far_in_the_tail(inefficiency: str) -> None:
    """An error of 100 noise standard deviations against the inefficiency."""
    draws = draw_inefficiency(
        np.full((1, 1000, 1), -1.0),
        np.full((1, 1000), 0.01),
        np.full((1, 1000), 0.5),
        inefficiency,
        np.random.default_rng(0),
    )
    assert np.isfinite(draws).all()
    assert 0.0 <= draws.min() < draws.max() < 0.01


def _fake_sampling(
    monkeypatch: pytest.MonkeyPatch, *, chains: int, shift: float
) -> list[dict[str, Any]]:
    """Replace the sampler; the chains differ by *shift*."""
    calls: list[dict[str, Any]] = []

    def sample(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        rng = np.random.default_rng(0)
        level = shift * np.arange(chains)[:, None]
        dims = ("chain", "draw")
        mean = rng.normal(0.0, 0.1, size=(chains, 200, 30))
        return SimpleNamespace(
            posterior=xr.Dataset(
                {
                    "sigma_v": (dims, 0.2 + rng.uniform(size=(chains, 200))),
                    "sigma_u": (dims, 0.3 + rng.uniform(size=(chains, 200))),
                    "mu": ((*dims, "obs"), mean + level[..., None]),
                }
            )
        )

    monkeypatch.setattr(bart_frontier.pm, "sample", sample)
    return calls


@pytest.mark.parametrize("cost", [False, True])
def test_frontier_is_the_mean_shifted_by_the_mean_inefficiency(
    monkeypatch: pytest.MonkeyPatch, cost: bool
) -> None:
    """The trees model the mean of ``y``; the frontier lies above or below it."""
    _fake_sampling(monkeypatch, chains=2, shift=0.0)
    ds = simulate_sfa(n_obs=30, n_inputs=2, cost=cost, seed=0)
    model = BARTFrontierSFA(cost=cost, seed=0).fit(ds.X, ds.y)
    level = mean_inefficiency(model.sigma_u_, "half-normal")
    mean = model._trace.posterior["mu"].mean(("chain", "draw")).values
    expected = mean - level if cost else mean + level
    np.testing.assert_allclose(model.predict(ds.X), expected)


def test_converged_fit_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """``max_rhat_`` is close to 1 when all chains agree."""
    calls = _fake_sampling(monkeypatch, chains=4, shift=0.0)
    ds = simulate_sfa(n_obs=30, n_inputs=2, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = BARTFrontierSFA(seed=0).fit(ds.X, ds.y)
    assert 0.99 < model.max_rhat_ < 1.05
    assert calls[0]["pgbart"]["batch"] == (1.0, 1.0)  # all trees in every step


def test_different_chains_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warning names the parameters to raise."""
    _fake_sampling(monkeypatch, chains=4, shift=0.2)
    ds = simulate_sfa(n_obs=30, n_inputs=2, seed=0)
    with pytest.warns(UserWarning, match="R-hat.*n_tune.*n_draws"):
        model = BARTFrontierSFA(seed=0).fit(ds.X, ds.y)
    assert model.max_rhat_ > 1.2


def test_one_chain_cannot_be_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing check must not look like a passed one."""
    _fake_sampling(monkeypatch, chains=1, shift=0.0)
    ds = simulate_sfa(n_obs=30, n_inputs=2, seed=0)
    with pytest.warns(UserWarning, match="n_chains"):
        model = BARTFrontierSFA(n_chains=1, seed=0).fit(ds.X, ds.y)
    assert np.isnan(model.max_rhat_)
