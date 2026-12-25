"""Regression tests for #44: the units of the data stopped the optimiser early."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ml_sfa._types import FloatArray, FrontierType, InefficiencyType
from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models import ParametricSFA
from ml_sfa.models._inference import normal_log_likelihood, orthogonal_basis
from ml_sfa.models.parametric import build_design_matrix

DISTRIBUTIONS: list[InefficiencyType] = [
    "half-normal",
    "truncated-normal",
    "exponential",
]


def simulate(seed: int, *, cost: bool = False) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 10.0, (300, 2))
    u = 0.3 * np.abs(rng.normal(size=300))
    noise = 0.15 * rng.normal(size=300)
    return X, 1.0 + np.log(X) @ [0.4, 0.5] + noise + (u if cost else -u)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("frontier", ["cobb-douglas", "translog"])
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_units_of_y_do_not_matter(
    dist: InefficiencyType, frontier: FrontierType, cost: bool
) -> None:
    X, y = simulate(0, cost=cost)
    base = ParametricSFA(frontier, dist, cost=cost).fit(X, y)
    assert base.sigma_u_ > 0.1
    for factor in (0.01, 100.0):
        model = ParametricSFA(frontier, dist, cost=cost).fit(X, factor * y)
        shift = len(y) * np.log(factor)
        assert model.log_likelihood_ + shift == pytest.approx(
            base.log_likelihood_, abs=0.01
        )
        np.testing.assert_allclose(
            model.get_inefficiency(X, factor * y) / factor,
            base.get_inefficiency(X, y),
            atol=0.01,
        )


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("frontier", ["cobb-douglas", "translog"])
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_units_of_the_inputs_do_not_matter(
    dist: InefficiencyType, frontier: FrontierType, cost: bool
) -> None:
    X, y = simulate(1, cost=cost)
    base = ParametricSFA(frontier, dist, cost=cost).fit(X, y)
    for factor in (1e-6, 1e6):
        model = ParametricSFA(frontier, dist, cost=cost).fit(factor * X, y)
        assert model.log_likelihood_ == pytest.approx(base.log_likelihood_, abs=0.01)
        np.testing.assert_allclose(
            model.efficiency(factor * X, y), base.efficiency(X, y), atol=0.01
        )


@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_large_units_give_the_same_inference_without_warning(
    dist: InefficiencyType,
) -> None:
    X, y = simulate(0)
    base = ParametricSFA("translog", dist).fit(X, y)
    model = ParametricSFA("translog", dist).fit(1e6 * X, 1000.0 * y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.inefficiency_test().statistic == pytest.approx(
            base.inefficiency_test().statistic, abs=0.01
        )
        assert np.isfinite(model.coef_table()["std_error"]).all()


@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_reported_likelihood_belongs_to_the_estimates(dist: InefficiencyType) -> None:
    """The estimates and the likelihood are transformed back consistently."""
    X, y = simulate(2)
    model = ParametricSFA("translog", dist).fit(1e3 * X, 50.0 * y)
    params = [*model.coef_, np.log(model.sigma_v_), np.log(model.sigma_u_)]
    if dist == "truncated-normal":
        params.append(model.mu_ / model.sigma_u_)
    Z = build_design_matrix(1e3 * X, "translog")
    value = -model._neg_log_likelihood(np.array(params), Z, 50.0 * y)
    assert model.log_likelihood_ == pytest.approx(value, abs=1e-5)


@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_weak_inefficiency_reaches_the_maximum(dist: InefficiencyType) -> None:
    """These likelihoods are very flat; a loose tolerance stops too early."""
    for seed in (2, 26, 141):
        rng = np.random.default_rng(seed)
        X = rng.uniform(1.0, 10.0, (300, 2))
        rng.normal(size=300)
        y = 1.0 + np.log(X) @ [0.4, 0.5] + 0.15 * rng.normal(size=300)
        model = ParametricSFA(inefficiency=dist).fit(X, y)
        assert model._covariance.regular


def test_two_starting_points_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """With almost no noise, one starting point can end in a worse maximum."""
    ds = simulate_sfa(
        n_obs=100,
        n_inputs=2,
        sigma_v=0.05,
        sigma_u=0.3,
        inefficiency_dist="exponential",
        seed=8,
    )
    model = ParametricSFA("translog").fit(ds.X, ds.y)
    init = ParametricSFA._init_params
    monkeypatch.setattr(
        ParametricSFA, "_init_params", lambda self, r, k: init(self, r, k)[:1]
    )
    single = ParametricSFA("translog").fit(ds.X, ds.y)
    assert model.log_likelihood_ > single.log_likelihood_ + 1.0


def test_collinear_inputs_give_the_fit_without_the_copy() -> None:
    X, y = simulate(0)
    base = ParametricSFA().fit(X, y)
    double = np.column_stack([X, X[:, 0]])
    model = ParametricSFA().fit(double, 100.0 * y)
    np.testing.assert_allclose(
        model.predict(double) / 100.0, base.predict(X), atol=1e-3
    )
    assert model.coef_[1] == pytest.approx(model.coef_[3])


def test_exact_data_give_finite_results() -> None:
    X = np.random.default_rng(0).uniform(1.0, 10.0, (50, 2))
    for y in (np.log(X) @ [0.4, 0.5], np.zeros(50), np.full(50, 7.0)):
        model = ParametricSFA().fit(X, y)
        assert np.isfinite(model.log_likelihood_)
        np.testing.assert_allclose(model.predict(X), y, atol=1e-3)
        assert np.isfinite(model.efficiency(X, y)).all()


def test_orthogonal_basis() -> None:
    rng = np.random.default_rng(0)
    Z = np.column_stack([np.ones(40), rng.normal(5.0, 1.0, (40, 2))])
    Q, to_beta = orthogonal_basis(np.column_stack([Z, Z[:, 1]]))
    assert Q.shape == (40, 3)
    np.testing.assert_allclose(Q.T @ Q, 40.0 * np.eye(3), atol=1e-10)
    y = rng.normal(size=40)
    beta = to_beta @ (Q.T @ y / 40.0)
    residuals = y - np.column_stack([Z, Z[:, 1]]) @ beta
    assert -20.0 * (
        np.log(2.0 * np.pi) + np.log(np.mean(residuals**2)) + 1.0
    ) == pytest.approx(normal_log_likelihood(Z, y))
