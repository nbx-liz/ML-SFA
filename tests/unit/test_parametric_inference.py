"""Tests for standard errors, coefficient names and the test for inefficiency."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult
from scipy.stats import norm

from ml_sfa._types import FloatArray, FrontierType, InefficiencyType
from ml_sfa.models import ParametricSFA
from ml_sfa.models._inference import (
    coefficient_covariance,
    likelihood_ratio_test,
    normal_log_likelihood,
)
from ml_sfa.models.parametric import build_design_matrix

DISTRIBUTIONS: list[InefficiencyType] = [
    "half-normal",
    "truncated-normal",
    "exponential",
]


def simulate(
    seed: int,
    n: int = 300,
    sigma_v: float = 0.15,
    sigma_u: float = 0.3,
    dist: str = "half-normal",
    cost: bool = False,
) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 10.0, (n, 2))
    if dist == "exponential":
        u = sigma_u * rng.exponential(1.0, n)
    else:
        u = sigma_u * np.abs(rng.normal(size=n))
    noise = sigma_v * rng.normal(size=n)
    y = 1.0 + np.log(X) @ [0.4, 0.5] + noise + (u if cost else -u)
    return X, y


# -- names -----------------------------------------------------------------


def test_names_match_the_design_matrix() -> None:
    """Each name, read as a formula, gives its column of the design matrix."""
    X = np.random.default_rng(0).uniform(1.0, 10.0, (80, 3))
    y = np.log(X).sum(axis=1) + 0.1 * np.random.default_rng(1).normal(size=80)
    model = ParametricSFA("translog").fit(X, y)
    logs = {f"ln_x{j + 1}": np.log(X[:, j]) for j in range(3)}
    Z = build_design_matrix(X, "translog")
    assert len(model.coef_names_) == Z.shape[1] == len(model.coef_)
    assert model.coef_names_[0] == "const"
    for name, column in zip(model.coef_names_[1:], Z.T[1:], strict=True):
        value = np.ones(len(X))
        for factor in name.split("*"):
            base, _, power = factor.partition("^")
            term = logs[base] if base in logs else float(base)
            value = value * term ** int(power or 1)
        np.testing.assert_allclose(value, column)


def test_names_of_a_data_frame() -> None:
    X, y = simulate(0)
    frame = pd.DataFrame(X, columns=["labor", "capital"])
    model = ParametricSFA().fit(frame, y)
    assert model.coef_names_ == ["const", "ln_labor", "ln_capital"]
    assert model.fit(X, y).coef_names_ == ["const", "ln_x1", "ln_x2"]


# -- standard errors ---------------------------------------------------------


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("frontier", ["cobb-douglas", "translog"])
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_standard_errors_match_exact_derivatives(
    dist: InefficiencyType, frontier: FrontierType, cost: bool
) -> None:
    """A separately written likelihood, in natural parameters, agrees to 1%."""
    torch = pytest.importorskip("torch")
    X, y = simulate(3, n=600, dist=dist, cost=cost)
    model = ParametricSFA(frontier, dist, cost=cost, tol=1e-13).fit(X, y)
    Z = torch.tensor(build_design_matrix(X, frontier))
    target = torch.tensor(y)
    k = Z.shape[1]
    sign = -1.0 if cost else 1.0

    def log_likelihood(p):  # type: ignore[no-untyped-def]
        e = sign * (target - Z @ p[:k])
        sv, su = p[k], p[k + 1]
        if dist == "exponential":
            tail = torch.special.ndtr(-e / sv - sv / su)
            return (-su.log() + sv**2 / (2 * su**2) + e / su + tail.log()).sum()
        mu = p[k + 2] if dist == "truncated-normal" else torch.zeros(())
        s = (sv**2 + su**2).sqrt()
        tail = torch.special.ndtr((mu * sv / su - e * su / sv) / s)
        density = -0.5 * ((e + mu) / s) ** 2 - s.log() - 0.5 * np.log(2 * np.pi)
        return (density + tail.log() - torch.special.ndtr(mu / su).log()).sum()

    params = [*model.coef_, model.sigma_v_, model.sigma_u_]
    if dist == "truncated-normal":
        params.append(model.mu_)
    point = torch.tensor(params, dtype=torch.float64)
    assert float(log_likelihood(point)) == pytest.approx(model.log_likelihood_)
    hessian = torch.autograd.functional.hessian(log_likelihood, point).numpy()
    expected = np.sqrt(np.diag(np.linalg.inv(-hessian)))[:k]
    np.testing.assert_allclose(model.coef_table()["std_error"], expected, rtol=0.01)


def test_table_columns() -> None:
    X, y = simulate(1)
    model = ParametricSFA().fit(X, y)
    table = model.coef_table(alpha=0.1)
    assert list(table.index) == model.coef_names_
    assert list(table.columns) == [
        "estimate",
        "std_error",
        "z",
        "p_value",
        "ci_lower",
        "ci_upper",
    ]
    np.testing.assert_array_equal(table["estimate"], model.coef_)
    np.testing.assert_allclose(table["z"], table["estimate"] / table["std_error"])
    np.testing.assert_allclose(table["p_value"], 2 * norm.sf(np.abs(table["z"])))
    width = norm.ppf(0.95) * table["std_error"]
    np.testing.assert_allclose(table["ci_lower"], table["estimate"] - width)
    np.testing.assert_allclose(table["ci_upper"], table["estimate"] + width)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan")])
def test_invalid_alpha(alpha: float) -> None:
    X, y = simulate(1)
    with pytest.raises(ValueError, match="alpha"):
        ParametricSFA().fit(X, y).coef_table(alpha=alpha)


def test_units_of_the_inputs_do_not_matter() -> None:
    """Slopes and their standard errors stay the same for other units."""
    X, y = simulate(2)
    a = ParametricSFA(tol=1e-13).fit(X, y).coef_table()["std_error"]
    b = ParametricSFA(tol=1e-13).fit(X * [1e3, 1e-3], y).coef_table()["std_error"]
    np.testing.assert_allclose(a.iloc[1:], b.iloc[1:], rtol=1e-3)


@pytest.mark.parametrize("method", ["coef_table", "inefficiency_test"])
def test_needs_fit(method: str) -> None:
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        getattr(ParametricSFA(), method)()


# -- cases without a regular maximum -----------------------------------------


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_no_inefficiency_gives_least_squares_errors(
    dist: InefficiencyType, cost: bool
) -> None:
    X, y = simulate(0, sigma_u=0.5, cost=not cost)  # skewed the wrong way
    model = ParametricSFA(inefficiency=dist, cost=cost).fit(X, y)
    with pytest.warns(UserWarning, match="no inefficiency"):
        table = model.coef_table()
    Z = build_design_matrix(X, "cobb-douglas")
    residuals = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    expected = np.sqrt(residuals.var() * np.diag(np.linalg.inv(Z.T @ Z)))
    np.testing.assert_allclose(table["std_error"], expected)


@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_no_noise_gives_nan(dist: InefficiencyType) -> None:
    X, y = simulate(0, n=60, sigma_v=1e-9, sigma_u=0.5, dist=dist)
    model = ParametricSFA(inefficiency=dist).fit(X, y)
    if model.sigma_u_ / model.sigma_v_ < 1e3:
        pytest.fail("the data must make the noise vanish")
    with pytest.warns(UserWarning, match="sigma_v"):
        table = model.coef_table()
    assert table[["std_error", "z", "p_value", "ci_lower"]].isna().all(axis=None)
    np.testing.assert_array_equal(table["estimate"], model.coef_)
    with pytest.warns(UserWarning, match="sigma_v"):
        assert np.isnan(model.inefficiency_test().p_value)


@pytest.mark.parametrize("collinear", [False, True])
@pytest.mark.parametrize("cost", [False, True])
def test_size_in_small_samples(cost: bool, collinear: bool) -> None:
    """Small samples without inefficiency are not rejected more often than 5%.

    The noise estimate vanishes in about a tenth of them. The statistic is then
    large, although there is no inefficiency.
    """
    rejected, unknown = 0, 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        X = rng.uniform(1.0, 10.0, (30, 2))
        y = 0.2 * np.log(X).sum(axis=1) + 0.2 * rng.normal(size=30)
        if collinear:
            X = np.column_stack([X, X[:, 0]])
        model = ParametricSFA(cost=cost).fit(X, y)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p_value = model.inefficiency_test().p_value
        assert np.isnan(p_value) == bool(caught)
        unknown += int(np.isnan(p_value))
        rejected += int(p_value < 0.05)
    assert unknown > 0
    assert rejected / 300 <= 0.08


def _fit_without_inefficiency(
    X: FloatArray,
    y: FloatArray,
    dist: InefficiencyType,
    cost: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> ParametricSFA:
    """Replace the optimiser by one that stops at least squares."""

    def stop(
        self: ParametricSFA, start: FloatArray, Z: FloatArray, y: FloatArray
    ) -> OptimizeResult:
        x = start.copy()
        x[Z.shape[1] :] = 0.0
        x[Z.shape[1] + 1] = -12.0
        return OptimizeResult(x=x, fun=self._neg_log_likelihood(x, Z, y))

    monkeypatch.setattr(ParametricSFA, "_optimise", stop)
    return ParametricSFA(inefficiency=dist, cost=cost).fit(X, y)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("dist", DISTRIBUTIONS)
def test_stop_at_no_inefficiency_is_noticed(
    dist: InefficiencyType, cost: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optimiser stops at sigma_u near 0 although the data are skewed."""
    X, y = simulate(0, cost=cost)
    model = _fit_without_inefficiency(X, y, dist, cost, monkeypatch)
    with pytest.warns(UserWarning, match="maximum"):
        assert model.coef_table()["std_error"].isna().all()
    if dist != "truncated-normal":
        with pytest.warns(UserWarning, match="maximum"):
            assert np.isnan(model.inefficiency_test().p_value)


@pytest.mark.parametrize(
    ("offset", "curvature", "accepted"),
    [(0.1, 1.0, True), (0.9, 1.0, False), (0.0, 1e-8, False), (0.0, -1.0, False)],
)
def test_checks_of_the_maximum(offset: float, curvature: float, accepted: bool) -> None:
    """A quadratic function shows the effect of each check alone.

    ``offset`` is the distance to the maximum in standard errors.
    """
    rng = np.random.default_rng(0)
    Z = np.column_stack([np.ones(50), rng.normal(size=50)])
    y = rng.normal(size=50)

    def nll(p: FloatArray, design: FloatArray, output: FloatArray) -> float:
        return float(
            0.5 * np.sum((p[:2] - [offset, 0.0]) ** 2)
            + 0.5 * curvature * p[2] ** 2
            + 0.5 * p[3] ** 2
        )

    result = coefficient_covariance(
        nll, np.zeros(4), Z, y, cost=False, lr_statistic=5.0, max_mu_ratio=10.0
    )
    assert np.isfinite(result.matrix).all() == accepted
    assert result.regular == accepted


def test_large_samples_may_lose_more_likelihood() -> None:
    """The tolerance of the optimiser is relative, so its loss grows with n."""

    def check(n: int) -> bool:
        y = np.tile([-1.0, 1.0], n // 2)
        return coefficient_covariance(
            lambda p, design, output: 0.0,
            np.zeros(3),
            np.ones((n, 1)),
            y,
            cost=False,
            lr_statistic=-0.3,
            max_mu_ratio=10.0,
        ).regular

    assert not check(1000)
    assert check(500_000)


def test_two_level_input_in_a_translog_model() -> None:
    """Its square is collinear, but the test for inefficiency still works."""
    X, y = simulate(0)
    levels = np.random.default_rng(1).integers(1, 3, len(X)).astype(float)
    model = ParametricSFA("translog").fit(np.column_stack([X, levels]), y)
    with pytest.warns(UserWarning, match="collinear"):
        assert model.coef_table()["std_error"].isna().all()
    assert model.inefficiency_test().p_value < 0.05


def test_collinear_inputs_do_not_hide_an_early_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = simulate(0)
    model = _fit_without_inefficiency(
        np.column_stack([X, X[:, 0]]), y, "half-normal", False, monkeypatch
    )
    with pytest.warns(UserWarning, match="maximum"):
        assert np.isnan(model.inefficiency_test().p_value)


def test_tiny_gain_is_no_inefficiency() -> None:
    assert likelihood_ratio_test(5e-4).p_value == 1.0
    assert likelihood_ratio_test(5e-3).p_value < 0.5


def test_mu_on_its_bound_gives_nan() -> None:
    X, y = simulate(0, sigma_v=0.05, sigma_u=0.5, dist="exponential")
    model = ParametricSFA(inefficiency="truncated-normal").fit(X, y)
    assert abs(model.mu_ / model.sigma_u_) == pytest.approx(10.0)
    with pytest.warns(UserWarning, match="mu"):
        assert model.coef_table()["std_error"].isna().all()


@pytest.mark.parametrize("max_iter", [1, 5])
def test_early_stop_gives_nan(max_iter: int) -> None:
    """Fits worse and better than least squares, but not at the maximum."""
    X, y = simulate(0)
    model = ParametricSFA("translog", max_iter=max_iter).fit(X, y)
    Z = build_design_matrix(X, "translog")
    assert (model.log_likelihood_ > normal_log_likelihood(Z, y)) == (max_iter == 5)
    with pytest.warns(UserWarning, match="maximum"):
        assert model.coef_table()["std_error"].isna().all()
    with pytest.warns(UserWarning, match="maximum"):
        result = model.inefficiency_test()
    assert np.isnan(result.statistic)
    assert np.isnan(result.p_value)


def test_collinear_inputs_give_nan() -> None:
    X, y = simulate(0)
    model = ParametricSFA().fit(np.column_stack([X, X[:, 0]]), y)
    with pytest.warns(UserWarning, match="collinear"):
        assert model.coef_table()["std_error"].isna().all()


def test_collinear_inputs_without_inefficiency() -> None:
    X, y = simulate(0, sigma_u=0.5, cost=True)  # skewed the wrong way
    model = ParametricSFA().fit(np.column_stack([X, X[:, 0]]), y)
    with pytest.warns(UserWarning, match="collinear"):
        assert model.coef_table()["std_error"].isna().all()
    assert model.inefficiency_test().p_value == 1.0


def test_fit_and_regular_table_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ParametricSFA().fit(*simulate(0, sigma_u=0.5, cost=True))
        ParametricSFA().fit(*simulate(0)).coef_table()


# -- likelihood ratio test ---------------------------------------------------


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_likelihood_without_inefficiency(dist: InefficiencyType, cost: bool) -> None:
    """For sigma_u near 0 the frontier likelihood is that of least squares."""
    X, y = simulate(0)
    Z = build_design_matrix(X, "translog")
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    log_sigma = np.log((y - Z @ beta).std())
    model = ParametricSFA("translog", dist, cost=cost)
    params = np.append(beta, [log_sigma, log_sigma + np.log(1e-6)])
    assert -model._neg_log_likelihood(params, Z, y) == pytest.approx(
        normal_log_likelihood(Z, y), abs=1e-3
    )


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_inefficiency_test_values(dist: InefficiencyType, cost: bool) -> None:
    X, y = simulate(0, dist=dist, cost=cost)
    model = ParametricSFA(inefficiency=dist, cost=cost).fit(X, y)
    result = model.inefficiency_test()
    Z = build_design_matrix(X, "cobb-douglas")
    expected = 2.0 * (model.log_likelihood_ - normal_log_likelihood(Z, y))
    assert result.statistic == pytest.approx(expected)
    assert result.p_value == pytest.approx(norm.sf(np.sqrt(expected)))
    wrong_way = ParametricSFA(inefficiency=dist, cost=not cost).fit(X, y)
    assert wrong_way.inefficiency_test().statistic == 0.0
    assert wrong_way.inefficiency_test().p_value == 1.0


def test_inefficiency_test_truncated_normal() -> None:
    model = ParametricSFA(inefficiency="truncated-normal").fit(*simulate(0))
    with pytest.raises(NotImplementedError, match="mu"):
        model.inefficiency_test()


# -- refit and estimates -----------------------------------------------------


def test_refit_replaces_the_stored_values() -> None:
    X, y = simulate(0)
    model = ParametricSFA("translog").fit(*simulate(5, sigma_u=0.5, cost=True))
    model.set_params(frontier="cobb-douglas").fit(X, y)
    fresh = ParametricSFA().fit(X, y)
    pd.testing.assert_frame_equal(model.coef_table(), fresh.coef_table())
    assert model.inefficiency_test() == fresh.inefficiency_test()


def test_changed_parameter_after_fit_does_not_change_the_test() -> None:
    model = ParametricSFA().fit(*simulate(0))
    before = model.inefficiency_test()
    model.set_params(cost=True)
    assert model.inefficiency_test() == before


# -- simulation studies ------------------------------------------------------


def test_coverage_of_the_confidence_intervals() -> None:
    hits = []
    for seed in range(500):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # samples without inefficiency
            table = ParametricSFA().fit(*simulate(seed)).coef_table()
        slopes = table.iloc[1:]
        hits.append((slopes.ci_lower < [0.4, 0.5]) & (slopes.ci_upper > [0.4, 0.5]))
    coverage = np.mean(hits, axis=0)
    assert np.all((coverage >= 0.92) & (coverage <= 0.98)), coverage


@pytest.mark.parametrize("dist", ["half-normal", "exponential"])
def test_size_and_power(dist: InefficiencyType) -> None:
    def rejected(sigma_u: float) -> float:
        p = [
            ParametricSFA(inefficiency=dist)
            .fit(*simulate(seed, sigma_u=sigma_u, dist=dist))
            .inefficiency_test()
            .p_value
            for seed in range(500)
        ]
        return float(np.mean(np.array(p) < 0.05))

    size, power = rejected(0.0), rejected(0.3)
    assert 0.02 <= size <= 0.08, size
    assert power > 0.9, power
