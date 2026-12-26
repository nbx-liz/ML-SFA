"""Tests for StoNED (#77)."""

from __future__ import annotations

import builtins
import sys
import warnings

import numpy as np
import pytest
from scipy.optimize import linprog, minimize
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from ml_sfa.data import SFADataset, simulate_sfa
from ml_sfa.evaluation import compare_models
from ml_sfa.models import ParametricSFA
from ml_sfa.models._moments import moment_estimates, quasi_likelihood_estimates

pytest.importorskip("clarabel")

from ml_sfa.models import StoNED  # noqa: E402
from ml_sfa.models import _cnls as cnls_module  # noqa: E402
from ml_sfa.models import stoned as stoned_module  # noqa: E402
from ml_sfa.models._cnls import shape_constrained_regression  # noqa: E402

_KINDS = [
    (cost, returns) for cost in (False, True) for returns in stoned_module._RETURNS
]


def _data(cost: bool, n_obs: int = 60) -> SFADataset:
    return simulate_sfa(
        n_obs=n_obs, n_inputs=2, sigma_v=0.15, sigma_u=0.3, cost=cost, seed=1
    )


def _sum_of_squares_by_scipy(
    X: np.ndarray, y: np.ndarray, cost: bool, constant: bool
) -> float:
    """Solve the regression with all constraints at once."""
    X = X / X.mean(axis=0)
    y = y - y.mean()
    Z = X if constant else np.column_stack([np.ones(len(X)), X])
    n, k = Z.shape
    sign = -1.0 if cost else 1.0

    def phi(coef: np.ndarray) -> np.ndarray:
        return np.maximum(np.einsum("ij,ij->i", Z, coef.reshape(n, k)), 1e-9)

    def loss(coef: np.ndarray) -> float:
        return float(np.sum((y - np.log(phi(coef))) ** 2))

    def gradient(coef: np.ndarray) -> np.ndarray:
        value = phi(coef)
        return (Z * (-2.0 * (y - np.log(value)) / value)[:, None]).ravel()

    rows = []
    for i in range(n):
        for h in range(n):
            row = np.zeros((n, k))
            row[h] += sign * Z[i]
            row[i] -= sign * Z[i]
            rows.append(row.ravel())
    G = np.array(rows)
    bounds = ([] if constant else [(None, None)]) + [(0.0, None)] * X.shape[1]
    result = minimize(
        loss,
        np.full(n * k, 0.5),
        jac=gradient,
        method="SLSQP",
        bounds=bounds * n,
        constraints={"type": "ineq", "fun": lambda c: G @ c, "jac": lambda c: G},
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    assert result.success
    return float(result.fun)


@pytest.mark.parametrize(("cost", "returns"), _KINDS)
def test_regression_agrees_with_another_solver(cost: bool, returns: str) -> None:
    data = _data(cost, n_obs=14)
    kind = {"cost": cost, "constant": returns == "constant"}
    fitted = shape_constrained_regression(data.X, data.y, **kind)
    found = np.sum((data.y - fitted) ** 2)
    expected = _sum_of_squares_by_scipy(data.X, data.y, **kind)
    assert found == pytest.approx(expected, rel=1e-5)
    start = data.y + np.random.default_rng(1).normal(0.0, 0.5, 14)
    other = shape_constrained_regression(data.X, data.y, **kind, start=start)
    np.testing.assert_allclose(other, fitted, atol=1e-4)


@pytest.mark.parametrize(("cost", "returns"), _KINDS)
def test_shape_of_the_frontier(cost: bool, returns: str) -> None:
    """Fitted values and predictions lie on one function with the right shape."""
    data = _data(cost)
    model = StoNED(cost=cost, returns_to_scale=returns).fit(data.X, data.y)
    fitted = model.predict(data.X)
    # Slightly moved inputs are not recognised as the training data.
    moved = model.predict(data.X * (1.0 + 2e-5 * (-1.0 if cost else 1.0)))
    np.testing.assert_allclose(moved, fitted, atol=5e-4)

    rng = np.random.default_rng(2)
    first, second = data.X[rng.permutation(60)], data.X[rng.permutation(60)]
    middle = np.exp(model.predict((first + second) / 2.0))
    ends = (np.exp(model.predict(first)) + np.exp(model.predict(second))) / 2.0
    difference = (ends - middle) if cost else (middle - ends)
    assert np.all(difference > -1e-5 * middle)

    more = model.predict(first * [1.0, 0.8 if cost else 1.2])
    base = model.predict(first)
    known = ~np.isnan(more)
    assert known.sum() > 50
    assert np.all((base - more if cost else more - base)[known] > -1e-5)


@pytest.mark.parametrize("cost", [False, True])
def test_constant_returns(cost: bool) -> None:
    data = _data(cost)
    model = StoNED(cost=cost, returns_to_scale="constant").fit(data.X, data.y)
    expected = model.predict(data.X) + np.log(2.0)
    np.testing.assert_allclose(model.predict(2.0 * data.X), expected, atol=1e-5)


@pytest.mark.parametrize("cost", [False, True])
def test_undefined_frontier_is_nan_with_a_warning(cost: bool) -> None:
    data = _data(cost)
    model = StoNED(cost=cost).fit(data.X, data.y)
    outside = data.X.max(axis=0) * 2.0 if cost else data.X.min(axis=0) / 2.0
    X = np.vstack([data.X[0], outside])
    y = data.y[:2]
    for method in ("predict", "efficiency", "get_inefficiency", "get_noise"):
        arguments = (X,) if method == "predict" else (X, y)
        with pytest.warns(UserWarning, match="not defined for 1 of 2 rows") as caught:
            result = getattr(model, method)(*arguments)
        assert list(np.isnan(result)) == [False, True]
        assert {warning.filename for warning in caught} == {__file__}


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("method", ["moments", "quasi-likelihood"])
def test_results_fit_together(method: str, cost: bool) -> None:
    data = _data(cost)
    model = StoNED(cost=cost, method=method).fit(data.X, data.y)
    u = model.get_inefficiency(data.X, data.y)
    v = model.get_noise(data.X, data.y)
    assert np.all(u > 0.0)
    np.testing.assert_allclose(model.predict(data.X) + v + (u if cost else -u), data.y)
    np.testing.assert_allclose(model.efficiency(data.X, data.y), np.exp(-u))
    summary = model.summary()
    assert (summary.n_obs, summary.n_params) == (60, 182)
    assert summary.mean_efficiency == pytest.approx(np.exp(-u).mean())
    assert summary.frontier_type == ("convex" if cost else "concave")
    assert np.isnan([summary.aic, summary.bic, model.log_likelihood()]).all()


@pytest.mark.parametrize("estimate", [moment_estimates, quasi_likelihood_estimates])
def test_large_samples_give_the_true_scales(estimate: object) -> None:
    rng = np.random.default_rng(0)
    residuals = rng.normal(0.0, 0.1, 100_000) - np.abs(rng.normal(0.0, 0.3, 100_000))
    arguments = ("half-normal",) if estimate is moment_estimates else ()
    found = estimate(residuals + 5.0, *arguments)
    assert found.warning is None
    assert found.sigma_v == pytest.approx(0.1, abs=0.005)
    assert found.sigma_u == pytest.approx(0.3, abs=0.005)
    assert found.mean_u == pytest.approx(found.sigma_u * np.sqrt(2.0 / np.pi))


def test_quasi_likelihood_limits() -> None:
    rng = np.random.default_rng(0)
    u = np.abs(rng.normal(0.0, 0.3, 2000))
    wrong = quasi_likelihood_estimates(u)
    assert (wrong.sigma_u, wrong.mean_u) == (0.0, 0.0)
    assert wrong.sigma_v == pytest.approx(u.std())
    assert "no inefficiency" in str(wrong.warning)
    only = quasi_likelihood_estimates(-u)
    assert only.sigma_v < 0.01
    assert only.sigma_u == pytest.approx(0.3, abs=0.02)
    assert quasi_likelihood_estimates(np.ones(9)).sigma_v == 0.0


@pytest.mark.parametrize("method", ["moments", "quasi-likelihood"])
def test_wrong_skewness_gives_no_inefficiency(method: str) -> None:
    data = _data(True)
    with pytest.warns(UserWarning, match="found no inefficiency") as caught:
        model = StoNED(method=method).fit(data.X, data.y)
    assert {warning.filename for warning in caught} == {__file__}
    assert model.sigma_u_ == 0.0
    np.testing.assert_array_equal(model.efficiency(data.X, data.y), 1.0)


@pytest.mark.parametrize("returns", stoned_module._RETURNS)
def test_exact_output_has_no_inefficiency(returns: str) -> None:
    X = _data(False).X
    y = np.log(X @ [0.4, 0.4])
    with pytest.warns(UserWarning, match="fits the data exactly"):
        model = StoNED(returns_to_scale=returns).fit(X, y)
    np.testing.assert_array_equal(model.efficiency(X, y), 1.0)
    np.testing.assert_allclose(model.predict(X), y, atol=5e-4)


@pytest.mark.parametrize("cost", [False, True])
def test_units_do_not_matter(cost: bool) -> None:
    data = _data(cost)
    base = StoNED(cost=cost).fit(data.X, data.y)
    X, y = data.X * [1e6, 1e-4], data.y + 12.0
    other = StoNED(cost=cost).fit(X, y)
    np.testing.assert_allclose(
        other.efficiency(X, y), base.efficiency(data.X, data.y), rtol=1e-4
    )


@pytest.mark.parametrize("cost", [False, True])
def test_one_input_with_constant_returns_is_a_mean(cost: bool) -> None:
    """All hyperplanes are equal here, which once stopped the solver (#79)."""
    for seed in range(10):
        data = simulate_sfa(
            n_obs=50, n_inputs=1, sigma_v=0.15, sigma_u=0.3, cost=cost, seed=seed
        )
        fitted = shape_constrained_regression(data.X, data.y, cost=cost, constant=True)
        logarithm = np.log(data.X[:, 0])
        expected = logarithm + np.mean(data.y - logarithm)
        np.testing.assert_allclose(fitted, expected, atol=1e-5)


@pytest.mark.parametrize(("cost", "returns"), _KINDS)
def test_repeated_and_tied_inputs(cost: bool, returns: str) -> None:
    """Such data once stopped the solver (#79)."""
    kind = {"cost": cost, "constant": returns == "constant"}
    small = _data(cost, n_obs=14)
    for X in (small.X[[*range(8), *range(6)]], np.maximum(np.round(small.X), 1.0)):
        fitted = shape_constrained_regression(X, small.y, **kind)
        expected = _sum_of_squares_by_scipy(X, small.y, **kind)
        assert np.sum((small.y - fitted) ** 2) == pytest.approx(expected, rel=1e-5)
    for seed in range(10):
        rng = np.random.default_rng(seed)
        data = _data(cost)
        rows = rng.integers(0, 60, 60)  # as in a bootstrap
        tied = np.maximum(np.round(data.X), 1.0)
        for X, y in ((data.X[rows], data.y[rows]), (tied, data.y)):
            fitted = shape_constrained_regression(X, y, **kind)
            assert np.all(np.isfinite(fitted))


@pytest.mark.parametrize("jitter", [1e-9, 1e-7, 3e-5, 1e-4])
@pytest.mark.parametrize("cost", [False, True])
def test_almost_equal_inputs_have_one_frontier(cost: bool, jitter: float) -> None:
    """A row has the same frontier alone and with all other rows (#80)."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = np.repeat(rng.uniform(1.0, 10.0, (15, 2)), 4, axis=0)
        X *= np.exp(rng.normal(0.0, jitter, X.shape))
        u = np.abs(rng.normal(0.0, 0.3, 60))
        y = 0.8 * np.log(X).mean(axis=1) + rng.normal(0.0, 0.15, 60)
        y += u if cost else -u
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # some samples have a wrong skewness
            model = StoNED(cost=cost).fit(X, y)
        expected = model.predict(X)
        np.testing.assert_array_equal(model.predict(X[:59]), expected[:59])
        np.testing.assert_array_equal(model.predict(X[::-1]), expected[::-1])


@pytest.mark.parametrize("jitter", [1e-9, 1e-7, 3e-6, 3e-5, 1e-4])
@pytest.mark.parametrize("cost", [False, True])
def test_training_rows_keep_their_values(
    cost: bool, jitter: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the order and the other rows, also for almost equal inputs (#80).

    The fitted values are drawn, so that almost equal rows have very different ones,
    as at a jump of the frontier. The solver cannot fit all such data.
    """
    rng = np.random.default_rng(0)
    X = np.repeat(rng.uniform(1.0, 10.0, (15, 2)), 4, axis=0)
    X *= np.exp(rng.normal(0.0, jitter, X.shape))
    y = rng.normal(0.0, 0.3, 60)
    average = y + rng.normal(0.0, 0.3, 60)
    monkeypatch.setattr(
        stoned_module, "shape_constrained_regression", lambda *_, **__: average
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the residuals can have a wrong skewness
        model = StoNED(cost=cost).fit(X, y)
    expected = model.predict(X)
    np.testing.assert_allclose(np.diff(expected), np.diff(average), atol=1e-12)
    np.testing.assert_array_equal(model.predict(X[:59]), expected[:59])
    np.testing.assert_array_equal(model.predict(X[::-1]), expected[::-1])
    # Only almost equal rows change places.
    swapped = np.arange(60).reshape(15, 4)[:, ::-1].ravel()
    np.testing.assert_array_equal(model.predict(X[swapped]), expected[swapped])
    # Rounding of some rows changes nothing.
    rounded = X[swapped]
    rounded[::7] *= 1.0 + 1e-12
    np.testing.assert_array_equal(model.predict(rounded), expected[swapped])


@pytest.mark.parametrize("settings", cnls_module._SETTINGS)
@pytest.mark.parametrize("cost", [False, True])
def test_all_solver_settings_give_the_same_fit(
    cost: bool, settings: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The later ones are only used when the solver fails with the others."""
    data = simulate_sfa(n_obs=60, n_inputs=2, cost=cost, seed=3)
    y = np.asarray(data.y)
    expected = shape_constrained_regression(data.X, y, cost=cost, constant=False)
    monkeypatch.setattr(cnls_module, "_SETTINGS", (settings,))
    fitted = shape_constrained_regression(data.X, y, cost=cost, constant=False)
    np.testing.assert_allclose(fitted, expected, atol=1e-3)
    assert np.sum((y - fitted) ** 2) == pytest.approx(
        np.sum((y - expected) ** 2), rel=1e-5
    )


@pytest.mark.parametrize("cost", [False, True])
def test_rounded_training_data_are_recognised(cost: bool) -> None:
    """In any order, and with new rows between them."""
    data = simulate_sfa(n_obs=60, n_inputs=2, cost=cost, seed=3)
    model = StoNED(cost=cost).fit(data.X, data.y)
    expected = model.predict(data.X)
    for X in (data.X.astype(np.float32), data.X * 3.0 / 3.0):
        np.testing.assert_array_equal(model.predict(X), expected)
        np.testing.assert_array_equal(model.predict(X[::-1]), expected[::-1])
        mixed = np.vstack([data.X[:5] * 1.01, X])
        np.testing.assert_array_equal(model.predict(mixed)[5:], expected)
    inside = np.median(data.X, axis=0, keepdims=True)
    lower, upper = model.predict(np.vstack([inside, inside * (1.0 + 1e-3)]))
    assert lower < upper  # inputs that differ by more than rounding stay apart


@pytest.mark.parametrize("cost", [False, True])
def test_predict_tries_a_second_method(
    cost: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first method can stop without a result (#80)."""
    data = simulate_sfa(n_obs=60, n_inputs=2, cost=cost, seed=3)
    model = StoNED(cost=cost).fit(data.X, data.y)
    X = np.vstack([data.X * 1.01, data.X.min(axis=0) * 0.5, data.X.max(axis=0) * 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some rows are outside the data
        expected = model.predict(X)
    assert 0 < np.isnan(expected).sum() < len(X)
    used = []

    def first_method_stops(*args: object, method: str, **kwargs: object) -> object:
        used.append(method)
        found = linprog(*args, method=method, **kwargs)
        if method == "highs":
            found.status, found.fun = 4, None
        return found

    monkeypatch.setattr(cnls_module, "linprog", first_method_stops)
    with pytest.warns(UserWarning, match="not defined"):
        np.testing.assert_allclose(model.predict(X), expected, atol=1e-5)
    assert used == ["highs", "highs-ipm"] * len(X)


def test_different_small_inputs_stay_apart() -> None:
    """Also next to much larger inputs."""
    X = np.array([[1e-6], [2e-6], [1.0]])
    y = np.log(X[:, 0])
    fitted = shape_constrained_regression(X, y, cost=False, constant=True)
    np.testing.assert_allclose(fitted, y, atol=1e-3)


@pytest.mark.parametrize(("cost", "returns"), _KINDS)
def test_extreme_noise_in_small_samples(cost: bool, returns: str) -> None:
    """Such data need many steps (#80)."""
    kind = {"cost": cost, "constant": returns == "constant"}
    for seed in range(150):
        rng = np.random.default_rng(seed)
        X = rng.uniform(1.0, 10.0, (10, 2))
        y = 0.8 * np.log(X).mean(axis=1) + rng.normal(0.0, 1.0, 10)
        assert np.all(np.isfinite(shape_constrained_regression(X, y, **kind)))


def test_repeated_rows_have_one_frontier() -> None:
    data = _data(False, n_obs=30)
    X, y = np.vstack([data.X, data.X]), np.append(data.y, data.y + 0.1)
    frontier = StoNED().fit(X, y).predict(X)
    np.testing.assert_allclose(frontier[:30], frontier[30:], atol=1e-5)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("returns_to_scale", "increasing"),
        ("returns_to_scale", None),
        ("method", "kernel"),
        ("method", ["moments"]),
    ],
)
def test_unknown_options_raise(name: str, value: object) -> None:
    data = _data(False)
    with pytest.raises(ValueError, match=f"{name} must be"):
        StoNED(**{name: value}).fit(data.X, data.y)


def test_inputs_must_be_positive() -> None:
    data = _data(False)
    X = data.X.copy()
    X[0, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        StoNED().fit(X, data.y)
    model = StoNED().fit(data.X, data.y)
    with pytest.raises(ValueError, match="strictly positive"):
        model.predict(X)


def test_many_observations_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _data(False)
    monkeypatch.setattr(stoned_module, "_MANY_OBSERVATIONS", 59)
    with pytest.warns(UserWarning, match="can take minutes") as caught:
        StoNED().fit(data.X, data.y)
    assert {warning.filename for warning in caught} == {__file__}


def test_missing_extra_names_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import ml_sfa.models

    original = builtins.__import__

    def without_clarabel(name: str, *args: object, **kwargs: object) -> object:
        if name == "clarabel":
            raise ImportError(name)
        return original(name, *args, **kwargs)

    for name in ("ml_sfa.models.stoned", "ml_sfa.models._cnls"):
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(builtins, "__import__", without_clarabel)
    with pytest.raises(ImportError, match=r'pip install "ml-sfa\[stoned\]"'):
        _ = ml_sfa.models.StoNED


def test_works_with_scikit_learn() -> None:
    data = _data(False)
    params = {"cost": True, "method": "moments", "returns_to_scale": "constant"}
    assert clone(StoNED(cost=True, returns_to_scale="constant")).get_params() == params
    scores = cross_val_score(
        StoNED(returns_to_scale="constant"),
        data.X,
        data.y,
        scoring="neg_mean_squared_error",
        cv=3,
    )
    assert np.all(np.isfinite(scores))


def test_works_in_a_comparison() -> None:
    data = _data(False, n_obs=100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stoned, parametric = compare_models(
            {"StoNED": StoNED(), "parametric": ParametricSFA()}, data
        )
    assert stoned.rmse_te < 1.3 * parametric.rmse_te


def test_quasi_likelihood_is_the_maximum() -> None:
    """No other ratio of the scales gives a higher likelihood."""
    rng = np.random.default_rng(4)
    residuals = rng.normal(0.0, 0.2, 200) - np.abs(rng.normal(0.0, 0.3, 200))
    residuals -= residuals.mean()
    found = quasi_likelihood_estimates(residuals)

    def likelihood(ratio: float) -> float:
        mean = np.sqrt(2.0 / np.pi) * ratio / np.sqrt(1.0 + ratio**2)
        sigma = np.sqrt(np.mean(residuals**2) / (1.0 - mean**2))
        epsilon = residuals - mean * sigma
        density = norm.logpdf(epsilon / sigma) - np.log(sigma / 2.0)
        return float(np.sum(density + norm.logcdf(-epsilon * ratio / sigma)))

    best = likelihood(found.sigma_u / found.sigma_v)
    others = [likelihood(ratio) for ratio in np.geomspace(0.01, 1000.0, 200)]
    assert max(others) <= best + 1e-9
    assert max(others) == pytest.approx(best, abs=0.01)
