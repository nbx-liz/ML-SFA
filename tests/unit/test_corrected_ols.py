"""Tests for CorrectedOLS (#76)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.utils.validation import check_is_fitted

from ml_sfa.data import SFADataset, simulate_sfa
from ml_sfa.evaluation import compare_models
from ml_sfa.models import BaseSFAEstimator, CorrectedOLS, ParametricSFA
from ml_sfa.models._moments import moment_estimates

_DISTRIBUTIONS = ("half-normal", "exponential")
_ALL = (*_DISTRIBUTIONS, None)


def _data(inefficiency: str | None, cost: bool, n_obs: int = 400) -> SFADataset:
    return simulate_sfa(
        n_obs=n_obs,
        n_inputs=2,
        inefficiency_dist=inefficiency or "half-normal",
        sigma_v=0.15,
        sigma_u=0.3,
        cost=cost,
        seed=1,
    )


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _ALL)
def test_slopes_are_least_squares(inefficiency: str | None, cost: bool) -> None:
    data = _data(inefficiency, cost)
    model = CorrectedOLS(inefficiency=inefficiency, cost=cost).fit(data.X, data.y)
    Z = np.column_stack([np.ones(len(data.y)), np.log(data.X)])
    expected = np.linalg.lstsq(Z, data.y, rcond=None)[0]
    np.testing.assert_allclose(model.coef_[1:], expected[1:], rtol=1e-8)
    assert model.coef_names_ == ["const", "ln_x1", "ln_x2"]
    # The frontier is above the average for production and below it for cost.
    assert (model.coef_[0] < expected[0]) is np.bool_(cost)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_large_samples_give_the_true_values(inefficiency: str, cost: bool) -> None:
    data = _data(inefficiency, cost, n_obs=200_000)
    model = CorrectedOLS(inefficiency=inefficiency, cost=cost).fit(data.X, data.y)
    assert model.sigma_v_ == pytest.approx(0.15, abs=0.01)
    assert model.sigma_u_ == pytest.approx(0.3, abs=0.01)
    true_frontier = data.y - data.v + (-data.u if cost else data.u)
    np.testing.assert_allclose(model.predict(data.X), true_frontier, atol=0.02)


@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_estimates_reproduce_the_moments(inefficiency: str) -> None:
    """Variance and third moment of ``v - u`` at the estimates."""
    rng = np.random.default_rng(3)
    residuals = rng.normal(0.0, 0.4, 5000) - rng.exponential(0.3, 5000)
    found = moment_estimates(residuals, inefficiency)
    if inefficiency == "half-normal":
        variance = (1.0 - 2.0 / np.pi) * found.sigma_u**2
        third = np.sqrt(2.0 / np.pi) * (1.0 - 4.0 / np.pi) * found.sigma_u**3
        mean = np.sqrt(2.0 / np.pi) * found.sigma_u
    else:
        variance, third = found.sigma_u**2, -2.0 * found.sigma_u**3
        mean = found.sigma_u
    centred = residuals - residuals.mean()
    assert found.warning is None
    assert found.sigma_v > 0.0
    assert third == pytest.approx(np.mean(centred**3))
    assert found.sigma_v**2 + variance == pytest.approx(np.mean(centred**2))
    assert found.mean_u == pytest.approx(mean)


@pytest.mark.parametrize("cost", [False, True])
def test_without_distribution_the_best_observation_is_efficient(cost: bool) -> None:
    data = _data(None, cost)
    model = CorrectedOLS(inefficiency=None, cost=cost).fit(data.X, data.y)
    distance = data.y - model.predict(data.X)
    assert np.all((distance if cost else -distance) >= -1e-12)
    efficiency = model.efficiency(data.X, data.y)
    assert efficiency.max() == pytest.approx(1.0)
    np.testing.assert_allclose(efficiency, np.exp(-np.abs(distance)))
    np.testing.assert_allclose(model.get_noise(data.X, data.y), 0.0, atol=1e-12)
    summary = model.summary()
    assert (summary.sigma_v, summary.inefficiency_dist) == (0.0, "none")
    assert np.isnan(summary.sigma_u)
    assert np.isnan(summary.log_likelihood)
    # A new observation beyond the frontier is efficient.
    beyond = model.predict(data.X) + (-0.2 if cost else 0.2)
    np.testing.assert_array_equal(model.efficiency(data.X, beyond), 1.0)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_results_fit_together(inefficiency: str, cost: bool) -> None:
    data = _data(inefficiency, cost)
    model = CorrectedOLS("translog", inefficiency, cost=cost).fit(data.X, data.y)
    u = model.get_inefficiency(data.X, data.y)
    v = model.get_noise(data.X, data.y)
    assert np.all(u > 0.0)
    np.testing.assert_allclose(model.predict(data.X) + v + (u if cost else -u), data.y)
    np.testing.assert_allclose(model.efficiency(data.X, data.y), np.exp(-u))
    summary = model.summary()
    assert summary.n_params == 8
    assert summary.mean_efficiency == pytest.approx(np.exp(-u).mean())
    assert np.isnan(summary.aic)
    assert np.isnan(summary.bic)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_likelihood_is_close_to_its_maximum(inefficiency: str, cost: bool) -> None:
    data = _data(inefficiency, cost)
    model = CorrectedOLS(inefficiency=inefficiency, cost=cost).fit(data.X, data.y)
    best = ParametricSFA(inefficiency=inefficiency, cost=cost).fit(data.X, data.y)
    maximum = best.log_likelihood()
    assert maximum - 10.0 < model.log_likelihood() <= maximum + 1e-6


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_wrong_skewness_gives_no_inefficiency(inefficiency: str, cost: bool) -> None:
    data = _data(inefficiency, not cost)  # skewed in the other direction
    model = CorrectedOLS(inefficiency=inefficiency, cost=cost)
    with pytest.warns(UserWarning, match="found no inefficiency"):
        model.fit(data.X, data.y)
    assert model.sigma_u_ == 0.0
    np.testing.assert_array_equal(model.efficiency(data.X, data.y), 1.0)
    residuals = data.y - model.predict(data.X)
    assert model.sigma_v_ == pytest.approx(residuals.std())
    normal = -0.5 * len(residuals) * (np.log(2 * np.pi * residuals.var()) + 1.0)
    assert model.log_likelihood() == pytest.approx(normal)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_too_much_skewness_gives_no_noise(inefficiency: str, cost: bool) -> None:
    data = _data(inefficiency, cost)
    y = data.y.copy()
    y[0] += 5.0 if cost else -5.0
    model = CorrectedOLS(inefficiency=inefficiency, cost=cost)
    with pytest.warns(UserWarning, match="found no noise"):
        model.fit(data.X, y)
    # The total variance gives the scale, and the scale the mean inefficiency.
    residuals = y - model.predict(data.X)
    ratio = 1.0 - 2.0 / np.pi if inefficiency == "half-normal" else 1.0
    mean = np.sqrt(2.0 / np.pi) if inefficiency == "half-normal" else 1.0
    assert model.sigma_v_ == 0.0
    assert model.sigma_u_ == pytest.approx(residuals.std() / np.sqrt(ratio))
    assert abs(residuals.mean()) == pytest.approx(model.sigma_u_ * mean)
    efficiency = model.efficiency(data.X, y)
    assert np.all((efficiency > 0.0) & (efficiency <= 1.0))
    assert np.isnan(model.log_likelihood())


@pytest.mark.parametrize("inefficiency", _ALL)
def test_exact_output_has_no_inefficiency(inefficiency: str | None) -> None:
    X = _data("half-normal", False).X
    y = 1.0 + np.log(X) @ np.array([0.4, 0.5])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = CorrectedOLS(inefficiency=inefficiency).fit(X, y)
    messages = [str(w.message) for w in caught]
    assert len(messages) == (0 if inefficiency is None else 1)
    assert all("fits the data exactly" in message for message in messages)
    np.testing.assert_allclose(model.efficiency(X, y), 1.0, rtol=1e-12)
    np.testing.assert_allclose(model.coef_, [1.0, 0.4, 0.5])


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_units_do_not_matter(scale: float) -> None:
    data = _data("half-normal", False)
    X, y = data.X * scale, data.y + np.log(scale)
    base = CorrectedOLS("translog").fit(data.X, data.y)
    other = CorrectedOLS("translog").fit(X, y)
    np.testing.assert_allclose(
        other.efficiency(X, y), base.efficiency(data.X, data.y), rtol=1e-6
    )


@pytest.mark.parametrize("value", ["truncated-normal", "gamma", "none", 1, ["a"]])
def test_unknown_distribution_raises(value: object) -> None:
    data = _data("half-normal", False)
    with pytest.raises(ValueError, match="'half-normal', 'exponential' or None"):
        CorrectedOLS(inefficiency=value).fit(data.X, data.y)


@pytest.mark.parametrize("frontier", ["nonlinear", None])
def test_unknown_frontier_raises(frontier: str | None) -> None:
    data = _data("half-normal", False)
    with pytest.raises(ValueError, match="'cobb-douglas' or 'translog'"):
        CorrectedOLS(frontier=frontier).fit(data.X, data.y)


@pytest.mark.parametrize(("inefficiency", "n_params"), [("half-normal", 5), (None, 3)])
def test_too_few_rows_warn(inefficiency: str | None, n_params: int) -> None:
    data = _data("half-normal", False)
    model = CorrectedOLS(inefficiency=inefficiency)
    with pytest.warns(UserWarning, match="more observations"):
        model.fit(data.X[:n_params], data.y[:n_params])
    assert model.summary().n_params == n_params


@pytest.mark.parametrize("model", [ParametricSFA(), CorrectedOLS()], ids=repr)
def test_warnings_name_the_line_of_the_caller(model: BaseSFAEstimator) -> None:
    data = _data("half-normal", True)  # skewed in the wrong direction
    with pytest.warns(UserWarning, match="more observations") as caught:
        model.fit(data.X[:4], data.y[:4])
    assert {warning.filename for warning in caught} == {__file__}
    if isinstance(model, CorrectedOLS):
        with pytest.warns(UserWarning, match="found no inefficiency") as caught:
            model.fit(data.X, data.y)
        assert {warning.filename for warning in caught} == {__file__}


@pytest.mark.parametrize("inefficiency", _DISTRIBUTIONS)
def test_likelihood_of_tiny_deviations(inefficiency: str) -> None:
    """The density of c * eps is that of eps divided by c."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1.0, 5.0, (200, 1))
    y = rng.normal(0.0, 0.3, 200) - np.abs(rng.normal(0.0, 0.6, 200))
    small = 1e-8
    base = CorrectedOLS(inefficiency=inefficiency).fit(X, y).log_likelihood()
    tiny = CorrectedOLS(inefficiency=inefficiency).fit(X, small * y).log_likelihood()
    assert np.isfinite(base)
    assert tiny == pytest.approx(base - 200 * np.log(small))


def test_works_with_scikit_learn() -> None:
    data = _data("half-normal", False)
    params = {"cost": True, "frontier": "translog", "inefficiency": None}
    assert clone(CorrectedOLS("translog", None, cost=True)).get_params() == params
    search = GridSearchCV(
        CorrectedOLS(),
        {"frontier": ["cobb-douglas", "translog"], "inefficiency": list(_ALL)},
        scoring="neg_mean_squared_error",
        cv=3,
    )
    search.fit(data.X, data.y)
    check_is_fitted(search.best_estimator_)


def test_works_in_a_comparison() -> None:
    data = _data("half-normal", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        moments, largest, best = compare_models(
            {
                "moments": CorrectedOLS(),
                "largest": CorrectedOLS(inefficiency=None),
                "maximum likelihood": ParametricSFA(),
            },
            data,
        )
    assert moments.rmse_te < 1.2 * best.rmse_te
    assert largest.rmse_te > moments.rmse_te  # the noise moves the frontier
