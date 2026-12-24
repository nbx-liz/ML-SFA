"""Regression tests for issue #25: values that BARTFrontierSFA reported wrongly.

The model and its posterior are replaced by artificial ones, so that the tests check
exact values and need no sampling.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("pymc")

import xarray as xr  # noqa: E402
from numba import njit  # noqa: E402

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.evaluation.comparison import run_benchmark  # noqa: E402
from ml_sfa.models import bart_frontier  # noqa: E402
from ml_sfa.models._bart_rng import seeded_global_rngs  # noqa: E402
from ml_sfa.models.bart_frontier import BARTFrontierSFA  # noqa: E402
from ml_sfa.models.parametric import _nll_exponential, _nll_half_normal  # noqa: E402

_SIGMA_V = 0.2
_SIGMA_U = 0.4
_N_OBS = 30


@njit  # type: ignore[untyped-decorator]
def _numba_draw() -> float:
    return float(np.random.random())


@pytest.fixture()
def artificial_posterior(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace sampling; the returned list records each call."""
    calls: list[str] = []

    def sample(**_: Any) -> SimpleNamespace:
        calls.append("sample")
        rng = np.random.default_rng(0)
        shape = (1, 20)
        dims = ("chain", "draw")
        return SimpleNamespace(
            posterior=xr.Dataset(
                {
                    "sigma_v": (dims, np.full(shape, _SIGMA_V)),
                    "sigma_u": (dims, np.full(shape, _SIGMA_U)),
                    "mu": ((*dims, "obs"), rng.normal(size=(*shape, _N_OBS))),
                    "u": ((*dims, "obs"), rng.exponential(size=(*shape, _N_OBS))),
                }
            )
        )

    monkeypatch.setattr(bart_frontier.pm, "sample", sample)
    monkeypatch.setattr(BARTFrontierSFA, "_build_model", lambda *_: nullcontext())
    return calls


def _fit(**kwargs: Any) -> tuple[BARTFrontierSFA, np.ndarray, np.ndarray]:
    ds = simulate_sfa(
        n_obs=_N_OBS, n_inputs=2, seed=1, cost=bool(kwargs.get("cost", False))
    )
    return BARTFrontierSFA(n_trees=5, **kwargs).fit(ds.X, ds.y), ds.X, ds.y


def test_truncated_normal_raises_before_sampling(
    artificial_posterior: list[str],
) -> None:
    """Compiling this model ran for more than 18 minutes without a result."""
    with pytest.raises(ValueError, match="half-normal"):
        _fit(inefficiency="truncated-normal")
    assert artificial_posterior == []


@pytest.mark.usefixtures("artificial_posterior")
@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize(
    ("inefficiency", "nll"),
    [("half-normal", _nll_half_normal), ("exponential", _nll_exponential)],
)
def test_log_likelihood_uses_configured_model(
    inefficiency: str, nll: Any, cost: bool
) -> None:
    """Distribution and sign match the likelihoods of ``ParametricSFA``."""
    model, X, y = _fit(inefficiency=inefficiency, cost=cost)
    params = np.array([1.0, np.log(_SIGMA_V), np.log(_SIGMA_U)])
    expected = -nll(params, model.predict(X)[:, None], y, cost)
    assert model.log_likelihood() == pytest.approx(expected, rel=1e-9)


@pytest.mark.usefixtures("artificial_posterior")
def test_no_information_criteria() -> None:
    """A sum of trees has no defined number of parameters."""
    summary = _fit()[0].summary()
    assert np.isnan(summary.aic)
    assert np.isnan(summary.bic)
    assert np.isfinite(summary.log_likelihood)


@pytest.mark.usefixtures("artificial_posterior")
def test_benchmark_accepts_the_model() -> None:
    """Model comparison does not need AIC or BIC."""
    models = {"bart": {"class": BARTFrontierSFA, "kwargs": {"n_trees": 5}}}
    result = run_benchmark(models, [{"n_obs": _N_OBS, "n_inputs": 2, "seed": 1}])
    assert len(result) == 1
    assert np.isfinite(result["rmse_te"]).all()


@pytest.mark.usefixtures("artificial_posterior")
@pytest.mark.parametrize("change", ["X", "y"])
def test_credible_interval_needs_training_data(change: str) -> None:
    """Other data gave an interval of zero width."""
    model, X, y = _fit()
    lower, upper = model.credible_interval(X, y)
    assert np.all(lower < upper)
    with pytest.raises(NotImplementedError, match="training data"):
        if change == "X":
            model.credible_interval(X + 1.0, y)
        else:
            model.credible_interval(X, y + 1.0)


def test_numba_rng_is_reseeded_on_exit() -> None:
    """A fixed seed must not determine what other numba code draws later."""
    draws = []
    for _ in range(2):
        with seeded_global_rngs(42):
            pass
        draws.append(_numba_draw())
    assert draws[0] != draws[1]
