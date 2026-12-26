"""Regression tests for issue #22: the default neural frontier was convex only."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_sfa.data.simulator import SFADataset, simulate_sfa  # noqa: E402
from ml_sfa.models import ParametricSFA  # noqa: E402
from ml_sfa.models.nn_frontier import NNFrontierSFA  # noqa: E402
from ml_sfa.utils.constraints import MonotonicMLP  # noqa: E402

_FAST = {"pretrain_epochs": 100, "finetune_epochs": 5, "n_inits": 1, "seed": 0}


def _data(seed: int, **kwargs: object) -> SFADataset:
    return simulate_sfa(
        n_obs=300,
        n_inputs=2,
        sigma_v=0.15,
        sigma_u=0.3,
        seed=seed,
        **kwargs,  # type: ignore[arg-type]
    )


def _rmse(model: NNFrontierSFA | ParametricSFA, ds: SFADataset) -> float:
    te = model.fit(ds.X, ds.y).efficiency(ds.X, ds.y)
    return float(np.sqrt(np.mean((te - ds.te) ** 2)))


@pytest.mark.parametrize("shape", ["concave", "convex", "s-shaped"])
def test_monotone_network_fits_any_curvature(shape: str) -> None:
    """The network approximates increasing functions, not only convex ones."""
    x = torch.linspace(-2.0, 2.0, 100, dtype=torch.float64).unsqueeze(1)
    target = {
        "concave": -torch.exp(-1.5 * x),
        "convex": torch.exp(x),
        "s-shaped": torch.tanh(3.0 * x),
    }[shape]
    target = (target - target.mean()) / target.std()
    torch.manual_seed(0)
    net = MonotonicMLP(1, [16, 16]).double()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(600):
        optimizer.zero_grad()
        loss = torch.mean((net(x) - target) ** 2)
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < 0.01  # variance of the target is 1
    with torch.no_grad():
        assert torch.all(torch.diff(net(x).squeeze()) >= 0.0)


@pytest.mark.parametrize("width", [8, 64, 512])
def test_initial_output_does_not_grow_with_width(width: int) -> None:
    """Training starts near the data whatever the layer width."""
    torch.manual_seed(0)
    net = MonotonicMLP(2, [width, width])
    with torch.no_grad():
        out = net(torch.randn(200, 2))
    assert float(out.abs().max()) < 20.0


def test_default_model_is_competitive_with_translog() -> None:
    """Defaults stay close to the baseline on well-specified data.

    The median is used because single fits can end at sigma_u = 0, which is not
    always the best solution (issue #34). Seed 101 is one; it must stay finite.
    """
    ratios = []
    for seed in range(100, 105):
        ds = _data(seed)
        baseline = _rmse(ParametricSFA(frontier="translog"), ds)
        ratios.append(_rmse(NNFrontierSFA(seed=seed), ds) / baseline)
    assert np.median(ratios) < 1.15
    assert np.all(np.isfinite(ratios))


@pytest.mark.parametrize("monotonic", [True, False])
def test_input_units_do_not_matter(monotonic: bool) -> None:
    """Rescaled and shifted inputs give the same efficiency.

    The tolerance allows for rounding differences that grow during training and
    can lead to a neighbouring optimum.
    """
    ds = _data(1)
    X_other = ds.X * np.array([1000.0, 0.01]) + np.array([5.0, -3.0])
    a, b = (
        NNFrontierSFA(monotonic=monotonic, seed=0).fit(X, ds.y) for X in (ds.X, X_other)
    )
    np.testing.assert_allclose(
        a.efficiency(ds.X, ds.y), b.efficiency(X_other, ds.y), rtol=0.0, atol=0.02
    )


@pytest.mark.parametrize("monotonic", [True, False])
@pytest.mark.parametrize("constant", [7.0, 0.1, 0.0, 1e6 / 3.0])
def test_constant_input_column(constant: float, monotonic: bool) -> None:
    """A column without variation has no scale, also after rounding errors.

    The standard deviation of a column of 0.1 is about 1e-17 and not zero, which
    made predictions explode when the column changed later.
    """
    ds = _data(2)
    X = np.column_stack([ds.X, np.full(len(ds.X), constant)])
    model = NNFrontierSFA(**{**_FAST, "monotonic": monotonic}).fit(X, ds.y)
    assert np.all(np.isfinite(model.efficiency(X, ds.y)))
    X_new = X + np.array([0.0, 0.0, 0.1])
    assert np.max(np.abs(model.predict(X_new) - model.predict(X))) < 1.0


@pytest.mark.parametrize("n_columns", [1, 3])
def test_wrong_number_of_inputs_raises(n_columns: int) -> None:
    """One column would otherwise be broadcast to all inputs."""
    ds = _data(1)
    model = NNFrontierSFA(**_FAST).fit(ds.X, ds.y)
    with pytest.raises(ValueError, match="2 inputs"):
        model.predict(np.ones((len(ds.y), n_columns)))


def test_failed_refit_keeps_the_fitted_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The network and the input statistics belong together."""
    ds = _data(1)
    model = NNFrontierSFA(**_FAST).fit(ds.X, ds.y)
    before = model.predict(ds.X)
    monkeypatch.setattr(NNFrontierSFA, "_finetune", lambda *_: float("nan"))
    with pytest.raises(RuntimeError, match="not finite"):
        model.fit(ds.X * 10.0 + 5.0, ds.y)
    np.testing.assert_array_equal(model.predict(ds.X), before)


def test_reported_likelihood_belongs_to_the_fitted_parameters() -> None:
    """The likelihood was that of the parameters before the last update."""
    ds = _data(3)
    model = NNFrontierSFA(**{**_FAST, "finetune_epochs": 1}).fit(ds.X, ds.y)
    sigma_sq = model.sigma_v_**2 + model.sigma_u_**2
    eps = ds.y - model.predict(ds.X)
    from scipy.stats import norm

    sigma = np.sqrt(sigma_sq)
    expected = np.sum(
        np.log(2.0)
        + norm.logpdf(eps, scale=sigma)
        + norm.logcdf(-eps * model.sigma_u_ / (model.sigma_v_ * sigma))
    )
    assert model.log_likelihood() == pytest.approx(expected, rel=1e-6)


def test_failed_fit_names_the_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-finite likelihoods are not blamed on ``n_inits``."""
    ds = _data(4)

    def diverge(self: NNFrontierSFA, *_: object) -> float:
        return float("nan")

    monkeypatch.setattr(NNFrontierSFA, "_finetune", diverge)
    with pytest.raises(RuntimeError, match="not finite"):
        NNFrontierSFA(**_FAST).fit(ds.X, ds.y)


def test_invalid_n_inits() -> None:
    """``n_inits`` is checked on its own."""
    ds = _data(5)
    with pytest.raises(ValueError, match="n_inits"):
        NNFrontierSFA(n_inits=0).fit(ds.X, ds.y)
