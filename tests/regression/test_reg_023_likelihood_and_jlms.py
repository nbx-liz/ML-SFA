"""Regression tests for issue #23: wrong likelihoods and unstable JLMS.

The reference values come from integrating ``f_v(eps + u) * f_u(u)`` over ``u``,
so they do not share any formula with the implementation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import expon, norm, truncnorm

from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models.parametric import (
    ParametricSFA,
    _nll_exponential,
    _nll_half_normal,
    _nll_truncated_normal,
)
from ml_sfa.utils.distributions import Exponential, HalfNormal, TruncatedNormal

_SIGMA_V = 0.2
_SIGMA_U = 0.4
_PARAMS = np.array([0.0, np.log(_SIGMA_V), np.log(_SIGMA_U)])
_EPSILON = np.array([-1.5, -0.3, 0.0, 0.4])


def _pdf_u(dist: str, mu: float) -> Callable[[float], float]:
    if dist == "exponential":
        return lambda u: float(expon.pdf(u, scale=_SIGMA_U))
    return lambda u: float(
        truncnorm.pdf(u, -mu / _SIGMA_U, np.inf, loc=mu, scale=_SIGMA_U)
    )


def _integrate(dist: str, mu: float, eps: float, power: int) -> float:
    pdf_u = _pdf_u(dist, mu)
    value, _ = quad(
        lambda u: u**power * float(norm.pdf(eps + u, scale=_SIGMA_V)) * pdf_u(u),
        0.0,
        8.0,
        points=[max(-eps, 0.01), 0.5],
        limit=200,
    )
    return float(value)


_CASES = [
    ("half-normal", 0.0),
    ("exponential", 0.0),
    ("truncated-normal", 0.0),
    ("truncated-normal", 0.3),
    ("truncated-normal", -0.3),
]


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize(("dist", "mu"), _CASES)
def test_numpy_likelihood_matches_integral(dist: str, mu: float, cost: bool) -> None:
    """Each density equals the convolution of noise and inefficiency."""
    Z = np.ones((1, 1))
    for eps in _EPSILON:
        y = np.array([-eps if cost else eps])
        if dist == "half-normal":
            nll = _nll_half_normal(_PARAMS, Z, y, cost)
        elif dist == "exponential":
            nll = _nll_exponential(_PARAMS, Z, y, cost)
        else:
            nll = _nll_truncated_normal(_PARAMS, Z, y, cost, mu)
        assert np.exp(-nll) == pytest.approx(_integrate(dist, mu, eps, 0), rel=1e-6)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize(("dist", "mu"), _CASES)
def test_torch_likelihood_matches_integral(dist: str, mu: float, cost: bool) -> None:
    """The PyTorch versions satisfy the same definition."""
    torch = pytest.importorskip("torch")
    from ml_sfa.models import _sfa_loss as loss

    log_sigmas = (np.log(_SIGMA_V), np.log(_SIGMA_U))
    for eps in _EPSILON:
        t = torch.tensor([-eps if cost else eps], dtype=torch.float64)
        if dist == "half-normal":
            nll = loss.sfa_nll_half_normal(t, *log_sigmas, cost=cost)
        elif dist == "exponential":
            nll = loss.sfa_nll_exponential(t, *log_sigmas, cost=cost)
        else:
            nll = loss.sfa_nll_truncated_normal(t, *log_sigmas, mu=mu, cost=cost)
        expected = _integrate(dist, mu, eps, 0)
        assert np.exp(-float(nll)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(("dist", "mu"), _CASES)
def test_conditional_mean_matches_integral(dist: str, mu: float) -> None:
    """JLMS is the mean of u given eps."""
    model = {
        "half-normal": HalfNormal(),
        "exponential": Exponential(),
        "truncated-normal": TruncatedNormal(mu=mu),
    }[dist]
    expected = [
        _integrate(dist, mu, e, 1) / _integrate(dist, mu, e, 0) for e in _EPSILON
    ]
    result = model.conditional_mean(_EPSILON, _SIGMA_V, _SIGMA_U)
    np.testing.assert_allclose(result, expected, rtol=1e-6)


@pytest.mark.parametrize("sigma_u", [1e-3, 1e-5, 1e-8, 1e-20])
def test_conditional_mean_vanishes_with_sigma_u(sigma_u: float) -> None:
    """The mean tends to the prior mean when sigma_u is small."""
    eps = np.array([-0.3, 0.0, 0.3])
    exponential = Exponential().conditional_mean(eps, _SIGMA_V, sigma_u)
    half_normal = HalfNormal().conditional_mean(eps, _SIGMA_V, sigma_u)
    np.testing.assert_allclose(exponential, sigma_u, rtol=0.02)
    np.testing.assert_allclose(half_normal, sigma_u * np.sqrt(2 / np.pi), rtol=0.02)


@pytest.mark.parametrize("sigma_u", [1e-6, 1e-8, 1e-12])
def test_exponential_likelihood_tends_to_normal(sigma_u: float) -> None:
    """Without inefficiency the composed error is the noise."""
    Z = np.ones((_EPSILON.size, 1))
    params = np.array([0.0, np.log(_SIGMA_V), np.log(sigma_u)])
    expected = -float(np.sum(norm.logpdf(_EPSILON, scale=_SIGMA_V)))
    result = _nll_exponential(params, Z, _EPSILON, False)
    assert result == pytest.approx(expected, abs=1e-3)

    torch = pytest.importorskip("torch")
    from ml_sfa.models._sfa_loss import sfa_nll_exponential

    log_sv = torch.tensor(np.log(_SIGMA_V), requires_grad=True)
    log_su = torch.tensor(np.log(sigma_u), requires_grad=True)
    nll = sfa_nll_exponential(torch.tensor(_EPSILON), log_sv, log_su)
    nll.backward()
    assert float(nll.detach()) == pytest.approx(expected, abs=1e-3)
    normal_grad = _EPSILON.size - np.sum(_EPSILON**2) / _SIGMA_V**2
    assert float(log_sv.grad) == pytest.approx(normal_grad, rel=1e-3)
    assert float(log_su.grad) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize(
    ("sigma_v", "sigma_u", "eps"), [(1e-6, 0.4, -1.5), (1e-3, 100.0, -1e5)]
)
def test_exponential_likelihood_with_little_noise(
    sigma_v: float, sigma_u: float, eps: float
) -> None:
    """Without noise the composed error is the negative inefficiency."""
    params = np.array([0.0, np.log(sigma_v), np.log(sigma_u)])
    expected = -float(expon.logpdf(-eps, scale=sigma_u))
    result = _nll_exponential(params, np.ones((1, 1)), np.array([eps]), False)
    assert result == pytest.approx(expected, rel=1e-9)

    torch = pytest.importorskip("torch")
    from ml_sfa.models._sfa_loss import sfa_nll_exponential

    log_sv = torch.tensor(np.log(sigma_v), requires_grad=True)
    log_su = torch.tensor(np.log(sigma_u), requires_grad=True)
    nll = sfa_nll_exponential(torch.tensor([eps], dtype=torch.float64), log_sv, log_su)
    nll.backward()
    assert float(nll.detach()) == pytest.approx(expected, rel=1e-9)
    assert float(log_sv.grad) == pytest.approx(0.0, abs=1e-6)
    assert float(log_su.grad) == pytest.approx(1.0 + eps / sigma_u, rel=1e-6)


def test_exponential_fit_with_little_noise() -> None:
    """The optimiser is not misled by rounding errors."""
    ds = simulate_sfa(
        n_obs=1000,
        n_inputs=2,
        sigma_v=1e-3,
        sigma_u=0.3,
        inefficiency_dist="exponential",
        seed=3,
    )
    model = ParametricSFA(inefficiency="exponential").fit(ds.X, ds.y)
    assert model.sigma_u_ == pytest.approx(0.3, abs=0.03)
    assert model.log_likelihood() == pytest.approx(228.25, abs=1.0)


@pytest.mark.parametrize("ratio", [0.5, 5.0, 99.0, 101.0, 1e4, 1e8])
def test_exponential_gradient_matches_mills_ratio(ratio: float) -> None:
    """Autograd through ``log(erfcx(x))`` is wrong for a large argument."""
    torch = pytest.importorskip("torch")
    from ml_sfa.models._sfa_loss import sfa_nll_exponential

    log_su = torch.tensor(-np.log(ratio), dtype=torch.float64, requires_grad=True)
    log_sv = torch.tensor(0.0, dtype=torch.float64)
    sfa_nll_exponential(torch.zeros(1, dtype=torch.float64), log_sv, log_su).backward()
    # With eps = 0 and sigma_v = 1 the gradient is 1 - r * (m(r) - r), where
    # m(r) = phi(r) / Phi(-r). Its series for large r is 2 / r^2 - 10 / r^4.
    if ratio < 50.0:
        expected = 1.0 - ratio * (norm.pdf(ratio) / norm.sf(ratio) - ratio)
    else:
        expected = 2.0 / ratio**2 - 10.0 / ratio**4
    assert float(log_su.grad) == pytest.approx(expected, rel=1e-6, abs=1e-10)


@pytest.mark.parametrize("seed", [17, 21, 38, 43])
def test_nn_exponential_fit_with_little_inefficiency(seed: int) -> None:
    """Wrong gradients drove sigma_u to zero and the fit failed."""
    pytest.importorskip("torch")
    from ml_sfa.models.nn_frontier import NNFrontierSFA

    ds = simulate_sfa(
        n_obs=100,
        n_inputs=2,
        sigma_v=0.3,
        sigma_u=0.01,
        inefficiency_dist="exponential",
        seed=seed,
    )
    model = NNFrontierSFA(
        "exponential",
        monotonic=False,
        hidden_dims=[4],
        pretrain_epochs=100,
        n_inits=1,
        seed=seed,
    ).fit(ds.X, ds.y)
    assert model.sigma_u_ > 0.0
    assert np.all(np.isfinite(model.efficiency(ds.X, ds.y)))


def _truncated_normal_sample(mu: float, *, cost: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = simulate_sfa(n_obs=20_000, n_inputs=2, sigma_v=0.1, seed=1, cost=cost)
    frontier = ds.y - ds.v - (ds.u if cost else -ds.u)
    u = truncnorm.rvs(-mu / 0.3, np.inf, loc=mu, scale=0.3, size=20_000, random_state=2)
    return ds.X, frontier + ds.v + (u if cost else -u)


@pytest.mark.parametrize("cost", [False, True])
def test_parametric_recovers_mu(cost: bool) -> None:
    """``mu`` is estimated and counted as a parameter."""
    X, y = _truncated_normal_sample(0.5, cost=cost)
    model = ParametricSFA(inefficiency="truncated-normal", cost=cost).fit(X, y)
    assert model.mu_ == pytest.approx(0.5, abs=0.1)
    assert model.sigma_u_ == pytest.approx(0.3, abs=0.05)
    assert model.sigma_v_ == pytest.approx(0.1, abs=0.03)

    eps = (y - model.predict(X)) * (-1.0 if cost else 1.0)
    expected_u = TruncatedNormal(mu=model.mu_).conditional_mean(
        eps, model.sigma_v_, model.sigma_u_
    )
    np.testing.assert_allclose(model.get_inefficiency(X, y), expected_u, rtol=1e-6)

    half_normal = ParametricSFA(cost=cost).fit(X, y)
    assert model.summary().n_params == half_normal.summary().n_params + 1
    assert model.summary().aic < half_normal.summary().aic


def test_truncated_normal_does_not_win_by_a_constant() -> None:
    """On half-normal data the extra parameter gains little likelihood."""
    ds = simulate_sfa(n_obs=1000, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=3)
    truncated = ParametricSFA(inefficiency="truncated-normal").fit(ds.X, ds.y)
    half_normal = ParametricSFA().fit(ds.X, ds.y)
    gain = truncated.log_likelihood() - half_normal.log_likelihood()
    assert -1e-3 <= gain < 8.0


def test_several_starts_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single start ends in a worse maximum, by 2 to 3, for these samples.

    Rounding can rarely hide this for one of them, so one of three is enough.
    """
    samples = [
        simulate_sfa(
            n_obs=n_obs,
            n_inputs=2,
            sigma_v=sigma_v,
            sigma_u=sigma_u,
            inefficiency_dist=dist,
            seed=seed,
        )
        for n_obs, sigma_v, sigma_u, dist, seed in (
            (300, 0.15, 0.05, "truncated-normal", 11),
            (300, 0.15, 0.05, "exponential", 11),
            (50, 0.10, 0.30, "half-normal", 5),
        )
    ]

    def likelihoods() -> np.ndarray:
        model = ParametricSFA(inefficiency="truncated-normal")
        return np.array([model.fit(ds.X, ds.y).log_likelihood() for ds in samples])

    several = likelihoods()
    monkeypatch.setattr("ml_sfa.models.parametric._MU_RATIO_STARTS", (0.0,))
    gain = several - likelihoods()
    assert gain.min() > -1e-6
    assert gain.max() > 1.0


@pytest.mark.parametrize("log_sigma_u", [-180.0, -800.0, 800.0])
@pytest.mark.parametrize("dist", ["half-normal", "truncated-normal", "exponential"])
def test_nn_gradients_survive_extreme_scales(dist: str, log_sigma_u: float) -> None:
    """A long optimiser step must not turn the parameters into NaN."""
    torch = pytest.importorskip("torch")
    from ml_sfa.models.nn_frontier import NNFrontierSFA, _FrontierNet

    net = _FrontierNet(2, [4], estimate_mu=dist == "truncated-normal").double()
    with torch.no_grad():
        net.log_sigma_u.fill_(log_sigma_u)
    X = torch.ones((3, 2), dtype=torch.float64)
    nll = NNFrontierSFA(
        dist
    )._compute_nll(  # type: ignore[arg-type]
        torch.tensor(_EPSILON[:3]) - net(X),
        net.log_sigma_v,
        net.log_sigma_u,
        net.mu(),
    )
    nll.backward()
    assert torch.isfinite(nll)
    assert all(torch.all(torch.isfinite(p.grad)) for p in net.parameters())


def test_nn_mu_ratio_is_bounded() -> None:
    """The neural model has the same limit as the parametric one."""
    torch = pytest.importorskip("torch")
    from ml_sfa.models.nn_frontier import _FrontierNet

    net = _FrontierNet(2, [4], estimate_mu=True)
    for raw in (-1e6, 1e6):
        with torch.no_grad():
            net.raw_mu.fill_(raw)
            ratio = float(net.mu() / torch.exp(net.log_sigma_u))
        assert ratio == pytest.approx(np.sign(raw) * 10.0)


def test_mu_ratio_is_bounded() -> None:
    """Exponential data drive ``mu`` towards minus infinity."""
    ds = simulate_sfa(
        n_obs=2000,
        n_inputs=2,
        sigma_v=0.05,
        sigma_u=0.5,
        inefficiency_dist="exponential",
        seed=1,
    )
    model = ParametricSFA(inefficiency="truncated-normal").fit(ds.X, ds.y)
    assert model.mu_ / model.sigma_u_ == pytest.approx(-10.0, abs=1e-3)


def test_refit_with_another_distribution_removes_mu() -> None:
    """``mu_`` does not survive from an earlier fit."""
    ds = simulate_sfa(n_obs=200, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=4)
    model = ParametricSFA(inefficiency="truncated-normal").fit(ds.X, ds.y)
    assert hasattr(model, "mu_")
    model.set_params(inefficiency="half-normal").fit(ds.X, ds.y)
    assert not hasattr(model, "mu_")


def test_nn_estimates_mu() -> None:
    """The neural model exposes and counts ``mu`` as well."""
    pytest.importorskip("torch")
    from ml_sfa.models.nn_frontier import NNFrontierSFA

    ds = simulate_sfa(n_obs=100, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=4)
    settings = {
        "monotonic": False,
        "hidden_dims": [8],
        "pretrain_epochs": 50,
        "finetune_epochs": 3,
        "n_inits": 1,
        "seed": 0,
    }
    model = NNFrontierSFA("truncated-normal", **settings).fit(ds.X, ds.y)
    half_normal = NNFrontierSFA("half-normal", **settings).fit(ds.X, ds.y)
    assert np.isfinite(model.mu_)
    assert abs(model.mu_) > 0.01
    expected_u = TruncatedNormal(mu=model.mu_).conditional_mean(
        ds.y - model.predict(ds.X), model.sigma_v_, model.sigma_u_
    )
    np.testing.assert_allclose(
        model.get_inefficiency(ds.X, ds.y), expected_u, rtol=1e-6
    )
    assert not hasattr(half_normal, "mu_")
    assert model.summary().n_params == half_normal.summary().n_params + 1

    model.set_params(inefficiency="half-normal").fit(ds.X, ds.y)
    assert not hasattr(model, "mu_")
