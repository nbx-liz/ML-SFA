"""Regression tests for issue #43: NN fits found no noise in small samples."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_sfa._types import FloatArray, InefficiencyType  # noqa: E402
from ml_sfa.models._sfa_loss import sfa_nll_half_normal  # noqa: E402
from ml_sfa.models.nn_frontier import NNFrontierSFA  # noqa: E402


def simulate(
    seed: int, n: int, sigma_v: float, cost: bool = False
) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 10.0, (n, 2))
    u = 0.3 * np.abs(rng.normal(size=n))
    frontier = 2.0 - 1.5 * np.exp(-0.3 * X.sum(axis=1) / 2.0)
    return X, frontier + sigma_v * rng.normal(size=n) + (u if cost else -u)


@pytest.mark.parametrize(
    ("monotonic", "n", "sigma_v", "seed"),
    [
        (True, 100, 0.15, 2),
        (True, 100, 0.15, 7),
        (True, 300, 0.05, 1),
        (True, 300, 0.05, 4),
        (False, 100, 0.15, 3),
        (False, 100, 0.15, 4),
        (False, 300, 0.05, 1),
        (False, 300, 0.05, 4),
    ],
)
def test_noise_does_not_vanish(
    monotonic: bool, n: int, sigma_v: float, seed: int
) -> None:
    # Without the penalty, all these fits end at sigma_v = 0.
    X, y = simulate(seed, n, sigma_v)
    model = NNFrontierSFA(monotonic=monotonic, n_inits=2, seed=seed).fit(X, y)
    assert 0.3 * sigma_v < model.sigma_v_ < 2.0 * sigma_v


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("dist", ["half-normal", "truncated-normal", "exponential"])
@pytest.mark.parametrize("monotonic", [False, True])
def test_penalty_shrinks_the_weights(
    dist: InefficiencyType, cost: bool, monotonic: bool
) -> None:
    """The network with a penalty has smaller weights and a lower likelihood."""
    X, y = simulate(0, 100, 0.15, cost)
    fits = [
        NNFrontierSFA(
            dist,
            cost=cost,
            monotonic=monotonic,
            hidden_dims=[8],
            n_inits=1,
            seed=0,
            finetune_penalty=penalty,
        )
        for penalty in (0.01, 3.0)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weak, strong = (model.fit(X, y) for model in fits)
    assert strong._net.squared_weights() < 0.8 * weak._net.squared_weights()
    assert strong.log_likelihood_ < weak.log_likelihood_


@pytest.mark.parametrize("monotonic", [False, True])
def test_reported_likelihood_has_no_penalty(monotonic: bool) -> None:
    X, y = simulate(0, 100, 0.15)
    model = NNFrontierSFA(monotonic=monotonic, n_inits=1, seed=0).fit(X, y)
    expected = sfa_nll_half_normal(
        torch.tensor(y - model.predict(X)),
        torch.tensor(np.log(model.sigma_v_)),
        torch.tensor(np.log(model.sigma_u_)),
        cost=False,
    )
    assert model.log_likelihood_ == pytest.approx(-float(expected))


def test_squared_weights_of_both_networks() -> None:
    """Biases and scales do not count; monotone weights are the effective ones."""
    for monotonic in (False, True):
        net = NNFrontierSFA(monotonic=monotonic, hidden_dims=[3])._build_net(2)
        layers = [
            m
            for m in net.modules()
            if hasattr(m, "raw_weight" if monotonic else "weight")
        ]
        assert len(layers) == 2
        with torch.no_grad():
            for layer in layers:
                if monotonic:
                    layer.raw_weight.fill_(float(np.log(np.expm1(2.0))))
                else:
                    layer.weight.fill_(-2.0)
                layer.bias.fill_(100.0)
        assert float(net.squared_weights().detach()) == pytest.approx(4.0 * (2 * 3 + 3))


def test_default_depends_on_the_network() -> None:
    X, y = simulate(0, 60, 0.15)
    for monotonic, value in ((True, 0.3), (False, 1.0)):
        fits = [
            NNFrontierSFA(
                monotonic=monotonic,
                hidden_dims=[4],
                n_inits=1,
                seed=0,
                finetune_penalty=penalty,
            ).fit(X, y)
            for penalty in (None, value)
        ]
        assert fits[0].log_likelihood_ == fits[1].log_likelihood_


@pytest.mark.parametrize("penalty", [-0.1, float("nan"), float("inf")])
def test_invalid_penalty(penalty: float) -> None:
    X, y = simulate(0, 60, 0.15)
    with pytest.raises(ValueError, match="finetune_penalty"):
        NNFrontierSFA(finetune_penalty=penalty).fit(X, y)


def test_warning_without_noise() -> None:
    """The user learns that every deviation counts as inefficiency."""
    X, y = simulate(0, 100, 0.0)
    with pytest.warns(UserWarning, match="sigma_v"):
        NNFrontierSFA(monotonic=False, n_inits=1, seed=0, finetune_penalty=0.0).fit(
            X, y
        )
    X, y = simulate(0, 300, 0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        NNFrontierSFA(n_inits=1, seed=0).fit(X, y)
