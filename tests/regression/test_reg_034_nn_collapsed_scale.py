"""Regression tests for issue #34: NN fits ended at sigma_u = 0 too early."""

from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models.nn_frontier import NNFrontierSFA  # noqa: E402


def _collapsed(
    inefficiency: str, monotonic: bool, cost: bool, sign: float = 1.0
) -> tuple[NNFrontierSFA, object, torch.Tensor, torch.Tensor, float]:
    """Pre-trained network with sigma_u near zero, as after a failed fit."""
    ds = simulate_sfa(
        n_obs=200, n_inputs=2, sigma_v=0.1, sigma_u=0.4, seed=3, cost=cost
    )
    # Mirrored errors have the wrong skewness for the model.
    frontier = ds.y - ds.v + (-ds.u if cost else ds.u)
    y = torch.tensor(frontier + sign * (ds.y - frontier))
    X = torch.tensor(ds.X)
    model = NNFrontierSFA(
        inefficiency=inefficiency,  # type: ignore[arg-type]
        hidden_dims=[8],
        monotonic=monotonic,
        cost=cost,
        finetune_epochs=5,
        finetune_penalty=0.0,  # these tests compare likelihoods alone
    )
    torch.manual_seed(0)
    net = model._build_net(2)
    net.standardise_with(X)
    model._pretrain(net, X, y)
    with torch.no_grad():
        residuals = y - net(X)
        net.log_sigma_v.fill_(float(residuals.std().log()))
        net.log_sigma_u.fill_(-12.0)
        nll = float(
            model._compute_nll(residuals, net.log_sigma_v, net.log_sigma_u, net.mu())
        )
    return model, net, X, y, nll


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("monotonic", [False, True])
@pytest.mark.parametrize(
    "inefficiency", ["half-normal", "exponential", "truncated-normal"]
)
def test_restart_leaves_collapsed_solution(
    inefficiency: str, monotonic: bool, cost: bool
) -> None:
    """The likelihood improves and the reported value belongs to the network."""
    model, net, X, y, nll = _collapsed(inefficiency, monotonic, cost)
    new = model._restart_scales(net, X, y, nll)
    assert new < nll - 1.0
    assert float(net.log_sigma_u.detach()) > np.log(0.1)
    with torch.no_grad():
        value = model._compute_nll(
            y - net(X), net.log_sigma_v, net.log_sigma_u, net.mu()
        )
    assert float(value) == pytest.approx(new, abs=1e-9)


@pytest.mark.parametrize("cost", [False, True])
@pytest.mark.parametrize("monotonic", [False, True])
def test_restart_shifts_the_frontier(
    monotonic: bool, cost: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even without fine-tuning, no other intercept fits the new scales better."""
    model, net, X, y, nll = _collapsed("half-normal", monotonic, cost)

    def value(shift: float = 0.0) -> float:
        with torch.no_grad():
            residuals = y - net(X) - shift
            return float(
                model._compute_nll(
                    residuals, net.log_sigma_v, net.log_sigma_u, net.mu()
                )
            )

    monkeypatch.setattr(model, "_finetune", lambda *_: value())
    model._restart_scales(net, X, y, nll)
    assert value() < min(value(0.02), value(-0.02))


def test_worse_result_is_discarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parameters stay unchanged when fine-tuning does not help."""
    model, net, X, y, nll = _collapsed("half-normal", True, False)
    before = copy.deepcopy(net.state_dict())
    monkeypatch.setattr(model, "_finetune", lambda *_: nll + 1.0)
    assert model._restart_scales(net, X, y, nll) == nll
    for name, value in net.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_wrong_skewness_keeps_zero_inefficiency() -> None:
    """Zero is the right answer when the errors lean to the other side."""
    model, net, X, y, nll = _collapsed("half-normal", True, False, sign=-1.0)
    model._restart_scales(net, X, y, nll)
    assert float(net.log_sigma_u.detach()) < np.log(0.05)


def test_reported_example() -> None:
    """Seed 118 collapsed with the default model; its efficiency was all 1."""
    ds = simulate_sfa(
        n_obs=300,
        n_inputs=2,
        frontier_type="nonlinear",
        sigma_v=0.15,
        sigma_u=0.3,
        seed=118,
    )
    model = NNFrontierSFA(seed=118, n_inits=2).fit(ds.X, ds.y)
    assert model.sigma_u_ > 0.05
