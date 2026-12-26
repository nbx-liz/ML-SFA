"""Checks of the two steps of the fine-tuning that follow the screening (#43)."""

from __future__ import annotations

import pytest

from ml_sfa.data import simulate_sfa

torch = pytest.importorskip("torch")

from ml_sfa.models.nn_frontier import _SCREENING_EPOCHS, NNFrontierSFA  # noqa: E402


def _record_finetune(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the epochs of every fine-tuning run."""
    calls: list[int] = []
    original = NNFrontierSFA._finetune

    def recorded(self, net, X_t, y_t, epochs):
        calls.append(epochs)
        return original(self, net, X_t, y_t, epochs)

    monkeypatch.setattr(NNFrontierSFA, "_finetune", recorded)
    return calls


@pytest.mark.parametrize(
    ("epochs", "expected"),
    [(_SCREENING_EPOCHS + 10, [_SCREENING_EPOCHS] * 2 + [10]), (5, [5, 5])],
)
def test_only_the_best_start_continues(
    monkeypatch: pytest.MonkeyPatch, epochs: int, expected: list[int]
) -> None:
    """All starts are screened; one uses the epochs that remain."""
    calls = _record_finetune(monkeypatch)
    monkeypatch.setattr(NNFrontierSFA, "_restart_scales", lambda self, *a: a[-1])
    data = simulate_sfa(n_obs=60, n_inputs=2, sigma_u=0.3, seed=0)
    NNFrontierSFA(
        hidden_dims=[4], pretrain_epochs=20, finetune_epochs=epochs, n_inits=2, seed=0
    ).fit(data.X, data.y)
    assert calls == expected


def test_restart_compares_values_with_the_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At an optimum the scales have nothing to gain, so no run follows.

    Without the penalty in the comparison, every restart would look better.
    """
    data = simulate_sfa(n_obs=100, n_inputs=2, sigma_u=0.3, seed=0)
    X, y = torch.tensor(data.X), torch.tensor(data.y)
    model = NNFrontierSFA(
        hidden_dims=[4], pretrain_epochs=100, finetune_penalty=3.0, n_inits=1, seed=0
    ).fit(data.X, data.y)
    net = model._net
    best = model._finetune(net, X, y, 100)
    assert float(model._penalty(net).detach()) > 0.1
    calls = _record_finetune(monkeypatch)
    assert model._restart_scales(net, X, y, best) == best
    assert calls == []
