"""Regression tests for issue #28: wrong ``log_ndtr`` gradient ended NN fits."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfcx, log_ndtr

torch = pytest.importorskip("torch")

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models._sfa_loss import (  # noqa: E402
    _log_ndtr,
    sfa_nll_half_normal,
    sfa_nll_truncated_normal,
)
from ml_sfa.models.nn_frontier import NNFrontierSFA  # noqa: E402

_ARGUMENTS = np.array(
    [-1e12, -1e10, -1e6, -1e3, -101.0, -100.0, -99.0, -5.0, -1e-9, 0.0, 1e-9]
    + [3.0, 10.0]
)


def _log_ndtr_gradient(x: np.ndarray) -> np.ndarray:
    """``phi(x) / Phi(x)``, written with ``erfcx`` so that nothing underflows."""
    return np.sqrt(2.0 / np.pi) / erfcx(-x / np.sqrt(2.0))


def test_log_ndtr_value_and_gradient() -> None:
    """SciPy is the reference for both, up to very negative arguments."""
    x = torch.tensor(_ARGUMENTS, requires_grad=True)
    value = _log_ndtr(x)
    value.sum().backward()
    np.testing.assert_allclose(value.detach().numpy(), log_ndtr(_ARGUMENTS), rtol=1e-10)
    np.testing.assert_allclose(
        x.grad.numpy(), _log_ndtr_gradient(_ARGUMENTS), rtol=1e-10
    )


@pytest.mark.parametrize("nll", [sfa_nll_half_normal, sfa_nll_truncated_normal])
def test_gradient_for_tiny_noise(nll: object) -> None:
    """With sigma_v near zero and eps > 0, eps**2 / sigma_v**2 dominates."""
    log_sv = torch.tensor(-18.0, dtype=torch.float64, requires_grad=True)
    log_su = torch.tensor(0.0, dtype=torch.float64)
    eps = torch.tensor([0.5], dtype=torch.float64)
    nll(eps, log_sv, log_su).backward()  # type: ignore[operator]
    # The density tends to that of the noise: d(eps^2 / (2 sv^2)) / d(log sv).
    expected = -(0.5**2) * np.exp(36.0)
    assert float(log_sv.grad) == pytest.approx(expected, rel=1e-6)


def test_fit_survives_long_optimiser_step() -> None:
    """This fit ended with NaN parameters and a ``RuntimeError``."""
    ds = simulate_sfa(n_obs=60, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=2, cost=True)
    model = NNFrontierSFA(
        cost=True,
        monotonic=False,
        hidden_dims=[4],
        pretrain_epochs=60,
        n_inits=1,
        seed=2,
    ).fit(ds.X, ds.y * 100.0)
    assert np.isfinite(model.log_likelihood())
    assert np.all(np.isfinite(model.efficiency(ds.X, ds.y * 100.0)))
