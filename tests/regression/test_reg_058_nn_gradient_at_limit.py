"""Regression test for issue #58: gradient where two forms of the density meet."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml_sfa.models._sfa_loss import sfa_nll_exponential  # noqa: E402


@pytest.mark.parametrize("cost", [False, True])
def test_exponential_gradient_where_the_forms_meet(cost: bool) -> None:
    """With both scales 1, the forms meet exactly at a residual of -1 (cost: 1)."""

    def gradient(residual: float) -> float:
        eps = torch.tensor([residual], dtype=torch.float64, requires_grad=True)
        zero = torch.tensor(0.0, dtype=torch.float64)
        sfa_nll_exponential(eps, zero, zero, cost=cost).backward()
        return float(eps.grad)

    limit = 1.0 if cost else -1.0
    around = [gradient(limit - 1e-6), gradient(limit + 1e-6)]
    # Newer PyTorch versions give clamp() a gradient of 0 at its limit.
    assert gradient(limit) == pytest.approx(np.mean(around), rel=1e-9)
