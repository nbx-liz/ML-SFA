"""Regression tests for issue #18: BARTFrontierSFA ignored ``seed`` in part.

PyMC-BART draws from the NumPy global RNG and, for integer-valued columns with
duplicates, from numba's separate RNG. Neither is controlled by the
``random_seed`` argument of ``pm.sample``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pymc = pytest.importorskip("pymc")

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models import bart_frontier  # noqa: E402
from ml_sfa.models.bart_frontier import BARTFrontierSFA  # noqa: E402


def _make_data(*, integer_inputs: bool) -> tuple[np.ndarray, np.ndarray]:
    ds = simulate_sfa(
        n_obs=60,
        n_inputs=2,
        frontier_type="cobb-douglas",
        inefficiency_dist="half-normal",
        sigma_v=0.15,
        sigma_u=0.3,
        seed=42,
    )
    if not integer_inputs:
        return ds.X, ds.y
    X = np.round(ds.X * 5)
    assert all(len(np.unique(col)) < len(col) for col in X.T)
    return X, ds.y


def _fit_te(X: np.ndarray, y: np.ndarray, seed: int | None) -> np.ndarray:
    model = BARTFrontierSFA(n_trees=10, n_draws=30, n_tune=30, n_chains=2, seed=seed)
    return model.fit(X, y).efficiency(X, y)


def _assert_same_state(before: Any, after: Any) -> None:
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("integer_inputs", [False, True])
def test_same_seed_reproduces_fit(integer_inputs: bool) -> None:
    """INV-1: the ambient RNG state does not influence a seeded fit."""
    X, y = _make_data(integer_inputs=integer_inputs)
    np.random.seed(1)
    first = _fit_te(X, y, seed=42)
    np.random.seed(2)
    second = _fit_te(X, y, seed=42)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_give_different_fits() -> None:
    """The seed is used, not replaced by a constant."""
    X, y = _make_data(integer_inputs=False)
    assert not np.array_equal(_fit_te(X, y, seed=1), _fit_te(X, y, seed=2))


@pytest.mark.parametrize("seed", [42, None])
def test_fit_preserves_numpy_state(seed: int | None) -> None:
    """INV-2: fit leaves the caller's NumPy RNG state unchanged."""
    X, y = _make_data(integer_inputs=False)
    before = np.random.get_state()
    _fit_te(X, y, seed=seed)
    _assert_same_state(before, np.random.get_state())


def test_failed_fit_preserves_numpy_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-2: the state is restored when sampling raises."""

    def failing_sample(**_: Any) -> None:
        np.random.random()
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(bart_frontier.pm, "sample", failing_sample)
    X, y = _make_data(integer_inputs=False)
    before = np.random.get_state()
    with pytest.raises(RuntimeError, match="sampling failed"):
        _fit_te(X, y, seed=42)
    _assert_same_state(before, np.random.get_state())


def test_unseeded_fits_use_independent_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-3: restoring the caller's state does not replay the same stream."""
    draws: list[float] = []

    def recording_sample(**_: Any) -> None:
        draws.append(np.random.random())
        raise RuntimeError("stop after recording")

    monkeypatch.setattr(bart_frontier.pm, "sample", recording_sample)
    X, y = _make_data(integer_inputs=False)
    for _ in range(2):
        np.random.seed(7)
        with pytest.raises(RuntimeError, match="stop after recording"):
            _fit_te(X, y, seed=None)
    assert draws[0] != draws[1]
