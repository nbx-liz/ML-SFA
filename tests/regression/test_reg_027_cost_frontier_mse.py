"""Regression tests for issue #27: ``frontier_mse`` was wrong for cost data."""

from __future__ import annotations

import dataclasses

import numpy as np

from ml_sfa.data.simulator import SFADataset, simulate_sfa
from ml_sfa.evaluation.comparison import _compute_true_frontier, compare_models
from ml_sfa.models import ParametricSFA


def test_production_and_cost_data_share_the_frontier() -> None:
    """The same seed gives the same frontier, so both must recover it."""
    production = simulate_sfa(n_obs=100, n_inputs=2, seed=1)
    cost = simulate_sfa(n_obs=100, n_inputs=2, seed=1, cost=True)
    np.testing.assert_allclose(
        _compute_true_frontier(cost), _compute_true_frontier(production)
    )


def test_frontier_mse_of_cost_model() -> None:
    """A well-specified cost model is close to the true frontier."""
    ds = simulate_sfa(
        n_obs=1000, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=1, cost=True
    )
    result = compare_models({"cost": ParametricSFA(cost=True)}, ds)[0]
    assert result.frontier_mse < 0.01


def test_dataset_records_the_kind_of_frontier() -> None:
    """``cost`` is recorded and optional in the constructor."""
    ds = simulate_sfa(n_obs=10, n_inputs=2, seed=1, cost=True)
    assert ds.cost is True
    values = {f.name: getattr(ds, f.name) for f in dataclasses.fields(ds)}
    del values["cost"]
    assert SFADataset(**values).cost is False
