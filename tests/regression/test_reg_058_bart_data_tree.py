"""Regression test for issue #58: PyMC 6 returns the draws as a DataTree."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("pymc")
pytest.importorskip("pymc_bart")
xr = pytest.importorskip("xarray")

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models import bart_frontier  # noqa: E402
from ml_sfa.models.bart_frontier import BARTFrontierSFA  # noqa: E402


@pytest.mark.skipif(not hasattr(xr, "DataTree"), reason="needs a newer xarray")
def test_fit_accepts_a_data_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """The estimates do not depend on the container of the draws."""
    settings = {"n_trees": 5, "n_draws": 20, "n_tune": 20, "n_chains": 2, "seed": 0}
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    expected = BARTFrontierSFA(**settings).fit(ds.X, ds.y)

    sample = bart_frontier.pm.sample

    def sample_as_tree(**kwargs: Any) -> Any:
        posterior = sample(**kwargs).posterior
        data = {name: posterior[name] for name in posterior.data_vars}
        return xr.DataTree.from_dict({"posterior": xr.Dataset(data)})

    monkeypatch.setattr(bart_frontier.pm, "sample", sample_as_tree)
    model = BARTFrontierSFA(**settings).fit(ds.X, ds.y)
    assert model.max_rhat_ == expected.max_rhat_
    np.testing.assert_array_equal(
        model.efficiency(ds.X, ds.y), expected.efficiency(ds.X, ds.y)
    )
