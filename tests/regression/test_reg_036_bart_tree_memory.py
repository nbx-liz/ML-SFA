"""Regression test for issue #36: BART fits left a process with all trees."""

from __future__ import annotations

import gc
import multiprocessing

import pytest

pytest.importorskip("pymc_bart")

from ml_sfa.data.simulator import simulate_sfa  # noqa: E402
from ml_sfa.models.bart_frontier import BARTFrontierSFA  # noqa: E402


def test_no_process_or_trees_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """The helper process ends and the model graph holds no trees."""
    models = []
    build = BARTFrontierSFA._build_model

    def recording_build(self: BARTFrontierSFA, *args: object) -> object:
        models.append(build(self, *args))  # type: ignore[arg-type]
        return models[-1]

    monkeypatch.setattr(BARTFrontierSFA, "_build_model", recording_build)
    gc.collect()
    before = set(multiprocessing.active_children())
    ds = simulate_sfa(n_obs=20, n_inputs=2, seed=0)
    model = BARTFrontierSFA(n_trees=5, n_draws=20, n_tune=20, n_chains=1, seed=0)
    model.fit(ds.X, ds.y)
    gc.collect()
    assert set(multiprocessing.active_children()) <= before
    assert len(models[0]["mu"].owner.op.all_trees) == 0
