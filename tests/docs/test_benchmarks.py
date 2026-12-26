"""The benchmark page matches its data, and the benchmark script works."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

_SCRIPT = Path(__file__).parents[2] / "benchmarks" / "model_comparison.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """Load the script, which is not part of the package."""
    spec = importlib.util.spec_from_file_location("model_comparison", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_page_matches_results(script: ModuleType) -> None:
    """Regenerating the tables changes nothing."""
    page = script.PAGE_PATH.read_text(encoding="utf-8")
    assert script.update_page(page, script.report(script.load(script.CSV_PATH))) == page


def test_results_cover_the_full_grid(script: ModuleType) -> None:
    """Every planned fit has exactly one row, also when it failed."""
    data = script.load(script.CSV_PATH)
    rows = [script.Task(*r) for r in data[list(script.KEY)].itertuples(index=False)]
    assert sorted(rows) == sorted(script.full_grid())


def test_small_run(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results are measured against the truth, and a second run adds nothing."""
    tasks = [
        script.Task(frontier, 60, 0.15, 0.3, 0, model)
        for frontier in script.FRONTIERS
        for model in ("Translog", "Kernel")
    ]
    path = tmp_path / "results.csv"
    script.run(tasks, path, jobs=1)
    first = path.read_text(encoding="utf-8")
    data = script.load(path)
    assert len(data) == len(tasks)
    assert data["error"].isna().all()
    assert data["rmse_te"].between(0.0, 0.5).all()
    monkeypatch.setattr(script, "run_task", None)
    script.run(tasks, path, jobs=1)
    assert path.read_text(encoding="utf-8") == first
    assert "| Kernel |" in script.report(data)


def test_failed_fit_is_counted(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error becomes a row of the table and does not stop the run."""

    def broken(name: str, seed: int) -> None:
        raise RuntimeError(name)

    task = script.Task("translog", 60, 0.15, 0.3, 0, "Translog")
    monkeypatch.setattr(script, "make_model", broken)
    failed = script.run_task(task)
    assert failed["error"] == "RuntimeError: Translog"

    data = script.load(script.CSV_PATH)
    scenario = data[
        (data.frontier == "translog")
        & (data.n_obs == 100)
        & data.model.isin(script.MODELS)
    ].copy()
    row = scenario.index[scenario.model == "NN"][0]
    scenario.loc[row, "error"] = failed["error"]
    scenario.loc[row, "rmse_te"] = np.nan
    counts = {line[0]: line[-1] for line in script._summary(scenario)}
    assert counts == {m: "1" if m == "NN" else "0" for m in script.MODELS}
    # A model without noise has no estimate of sigma_u to count.
    columns = {line[0]: line[-3:-1] for line in script._summary(scenario)}
    assert columns["OLS + largest residual"] == ["-", "20 of 20"]


@pytest.mark.parametrize("rest", ["", "translog,60,0.1", "\n"])
def test_resume_after_interruption(
    script: ModuleType, tmp_path: Path, rest: str
) -> None:
    """A half-written last line, or an empty file, does not stop a new run."""
    tasks = [script.Task("translog", 60, 0.15, 0.3, s, "Translog") for s in range(3)]
    path = tmp_path / "results.csv"
    if rest == "":
        path.touch()
    else:
        script.run(tasks[:2], path, jobs=1)
        path.write_text(
            path.read_text(encoding="utf-8").rstrip("\n") + "\n" + rest.strip("\n")
        )
    script.run(tasks, path, jobs=1)
    data = script.load(path)
    assert sorted(data["seed"]) == [0, 1, 2]
    assert data["rmse_te"].notna().all()


def test_measures(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that knows the truth has no error and perfect ranks."""
    task = script.Task("nonlinear", 60, 0.15, 0.3, 0, "Translog")
    _, _, te, frontier = script.make_data(task)

    class Oracle:
        sigma_v_, sigma_u_ = 0.15, 0.3

        def fit(self, X: object, y: object) -> Oracle:
            return self

        def efficiency(self, X: object, y: object) -> np.ndarray:
            return te

        def predict(self, X: object) -> np.ndarray:
            return frontier

    monkeypatch.setattr(script, "make_model", lambda *_: Oracle())
    row = script.run_task(task)
    assert row["rmse_te"] == row["rmse_frontier"] == 0.0
    assert row["rank_corr"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "name", ["cobb-douglas", "translog", "saturating", "nonlinear"]
)
def test_simulated_truth(script: ModuleType, name: str) -> None:
    """Without noise, the output is the frontier plus the log of efficiency."""
    task = script.Task(name, 200, 1e-9, 0.3, 1, "Translog")
    X, y, te, frontier = script.make_data(task)
    np.testing.assert_allclose(y, frontier + np.log(te), atol=1e-7)
    if name == "saturating":
        step = script.make_data(task)[3][np.argsort(X.sum(axis=1))]
        assert step[-1] > step[0]
