"""Regression tests for #52: wrong input gives an error, not wrong numbers."""

from __future__ import annotations

import pickle
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from packaging.requirements import Requirement
from packaging.version import Version
from sklearn.base import clone
from sklearn.exceptions import DataConversionWarning

from ml_sfa.data import simulate_sfa
from ml_sfa.models import BaseSFAEstimator, CorrectedOLS, KernelSFA, ParametricSFA
from ml_sfa.models.base import same_outputs

_METHODS = ("predict", "efficiency", "get_inefficiency", "get_noise")
_MODELS = ("parametric", "corrected", "kernel", "stoned", "nn")
_DATA = simulate_sfa(n_obs=40, n_inputs=2, sigma_u=0.3, seed=0)
_FRAME = pd.DataFrame(_DATA.X, columns=["a", "b"])


def _make(name: str) -> BaseSFAEstimator:
    if name == "parametric":
        return ParametricSFA()
    if name == "corrected":
        return CorrectedOLS()
    if name == "kernel":
        return KernelSFA(seed=0)
    if name == "stoned":
        pytest.importorskip("clarabel")
        from ml_sfa.models import StoNED

        return StoNED()
    pytest.importorskip("torch")
    from ml_sfa.models import NNFrontierSFA

    return NNFrontierSFA(
        hidden_dims=[4], pretrain_epochs=5, finetune_epochs=2, n_inits=1, seed=0
    )


def _call(model: BaseSFAEstimator, method: str, X: object, y: object) -> object:
    if method == "predict":
        return model.predict(X)
    return getattr(model, method)(X, y)


@pytest.fixture(scope="module", params=_MODELS)
def fitted(request: pytest.FixtureRequest) -> BaseSFAEstimator:
    """Each estimator, fitted on a data frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _make(request.param).fit(_FRAME, _DATA.y)


def _with_nan() -> pd.DataFrame:
    frame = _FRAME.copy()
    frame.iloc[3, 0] = np.nan
    return frame


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize(
    ("X", "message"),
    [
        pytest.param(_FRAME[["b", "a"]], "feature names", id="reordered"),
        pytest.param(_FRAME[["a"]], "feature names", id="missing"),
        pytest.param(_FRAME.assign(c=1.0), "feature names", id="extra"),
        pytest.param(_with_nan(), "contains NaN", id="nan"),
    ],
)
def test_wrong_x_raises(
    fitted: BaseSFAEstimator, method: str, X: pd.DataFrame, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _call(fitted, method, X, _DATA.y)


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize(
    "columns",
    [[0, 1], [("in", "a"), ("in", "b")], [1.0, np.nan], [1, pd.NA]],
    ids=["numbers", "tuples", "nan", "na"],
)
def test_columns_without_string_names_are_compared(
    name: str, method: str, columns: list[object]
) -> None:
    """scikit-learn compares only strings; 0, 1, ... are the default names."""
    frame = pd.DataFrame(_DATA.X)
    frame.columns = pd.Index(columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _make(name).fit(frame, _DATA.y)
    _call(model, method, pickle.loads(pickle.dumps(frame)), _DATA.y)
    _call(model, method, _DATA.X, _DATA.y)  # an array has no names
    with pytest.raises(ValueError, match="in the same order"):
        _call(model, method, frame.iloc[:, ::-1], _DATA.y)


class _Table:
    """A table of another library, whose ``columns`` have the given content."""

    def __init__(self, X: np.ndarray, columns: object) -> None:
        self.X = X
        self.columns = columns

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        return np.array(self.X, dtype=dtype)


def test_a_table_whose_columns_are_not_names_is_accepted() -> None:
    """In PyArrow, ``columns`` holds the data."""
    few = _DATA.X[:9]
    model = ParametricSFA().fit(_Table(_DATA.X, list(_DATA.X.T)), _DATA.y)
    np.testing.assert_array_equal(
        model.predict(_Table(few, list(few.T))), model.predict(few)
    )


def test_names_of_other_tables_are_compared() -> None:
    """scikit-learn does not see the names of polars, a list of strings."""
    model = ParametricSFA().fit(_Table(_DATA.X, ["a", "b"]), _DATA.y)
    model.predict(_Table(_DATA.X[:9], ["a", "b"]))
    with pytest.raises(ValueError, match="in the same order"):
        model.predict(_Table(_DATA.X[:9, ::-1], ["b", "a"]))


def test_a_later_fit_on_an_array_forgets_the_columns() -> None:
    frame = pd.DataFrame(_DATA.X)
    model = ParametricSFA().fit(frame, _DATA.y).fit(_DATA.X, _DATA.y)
    model.predict(frame[[1, 0]])  # matched by position, as documented


@pytest.mark.parametrize(
    ("y", "same"),
    [
        pytest.param(np.round(_DATA.y, 6), True, id="rounded"),
        pytest.param(_DATA.y + 1e-3, False, id="shifted"),
    ],
)
def test_training_output_is_recognised_by_its_spread(y: np.ndarray, same: bool) -> None:
    assert same_outputs(y, _DATA.y) is same


def test_constant_training_output_allows_for_rounding() -> None:
    """Without a spread, only the last digits may differ."""
    y = np.full(5, 0.3)
    assert same_outputs(np.full(5, 0.1 + 0.2), y)
    assert not same_outputs(y + 1e-12, y)


@pytest.mark.parametrize("method", _METHODS)
def test_array_with_another_number_of_columns_raises(
    fitted: BaseSFAEstimator, method: str
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an array has no feature names
        with pytest.raises(ValueError, match="2 inputs per row"):
            _call(fitted, method, np.ones((len(_DATA.y), 3)), _DATA.y)


@pytest.mark.parametrize("method", _METHODS[1:])
@pytest.mark.parametrize(
    ("y", "message"),
    [
        pytest.param(_DATA.y[:1], "one value per row", id="one-value"),
        pytest.param(_DATA.y[:-1], "one value per row", id="short"),
        pytest.param(np.ones((40, 2)), "1d array", id="two-columns"),
        pytest.param(np.full(40, np.nan), "y contains NaN", id="nan"),
    ],
)
def test_wrong_y_raises(
    fitted: BaseSFAEstimator, method: str, y: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _call(fitted, method, _FRAME, y)


@pytest.mark.parametrize("method", _METHODS[1:])
def test_one_column_y_is_flattened_as_in_fit(
    fitted: BaseSFAEstimator, method: str
) -> None:
    expected = _call(fitted, method, _FRAME, _DATA.y)
    with pytest.warns(DataConversionWarning, match="column-vector"):
        result = _call(fitted, method, _FRAME, _DATA.y[:, None])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name", _MODELS)
def test_data_frame_gives_no_feature_name_warning(name: str) -> None:
    model = _make(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(_FRAME, _DATA.y)
        for method in _METHODS:
            _call(model, method, _FRAME, _DATA.y)
    assert not [w for w in caught if "feature names" in str(w.message)]


def test_inputs_must_stay_positive_after_fit() -> None:
    model = ParametricSFA().fit(_DATA.X, _DATA.y)
    with pytest.raises(ValueError, match="strictly positive"):
        model.predict(-_DATA.X)


@pytest.mark.parametrize("frontier", ["nonlinear", "translg", None])
def test_unknown_frontier_raises(frontier: str | None) -> None:
    with pytest.raises(ValueError, match="'cobb-douglas' or 'translog'"):
        ParametricSFA(frontier=frontier).fit(_DATA.X, _DATA.y)


@pytest.mark.parametrize(
    ("frontier", "inefficiency", "n_rows"),
    [
        ("translog", "half-normal", 4),  # fewer rows than the 8 parameters
        ("cobb-douglas", "half-normal", 5),  # as many rows as parameters
        ("cobb-douglas", "truncated-normal", 6),  # mu counts as a parameter
    ],
)
def test_too_few_rows_warn(frontier: str, inefficiency: str, n_rows: int) -> None:
    model = ParametricSFA(frontier=frontier, inefficiency=inefficiency)
    with pytest.warns(UserWarning, match="more observations"):
        model.fit(_DATA.X[:n_rows], _DATA.y[:n_rows])
    assert model.summary().n_params >= n_rows


def test_one_row_more_than_parameters_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ParametricSFA().fit(_DATA.X[:6], _DATA.y[:6])
    assert not [w for w in caught if "more observations" in str(w.message)]


def test_hidden_dims_stays_as_passed() -> None:
    pytest.importorskip("torch")
    from ml_sfa.models import NNFrontierSFA

    assert NNFrontierSFA().get_params()["hidden_dims"] is None
    assert clone(NNFrontierSFA()).hidden_dims is None
    dims = [4, 3]
    model = NNFrontierSFA(
        hidden_dims=dims, pretrain_epochs=2, finetune_epochs=1, n_inits=1, seed=0
    )
    assert model.get_params()["hidden_dims"] is dims
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_DATA.X, _DATA.y)
    assert model.hidden_dims is dims
    assert dims == [4, 3]


def test_reversed_rows_are_accepted() -> None:
    """PyTorch refused views with negative strides."""
    pytest.importorskip("torch")
    X, y = _DATA.X[::-1], _DATA.y[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _make("nn").fit(X, y)
    np.testing.assert_allclose(model.predict(X)[::-1], model.predict(_DATA.X))


def test_default_layers_are_used_for_none() -> None:
    pytest.importorskip("torch")
    from ml_sfa.models import NNFrontierSFA

    default = NNFrontierSFA()._build_net(2)
    explicit = NNFrontierSFA(hidden_dims=[64, 32])._build_net(2)
    assert [p.shape for p in default.parameters()] == [
        p.shape for p in explicit.parameters()
    ]


def test_declared_scikit_learn_minimum_has_validate_data() -> None:
    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    requirement = next(
        r for r in map(Requirement, project["dependencies"]) if r.name == "scikit-learn"
    )
    minimum = [Version(s.version) for s in requirement.specifier if s.operator == ">="]
    assert minimum and minimum[0] >= Version("1.6")
