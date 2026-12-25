"""Regression tests for #52 for BARTFrontierSFA, which needs MCMC to fit."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import DataConversionWarning

pytest.importorskip("pymc")
pytest.importorskip("pymc_bart")

from ml_sfa.data import simulate_sfa  # noqa: E402
from ml_sfa.models import BARTFrontierSFA  # noqa: E402

_METHODS = (
    "predict",
    "efficiency",
    "get_inefficiency",
    "get_noise",
    "credible_interval",
)
_DATA = simulate_sfa(n_obs=30, n_inputs=2, sigma_u=0.3, seed=0)
_FRAME = pd.DataFrame(_DATA.X, columns=["a", "b"])
_TINY = _DATA.X * 1e-10
_SHIFTED = _DATA.y + 1e6


def _fit(X: object, y: np.ndarray) -> tuple[BARTFrontierSFA, list[str]]:
    model = BARTFrontierSFA(n_trees=5, n_draws=10, n_tune=10, n_chains=1, seed=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return model, [str(w.message) for w in caught]


def _call(model: BARTFrontierSFA, method: str, X: object, y: object) -> object:
    if method == "predict":
        return model.predict(X)
    return getattr(model, method)(X, y)


@pytest.fixture(scope="module")
def fitted() -> tuple[BARTFrontierSFA, list[str]]:
    return _fit(_FRAME, _DATA.y)


@pytest.fixture(scope="module")
def tiny() -> BARTFrontierSFA:
    """Inputs near 1e-10 and an output far from zero."""
    return _fit(_TINY, _SHIFTED)[0]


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
    fitted: tuple[BARTFrontierSFA, list[str]],
    method: str,
    X: pd.DataFrame,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _call(fitted[0], method, X, _DATA.y)


@pytest.mark.parametrize("method", _METHODS[1:])
@pytest.mark.parametrize(
    ("y", "message"),
    [
        pytest.param(_DATA.y[:1], "one value per row", id="one-value"),
        pytest.param(np.ones((30, 2)), "1d array", id="two-columns"),
        pytest.param(np.full(30, np.nan), "y contains NaN", id="nan"),
    ],
)
def test_wrong_y_raises(
    fitted: tuple[BARTFrontierSFA, list[str]],
    method: str,
    y: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _call(fitted[0], method, _FRAME, y)


@pytest.mark.parametrize("method", _METHODS[1:])
def test_one_column_y_is_flattened_as_in_fit(
    fitted: tuple[BARTFrontierSFA, list[str]], method: str
) -> None:
    expected = _call(fitted[0], method, _FRAME, _DATA.y)
    with pytest.warns(DataConversionWarning, match="column-vector"):
        result = _call(fitted[0], method, _FRAME, _DATA.y[:, None])
    np.testing.assert_array_equal(result, expected)


def test_data_frame_gives_no_feature_name_warning(
    fitted: tuple[BARTFrontierSFA, list[str]],
) -> None:
    model, messages = fitted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for method in _METHODS:
            _call(model, method, _FRAME, _DATA.y)
        model.efficiency(_FRAME, _DATA.y + 0.5)  # not the training output
    messages = messages + [str(w.message) for w in caught]
    assert not [m for m in messages if "feature names" in m]


def test_other_tiny_inputs_are_not_the_training_data(tiny: BARTFrontierSFA) -> None:
    with pytest.raises(NotImplementedError, match="Out-of-sample"):
        tiny.predict(_TINY[::-1])


def test_other_shifted_output_is_not_the_training_data(tiny: BARTFrontierSFA) -> None:
    training = tiny.efficiency(_TINY, _SHIFTED)
    assert not np.allclose(tiny.efficiency(_TINY, _SHIFTED + 0.5), training)
    with pytest.raises(NotImplementedError, match="training data"):
        tiny.credible_interval(_TINY, _SHIFTED + 0.5)


def test_training_data_with_rounding_is_recognised(tiny: BARTFrontierSFA) -> None:
    training = tiny.efficiency(_TINY, _SHIFTED)
    X = _TINY * (1.0 + 1e-12)
    y = np.nextafter(_SHIFTED, np.inf)
    np.testing.assert_array_equal(tiny.efficiency(X, y), training)
    lower, upper = tiny.credible_interval(X, y)
    assert np.all(lower <= upper)
