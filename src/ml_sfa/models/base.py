"""Base classes for Stochastic Frontier Analysis estimators.

Provides the abstract base estimator ``BaseSFAEstimator`` that all SFA model
implementations must subclass, and the ``SFASummary`` frozen dataclass used to
report fitted-model diagnostics.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import (
    check_array,
    check_is_fitted,
    column_or_1d,
    validate_data,
)

from ml_sfa._types import FloatArray, FrontierType, InefficiencyType

__all__ = ["BaseSFAEstimator", "SFASummary"]

# Relative tolerance with which training data are recognised
_SAME_RTOL = 1e-5


def _column_names(X: object) -> pd.Index | None:
    """Return the column names of a data frame, and None for other data.

    Outside pandas, ``columns`` counts only if it is a list of strings, as in
    polars. In PyArrow it holds the data; scikit-learn compares the names there.
    """
    columns = getattr(X, "columns", None)
    if isinstance(X, pd.DataFrame):
        return pd.Index(list(X.columns))
    if isinstance(columns, list) and all(isinstance(c, str) for c in columns):
        return pd.Index(columns)
    return None


def same_inputs(X: FloatArray, X_train: FloatArray) -> bool:
    """Whether *X* are the training inputs, whatever their units."""
    return X.shape == X_train.shape and bool(
        np.allclose(X, X_train, rtol=_SAME_RTOL, atol=0.0)
    )


def same_outputs(y: FloatArray, y_train: FloatArray) -> bool:
    """Whether *y* is the training output; both must have the same length.

    The tolerance follows the spread of the output and not its size, so that a
    shifted output does not widen it. It allows for rounding in the last digits.
    """
    rounding = 4.0 * np.finfo(np.float64).eps * np.abs(y_train)
    tolerance = _SAME_RTOL * np.std(y_train) + rounding
    return bool(np.all(np.abs(y - y_train) <= tolerance))


# ---------------------------------------------------------------------------
# Summary dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SFASummary:
    """Immutable summary of a fitted SFA model.

    Attributes
    ----------
    n_obs : int
        Number of observations used during fitting.
    n_params : int
        Number of estimated parameters.
    log_likelihood : float
        Maximised log-likelihood value.
    aic : float
        Akaike information criterion.
    bic : float
        Bayesian information criterion.
    sigma_v : float
        Estimated standard deviation of the noise component *v*.
    sigma_u : float
        Estimated standard deviation of the inefficiency component *u*.
    mean_efficiency : float
        Mean technical efficiency across observations.
    frontier_type : str
        Frontier function specification (e.g. ``"cobb-douglas"``).
    inefficiency_dist : str
        Assumed distribution of inefficiency (e.g. ``"half-normal"``).
    """

    n_obs: int
    n_params: int
    log_likelihood: float
    aic: float
    bic: float
    sigma_v: float
    sigma_u: float
    mean_efficiency: float
    frontier_type: str
    inefficiency_dist: str


# ---------------------------------------------------------------------------
# Abstract base estimator
# ---------------------------------------------------------------------------


class BaseSFAEstimator(BaseEstimator, abc.ABC):  # type: ignore[misc]
    """Abstract base class for all SFA estimators.

    Inherits from :class:`sklearn.base.BaseEstimator` so that concrete
    subclasses automatically gain ``get_params`` / ``set_params`` and are
    compatible with scikit-learn pipelines, grid search, etc.

    Parameters
    ----------
    frontier : FrontierType
        Functional form of the deterministic frontier.
        One of ``"cobb-douglas"`` or ``"translog"``.
    inefficiency : InefficiencyType
        Distributional assumption for the one-sided inefficiency term *u*.
        One of ``"half-normal"``, ``"truncated-normal"``, or ``"exponential"``.
    cost : bool
        If ``True`` the model is a *cost* frontier (inefficiency increases
        the dependent variable).  Default is ``False`` (production frontier).
    """

    def __init__(
        self,
        frontier: FrontierType = "cobb-douglas",
        inefficiency: InefficiencyType = "half-normal",
        *,
        cost: bool = False,
    ) -> None:
        self.frontier = frontier
        self.inefficiency = inefficiency
        self.cost = cost

    # -- abstract interface -------------------------------------------------

    @abc.abstractmethod
    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the model to training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.
        y : array-like of shape (n_samples,)
            Logarithm of the output, or of the cost with ``cost=True``.

        Returns
        -------
        Self
            The fitted estimator instance.
        """

    @abc.abstractmethod
    def predict(self, X: FloatArray) -> FloatArray:
        """Predict frontier values for *X*.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.

        Returns
        -------
        FloatArray
            Predicted frontier values of shape (n_samples,).
        """

    @abc.abstractmethod
    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate technical efficiency for each observation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.
        y : array-like of shape (n_samples,)
            Observed output.

        Returns
        -------
        FloatArray
            Technical efficiency values in [0, 1] of shape (n_samples,).
        """

    @abc.abstractmethod
    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate the one-sided inefficiency component *u* for each observation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.
        y : array-like of shape (n_samples,)
            Observed output.

        Returns
        -------
        FloatArray
            Estimated inefficiency values of shape (n_samples,).
        """

    @abc.abstractmethod
    def get_noise(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate the symmetric noise component *v* for each observation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.
        y : array-like of shape (n_samples,)
            Observed output.

        Returns
        -------
        FloatArray
            Estimated noise values of shape (n_samples,).
        """

    @abc.abstractmethod
    def log_likelihood(self) -> float:
        """Return the maximised log-likelihood of the fitted model.

        Returns
        -------
        float
            Log-likelihood value.
        """

    @abc.abstractmethod
    def summary(self) -> SFASummary:
        """Return a summary of the fitted model.

        Returns
        -------
        SFASummary
            Frozen dataclass with model diagnostics.
        """

    # -- concrete helpers ---------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise ``NotFittedError`` if the model has not been fitted yet.

        Uses :func:`sklearn.utils.validation.check_is_fitted` which inspects
        the ``is_fitted_`` attribute (or any trailing-underscore attribute).
        """
        check_is_fitted(self)

    def _check_X(self, X: FloatArray) -> FloatArray:
        """Check the inputs of a method that is called after ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite values, with the columns of ``fit``.

        Returns
        -------
        FloatArray
            *X* as a ``float64`` array.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If the number or the names of the columns differ from those in
            ``fit``, or a value is not finite.
        """
        self._check_fitted()
        # For data frames scikit-learn names the columns that differ.
        if not hasattr(X, "columns"):
            shape = np.shape(X)
            if len(shape) == 2 and shape[1] != self.n_features_in_:
                msg = (
                    f"X must have {self.n_features_in_} inputs per row, "
                    f"got shape {shape}."
                )
                raise ValueError(msg)
        X_out: FloatArray = validate_data(self, X, reset=False, dtype="float64")
        # scikit-learn does not compare names that are not strings, such as the
        # default names 0, 1, ... of pandas, nor those of polars.
        fitted, columns = getattr(self, "_columns", None), _column_names(X)
        # Unlike ==, equals() takes missing labels as equal.
        if fitted is not None and columns is not None and not columns.equals(fitted):
            msg = (
                "X must have the columns of fit, in the same order: "
                f"expected {list(fitted)}, got {list(columns)}."
            )
            raise ValueError(msg)
        return X_out

    def _check_X_y(self, X: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Check inputs and output of a method that is called after ``fit``.

        As :meth:`_check_X`; *y* must also be finite, with one value per row of
        *X*. As in ``fit``, a *y* of one column is flattened with a warning.
        """
        X_out = self._check_X(X)
        y_out: FloatArray = check_array(
            y, ensure_2d=False, dtype="float64", input_name="y"
        )
        y_out = column_or_1d(y_out, warn=True)
        if len(y_out) != len(X_out):
            msg = (
                f"y must have one value per row of X: got {len(y_out)} values "
                f"for {len(X_out)} rows."
            )
            raise ValueError(msg)
        return X_out, y_out

    def _validate_data(
        self,
        X: FloatArray,
        y: FloatArray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and convert input arrays using sklearn utilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input matrix.
        y : array-like of shape (n_samples,)
            Target vector.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Validated (X, y) as numpy arrays with dtype ``float64``.
        """
        X_out, y_out = validate_data(
            self,
            X,
            y,
            accept_sparse=False,
            dtype="float64",
            ensure_2d=True,
            multi_output=False,
        )
        self._columns = _column_names(X)
        return X_out, y_out
