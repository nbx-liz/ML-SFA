"""Stochastic nonparametric envelopment of data (StoNED)."""

from __future__ import annotations

import warnings
from typing import Literal, Self

import numpy as np

from ml_sfa._types import FloatArray
from ml_sfa.models._cnls import envelope, shape_constrained_regression
from ml_sfa.models._moments import (
    conditional_inefficiency,
    moment_estimates,
    quasi_likelihood_estimates,
)
from ml_sfa.models.base import BaseSFAEstimator, SFASummary

__all__ = ["StoNED"]

_ESTIMATES = {
    "moments": lambda residuals: moment_estimates(residuals, "half-normal"),
    "quasi-likelihood": quasi_likelihood_estimates,
}
_RETURNS = ("variable", "constant")
_MANY_OBSERVATIONS = 500
# A smaller standard deviation of the residuals is within the error of the solver.
# They are logarithms, so this does not depend on the units.
_NO_RESIDUAL = 1e-4
# Largest relative difference of a training row that was rounded, also to float32.
_SAME_ROW = 1e-7


class StoNED(BaseSFAEstimator):
    """Frontier with shape constraints instead of a functional form.

    The frontier of output is increasing and concave in the inputs, the one of
    cost increasing and convex. Least squares with these constraints gives the
    average output; the frontier is this function times a constant that follows
    from the mean inefficiency (Kuosmanen and Kortelainen, 2012). Inefficiency is
    half-normal.

    The constraints compare every pair of observations, so the time grows quickly
    with the size of the data.

    Parameters
    ----------
    cost : bool
        If ``True``, estimates a cost frontier where inefficiency *increases*
        the dependent variable.
    returns_to_scale : str
        ``"variable"`` or ``"constant"``. With constant returns, twice the inputs
        give twice the output.
    method : str
        How noise and inefficiency are separated: ``"moments"`` of the residuals
        or ``"quasi-likelihood"``.

    Attributes (set after ``fit``)
    ----------
    sigma_v_ : float
        Standard deviation of the noise.
    sigma_u_ : float
        Scale of the half-normal inefficiency.
    n_features_in_ : int
        Number of raw input features seen during fit.
    is_fitted_ : bool
        ``True`` after a successful call to ``fit``.
    """

    def __init__(
        self,
        *,
        cost: bool = False,
        returns_to_scale: Literal["variable", "constant"] = "variable",
        method: Literal["moments", "quasi-likelihood"] = "moments",
    ) -> None:
        super().__init__(cost=cost)
        self.returns_to_scale = returns_to_scale
        self.method = method

    # -- private helpers ----------------------------------------------------

    def _check_params(self) -> None:
        """Raise ``ValueError`` for an unknown option."""
        for name, allowed in (
            ("returns_to_scale", _RETURNS),
            ("method", tuple(_ESTIMATES)),
        ):
            value = getattr(self, name)
            if not (isinstance(value, str) and value in allowed):
                msg = f"{name} must be {allowed[0]!r} or {allowed[1]!r}, got {value!r}."
                raise ValueError(msg)

    def _predict(self, X: FloatArray) -> FloatArray:
        """``predict`` for inputs that are already checked."""
        _check_positive(X)
        # Training rows keep their fitted values. Where the frontier is steep, the
        # tolerance of the solver would change them.
        frontier = np.full(len(X), np.nan)
        for i, x in enumerate(X):
            with np.errstate(over="ignore"):
                difference = np.max(np.abs(self._X_fit - x) / x, axis=1)
            nearest = int(np.argmin(difference))
            if difference[nearest] <= _SAME_ROW:
                frontier[i] = self._frontier_fit[nearest]
        new = np.isnan(frontier)
        frontier[new] = envelope(
            X[new],
            self._X_fit,
            self._frontier_fit,
            cost=self.cost,
            constant=self._constant,
        )
        n_undefined = int(np.isnan(frontier).sum())
        if n_undefined:
            reason = (
                "an output is above those of all combinations of the training data"
                if self.cost
                else "an input is below those of all combinations of the training data"
            )
            msg = (
                f"StoNED: the frontier is not defined for {n_undefined} of {len(X)} "
                f"rows, because {reason}. Their results are nan."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        return frontier

    def _decompose(self, frontier: FloatArray, y: FloatArray) -> FloatArray:
        """Return the inefficiency for given frontier values."""
        epsilon = frontier - y if self.cost else y - frontier
        u_hat = conditional_inefficiency(
            epsilon, self.sigma_v_, self.sigma_u_, "half-normal"
        )
        return np.where(np.isnan(epsilon), np.nan, u_hat)

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the frontier and separate noise from inefficiency.

        Parameters
        ----------
        X : FloatArray
            Positive inputs in original units ``(n_samples, n_features)``; with
            ``cost=True`` the outputs.
        y : FloatArray
            Logarithm of the output, or of the cost with ``cost=True``, of shape
            ``(n_samples,)``.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        ValueError
            For an unknown option, or data that cannot be used.
        RuntimeError
            If the solver finds no solution.

        Warns
        -----
        UserWarning
            For more than 500 observations, or if the residuals leave no
            inefficiency or no noise.
        """
        self._check_params()
        X_val, y_val = self._validate_data(X, y)
        _check_positive(X_val)
        n_obs, n_inputs = X_val.shape
        if n_obs > _MANY_OBSERVATIONS:
            msg = (
                f"StoNED: {n_obs} observations can take minutes or hours, because "
                "the number of constraints grows with their square."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)

        constant = self.returns_to_scale == "constant"
        average = shape_constrained_regression(
            X_val, y_val, cost=self.cost, constant=constant
        )
        sign = -1.0 if self.cost else 1.0
        residuals = sign * (y_val - average)
        if np.std(residuals) <= _NO_RESIDUAL:
            residuals = np.zeros(n_obs)
        estimates = _ESTIMATES[self.method](residuals)
        if estimates.warning is not None:
            msg = f"StoNED: {estimates.warning}."
            warnings.warn(msg, UserWarning, stacklevel=2)

        self.sigma_v_ = estimates.sigma_v
        self.sigma_u_ = estimates.sigma_u
        self._constant = constant
        self._X_fit = X_val.copy()
        self._frontier_fit = average + sign * estimates.mean_u
        self._n_params = n_obs * (n_inputs + (0 if constant else 1)) + 2
        u_hat = self._decompose(self._frontier_fit, y_val)
        self._mean_efficiency = float(np.mean(np.exp(-u_hat)))
        self.n_features_in_ = n_inputs
        self.is_fitted_ = True
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Return the frontier for any positive inputs.

        Between and beyond the training data, the frontier is not unique. This is
        the smallest one that fits the estimates, and the largest one for cost.
        Where none exists, the result is ``nan``, with a warning.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        FloatArray
            Frontier values on the scale of ``y``.
        """
        return self._predict(self._check_X(X))

    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Return ``exp(-u_hat)`` for each observation.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Technical efficiency in ``(0, 1]``, or ``nan`` where ``predict`` is.
        """
        X_arr, y_arr = self._check_X_y(X, y)
        return np.exp(-self._decompose(self._predict(X_arr), y_arr))

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Return the conditional mean of ``u`` (Jondrow et al., 1982).

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Non-negative inefficiency estimates.
        """
        X_arr, y_arr = self._check_X_y(X, y)
        return self._decompose(self._predict(X_arr), y_arr)

    def get_noise(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Return the deviation from the frontier without the inefficiency.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Estimated noise values.
        """
        X_arr, y_arr = self._check_X_y(X, y)
        frontier = self._predict(X_arr)
        u_hat = self._decompose(frontier, y_arr)
        return y_arr - frontier + (-u_hat if self.cost else u_hat)

    def log_likelihood(self) -> float:
        """Return ``nan``: the frontier has no likelihood.

        Returns
        -------
        float
            ``nan``.
        """
        self._check_fitted()
        return float("nan")

    def summary(self) -> SFASummary:
        """Return a summary of the fitted model.

        Returns
        -------
        SFASummary
            Likelihood, AIC and BIC are ``nan``. ``n_params`` counts the
            coefficients of all hyperplanes; most of them are not free.
        """
        self._check_fitted()
        return SFASummary(
            n_obs=len(self._X_fit),
            n_params=self._n_params,
            log_likelihood=float("nan"),
            aic=float("nan"),
            bic=float("nan"),
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type="convex" if self.cost else "concave",
            inefficiency_dist="half-normal",
        )


def _check_positive(X: FloatArray) -> None:
    if np.any(X <= 0.0):
        msg = "All values in X must be strictly positive."
        raise ValueError(msg)
