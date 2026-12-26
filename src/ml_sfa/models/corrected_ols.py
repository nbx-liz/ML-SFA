"""Frontier from least squares with a corrected intercept (COLS and MOLS)."""

from __future__ import annotations

import warnings
from typing import Self

import numpy as np

from ml_sfa._types import FloatArray, FrontierType, InefficiencyType
from ml_sfa.models._inference import (
    coefficient_names,
    normal_log_likelihood,
    orthogonal_basis,
)
from ml_sfa.models._moments import conditional_inefficiency, moment_estimates
from ml_sfa.models.base import BaseSFAEstimator, SFASummary
from ml_sfa.models.parametric import (
    _nll_exponential,
    _nll_half_normal,
    build_design_matrix,
    check_frontier,
    warn_if_few_observations,
)

__all__ = ["CorrectedOLS"]

_LOSSES = {"half-normal": _nll_half_normal, "exponential": _nll_exponential}


class CorrectedOLS(BaseSFAEstimator):
    """Least squares with a corrected intercept, a simple baseline.

    Least squares estimates the slopes of the frontier. The intercept is then
    shifted in one of two ways:

    - With a distribution, by the mean inefficiency, which follows from the
      second and third moments of the residuals. Deviations from the frontier are
      noise and inefficiency.
    - With ``inefficiency=None``, to the largest residual (the smallest for
      cost). There is no noise, and one outlier moves the whole frontier.

    The literature calls these variants COLS and MOLS, but authors do not agree
    which is which: Olson, Schmidt and Waldman (1980) call the first one COLS,
    Greene (2008) the second one.

    Parameters
    ----------
    frontier : FrontierType
        ``"cobb-douglas"`` or ``"translog"``.
    inefficiency : InefficiencyType or None
        ``"half-normal"``, ``"exponential"`` or ``None``.
    cost : bool
        If ``True``, estimates a cost frontier where inefficiency *increases*
        the dependent variable.

    Attributes (set after ``fit``)
    ----------
    coef_ : FloatArray
        Coefficients of the design matrix, with the corrected intercept.
    coef_names_ : list[str]
        Names of the coefficients, as in ``ParametricSFA``.
    sigma_v_ : float
        Standard deviation of the noise; 0 with ``inefficiency=None``.
    sigma_u_ : float
        Scale of the inefficiency; ``nan`` with ``inefficiency=None``.
    log_likelihood_ : float
        Log-likelihood at the estimates, which do not maximise it. ``nan``
        without noise.
    n_features_in_ : int
        Number of raw input features seen during fit.
    is_fitted_ : bool
        ``True`` after a successful call to ``fit``.
    """

    def __init__(
        self,
        frontier: FrontierType = "cobb-douglas",
        inefficiency: InefficiencyType | None = "half-normal",
        *,
        cost: bool = False,
    ) -> None:
        super().__init__(frontier=frontier, cost=cost)
        self.inefficiency = inefficiency  # type: ignore[assignment]

    # -- private helpers ----------------------------------------------------

    def _epsilon(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Deviations from the frontier, with the sign of production."""
        deviation: FloatArray = y - build_design_matrix(X, self.frontier) @ self.coef_
        return -deviation if self.cost else deviation

    def _inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimates of ``u`` for data that are already checked."""
        return conditional_inefficiency(
            self._epsilon(X, y), self.sigma_v_, self.sigma_u_, self._distribution
        )

    def _likelihood(self, Z: FloatArray, y: FloatArray) -> float:
        """Log-likelihood at the estimates."""
        if self._distribution is None or self.sigma_v_ == 0.0:
            return float("nan")
        if self.sigma_u_ == 0.0:
            return normal_log_likelihood(Z, y)
        # On standardised data, because the function limits very small scales.
        epsilon = y - Z @ self.coef_
        scale = float(np.hypot(self.sigma_v_, self.sigma_u_))
        params = np.log([self.sigma_v_ / scale, self.sigma_u_ / scale])
        loss = _LOSSES[self._distribution](
            params, np.empty((len(y), 0)), epsilon / scale, self.cost
        )
        return -loss - len(y) * float(np.log(scale))

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the frontier by least squares and correct the intercept.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)`` with positive
            values (will be log-transformed internally).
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
            For an unknown ``frontier`` or ``inefficiency``, or data that cannot
            be used.

        Warns
        -----
        UserWarning
            If there are not more observations than parameters, or if the moments
            of the residuals leave no inefficiency or no noise.
        """
        check_frontier(self.frontier)
        distribution = self.inefficiency
        known = isinstance(distribution, str) and distribution in _LOSSES
        if distribution is not None and not known:
            msg = (
                "inefficiency must be 'half-normal', 'exponential' or None, "
                f"got {distribution!r}."
            )
            raise ValueError(msg)
        X_val, y_val = self._validate_data(X, y)
        Z = build_design_matrix(X_val, self.frontier)
        n_obs, k = Z.shape
        self._distribution = distribution
        self._n_params = k if distribution is None else k + 2
        warn_if_few_observations(n_obs, self._n_params)

        # Orthogonal columns keep the digits of inputs in large units.
        Q, to_beta = orthogonal_basis(Z)
        origin = Q.T @ y_val / n_obs
        sign = -1.0 if self.cost else 1.0
        residuals = sign * (y_val - Q @ origin)
        rounding = 100.0 * np.finfo(float).eps * float(np.max(np.abs(y_val)))
        if np.std(residuals) <= rounding:
            residuals = np.zeros(n_obs)  # y is an exact function of the inputs

        if distribution is None:
            shift = float(np.max(residuals))
            self.sigma_v_: float = 0.0
            self.sigma_u_: float = float("nan")
        else:
            estimates = moment_estimates(residuals, distribution)
            shift = estimates.mean_u
            self.sigma_v_ = estimates.sigma_v
            self.sigma_u_ = estimates.sigma_u
            if estimates.warning is not None:
                msg = f"CorrectedOLS: {estimates.warning}."
                warnings.warn(msg, UserWarning, stacklevel=2)
        self.coef_ = to_beta @ origin
        self.coef_[0] += sign * shift

        inputs = getattr(self, "feature_names_in_", None)
        if inputs is None:
            inputs = [f"x{j + 1}" for j in range(X_val.shape[1])]
        self.coef_names_ = coefficient_names(inputs, self.frontier)
        self.log_likelihood_ = self._likelihood(Z, y_val)
        self._n_obs = n_obs
        u_hat = self._inefficiency(X_val, y_val)
        self._mean_efficiency = float(np.mean(np.exp(-u_hat)))
        self.n_features_in_ = X_val.shape[1]
        self.is_fitted_ = True
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Return the frontier for any positive inputs.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        FloatArray
            Frontier values on the scale of ``y``.
        """
        Z = build_design_matrix(self._check_X(X), self.frontier)
        prediction: FloatArray = Z @ self.coef_
        return prediction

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
            Technical efficiency in ``(0, 1]``.
        """
        return np.exp(-self.get_inefficiency(X, y))

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Return the inefficiency ``u_hat`` for each observation.

        This is the conditional mean of ``u`` (Jondrow et al., 1982). Without
        noise it is the distance to the frontier, and 0 for new observations
        beyond the frontier.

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
        return self._inefficiency(*self._check_X_y(X, y))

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
        noise = self._epsilon(X_arr, y_arr) + self._inefficiency(X_arr, y_arr)
        return -noise if self.cost else noise

    def log_likelihood(self) -> float:
        """Return the log-likelihood at the estimates, or ``nan`` without noise.

        Returns
        -------
        float
            Log-likelihood value. It is not the maximum.
        """
        self._check_fitted()
        return self.log_likelihood_

    def summary(self) -> SFASummary:
        """Return a summary of the fitted model.

        Returns
        -------
        SFASummary
            AIC and BIC are ``nan``, because the likelihood is not maximised.
            ``inefficiency_dist`` is ``"none"`` with ``inefficiency=None``.
        """
        self._check_fitted()
        return SFASummary(
            n_obs=self._n_obs,
            n_params=self._n_params,
            log_likelihood=self.log_likelihood_,
            aic=float("nan"),
            bic=float("nan"),
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type=self.frontier,
            inefficiency_dist=self._distribution or "none",
        )
