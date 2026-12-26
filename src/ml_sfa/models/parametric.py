"""Parametric Stochastic Frontier Analysis estimator.

Implements traditional parametric SFA with Cobb-Douglas and Translog frontier
specifications, half-normal / truncated-normal / exponential inefficiency
distributions, and maximum likelihood estimation via ``scipy.optimize``.

Technical efficiency is estimated using the JLMS (Jondrow et al., 1982)
conditional expectation formula.
"""

from __future__ import annotations

import warnings
from typing import Self

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from scipy.special import erfcx, log_ndtr
from scipy.stats import skew

from ml_sfa._types import FloatArray, FrontierType, InefficiencyType
from ml_sfa.models._inference import (
    InefficiencyTest,
    coefficient_covariance,
    coefficient_names,
    coefficient_table,
    likelihood_ratio_test,
    normal_log_likelihood,
    orthogonal_basis,
)
from ml_sfa.models.base import BaseSFAEstimator, SFASummary
from ml_sfa.utils.distributions import (
    MAX_LOG_SIGMA,
    MAX_MU_RATIO,
    Exponential,
    HalfNormal,
    InefficiencyDistribution,
    TruncatedNormal,
)

__all__ = ["ParametricSFA", "build_design_matrix"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOG_2_OVER_PI = float(np.log(2.0 / np.pi))
_LOG_2PI = float(np.log(2.0 * np.pi))

# Clipping bounds for numerical stability
_MIN_SIGMA = 1e-8
_MU_RATIO_STARTS = (0.0, 1.0, -1.0)
_FRONTIERS = ("cobb-douglas", "translog")
# Share of the residual variance that a second starting point gives to the
# noise. Much smaller shares find higher maxima at a sigma_v of almost zero. In
# small samples these are artefacts, with twice the error of the efficiencies.
_LOW_NOISE_SHARE = 0.05


# ---------------------------------------------------------------------------
# Module-level helper: design matrix construction
# ---------------------------------------------------------------------------


def build_design_matrix(X: FloatArray, frontier_type: FrontierType) -> FloatArray:
    """Build the regression design matrix from raw inputs.

    Parameters
    ----------
    X : FloatArray
        Raw input matrix of shape ``(n, p)`` with **positive** values.
    frontier_type : FrontierType
        ``"cobb-douglas"`` or ``"translog"``.

    Returns
    -------
    FloatArray
        Design matrix *Z* with an intercept column prepended.

        * Cobb-Douglas: ``(n, p + 1)`` -- ``[1, ln x_1, ..., ln x_p]``
        * Translog: ``(n, 1 + p + p*(p+1)/2)`` -- intercept, log terms,
          ``0.5 * ln(x_j)^2`` squared terms, and ``ln(x_j)*ln(x_k)``
          cross-product terms for ``j < k``.
    """
    if np.any(X <= 0):
        msg = "All values in X must be strictly positive (log-transformed internally)."
        raise ValueError(msg)

    n, p = X.shape
    ln_x = np.log(X)
    ones = np.ones((n, 1), dtype=X.dtype)

    if frontier_type == "cobb-douglas":
        return np.hstack([ones, ln_x])

    # Translog: intercept + linear + 0.5*squared + cross-products
    squared = 0.5 * ln_x**2

    cross_terms: list[FloatArray] = []
    for j in range(p):
        for k in range(j + 1, p):
            cross_terms.append((ln_x[:, j] * ln_x[:, k]).reshape(-1, 1))

    parts = [ones, ln_x, squared]
    if cross_terms:
        parts.append(np.hstack(cross_terms))
    return np.hstack(parts)


# ---------------------------------------------------------------------------
# Checks shared with CorrectedOLS
# ---------------------------------------------------------------------------


def check_frontier(frontier: object) -> None:
    """Raise ``ValueError`` for an unknown frontier."""
    if not (isinstance(frontier, str) and frontier in _FRONTIERS):
        allowed = " or ".join(map(repr, _FRONTIERS))
        msg = f"frontier must be {allowed}, got {frontier!r}."
        raise ValueError(msg)


def warn_if_few_observations(n_obs: int, n_params: int) -> None:
    """Warn the caller of ``fit`` if the parameters explain all observations."""
    if n_obs <= n_params:
        msg = (
            f"The model has {n_params} parameters but only {n_obs} observations, "
            "so the estimates and efficiencies are not meaningful. Use more "
            "observations than parameters, or a simpler model."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Negative log-likelihood functions (one per distribution family)
# ---------------------------------------------------------------------------


def _unpack_sigmas(params: FloatArray, k: int) -> tuple[float, float]:
    """Extract sigma_v and sigma_u from the parameter vector.

    Parameters
    ----------
    params : FloatArray
        Full parameter vector.
    k : int
        Number of beta coefficients.

    Returns
    -------
    tuple[float, float]
        ``(sigma_v, sigma_u)`` both clipped to ``[MIN_SIGMA, inf)``.
    """
    sv = float(np.exp(np.clip(params[k], -MAX_LOG_SIGMA, MAX_LOG_SIGMA)))
    su = float(np.exp(np.clip(params[k + 1], -MAX_LOG_SIGMA, MAX_LOG_SIGMA)))
    return max(sv, _MIN_SIGMA), max(su, _MIN_SIGMA)


def _nll_half_normal(
    params: FloatArray,
    Z: FloatArray,
    y: FloatArray,
    cost: bool,
) -> float:
    """Negative log-likelihood for the half-normal SFA model.

    Parameters
    ----------
    params : FloatArray
        ``[beta_0, ..., beta_k, ln_sigma_v, ln_sigma_u]``.
    Z : FloatArray
        Design matrix ``(n, k+1)``.
    y : FloatArray
        Observed output ``(n,)``.
    cost : bool
        ``True`` for cost frontier.

    Returns
    -------
    float
        Negative log-likelihood value.
    """
    k = Z.shape[1]
    beta = params[:k]
    sigma_v, sigma_u = _unpack_sigmas(params, k)

    sigma_sq = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma_sq)
    lam = sigma_u / sigma_v

    epsilon = y - Z @ beta  # v - u (production) or v + u (cost)

    # Sign factor: for production Phi(-eps*lam/sigma), for cost Phi(eps*lam/sigma)
    phi_sign = 1.0 if cost else -1.0

    n = len(y)
    ll = (
        -n * np.log(sigma)
        + np.sum(log_ndtr(phi_sign * epsilon * lam / sigma))
        - np.sum(epsilon**2) / (2.0 * sigma_sq)
        + 0.5 * n * _LOG_2_OVER_PI
    )
    return -float(ll)


def _nll_truncated_normal(
    params: FloatArray,
    Z: FloatArray,
    y: FloatArray,
    cost: bool,
    mu: float,
) -> float:
    """Negative log-likelihood for the truncated-normal SFA model.

    Parameters
    ----------
    params : FloatArray
        ``[beta_0, ..., beta_k, ln_sigma_v, ln_sigma_u]``.
    Z : FloatArray
        Design matrix ``(n, k+1)``.
    y : FloatArray
        Observed output ``(n,)``.
    cost : bool
        ``True`` for cost frontier.
    mu : float
        Location parameter of the pre-truncation normal.

    Returns
    -------
    float
        Negative log-likelihood value.
    """
    k = Z.shape[1]
    beta = params[:k]
    sigma_v, sigma_u = _unpack_sigmas(params, k)

    sigma_sq = sigma_v**2 + sigma_u**2
    sigma = np.sqrt(sigma_sq)
    sigma_star = np.sqrt(sigma_u**2 * sigma_v**2 / sigma_sq)

    epsilon = y - Z @ beta
    # For production: epsilon = v - u, for JLMS mu_star uses -epsilon
    # For cost: epsilon = v + u, need to flip sign
    eps_adj = epsilon if not cost else -epsilon

    mu_star = (-eps_adj * sigma_u**2 + mu * sigma_v**2) / sigma_sq

    n = len(y)
    ll = (
        -n * float(log_ndtr(mu / sigma_u))
        - n * np.log(sigma)
        + np.sum(log_ndtr(mu_star / sigma_star))
        - np.sum((eps_adj + mu) ** 2) / (2.0 * sigma_sq)
        - 0.5 * n * _LOG_2PI
    )
    return -float(ll)


def _nll_exponential(
    params: FloatArray,
    Z: FloatArray,
    y: FloatArray,
    cost: bool,
) -> float:
    """Negative log-likelihood for the exponential SFA model.

    Parameters
    ----------
    params : FloatArray
        ``[beta_0, ..., beta_k, ln_sigma_v, ln_sigma_u]``.
    Z : FloatArray
        Design matrix ``(n, k+1)``.
    y : FloatArray
        Observed output ``(n,)``.
    cost : bool
        ``True`` for cost frontier.

    Returns
    -------
    float
        Negative log-likelihood value.
    """
    k = Z.shape[1]
    beta = params[:k]
    sigma_v, sigma_u = _unpack_sigmas(params, k)

    epsilon = y - Z @ beta
    # For production: epsilon = v - u.  For cost: flip sign.
    eps_adj = epsilon if not cost else -epsilon

    n = len(y)
    a = eps_adj / sigma_v + sigma_v / sigma_u
    # Both forms are equal. The usual one (lower) loses its digits for small
    # sigma_u, where a is large; the one with erfcx for small sigma_v, where a
    # is very negative.
    upper = np.log(0.5 * erfcx(np.maximum(a, 0.0) / np.sqrt(2.0))) - eps_adj**2 / (
        2.0 * sigma_v**2
    )
    lower = (
        sigma_v**2 / (2.0 * sigma_u**2)
        + eps_adj / sigma_u
        + log_ndtr(-np.minimum(a, 0.0))
    )
    ll = -n * np.log(sigma_u) + np.sum(np.where(a > 0.0, upper, lower))
    return -float(ll)


# ---------------------------------------------------------------------------
# ParametricSFA estimator
# ---------------------------------------------------------------------------


class ParametricSFA(BaseSFAEstimator):
    """Traditional parametric Stochastic Frontier Analysis estimator.

    Fits a stochastic frontier model using maximum likelihood estimation.
    Supports Cobb-Douglas and Translog frontier specifications with
    half-normal, truncated-normal, or exponential inefficiency distributions.

    The likelihood can have several maxima, above all in small samples or with
    little noise. ``fit`` starts from estimates based on the moments of the
    least squares residuals and does not search for the highest maximum, which
    is often an artefact without any noise.

    With ``inefficiency="truncated-normal"`` and much noise, the efficiencies
    can be far off even with 1000 or more observations. Compare with a
    half-normal fit: a clearly smaller ``sigma_v_`` than there is a warning sign,
    also when it is not close to zero.

    Parameters
    ----------
    frontier : FrontierType
        Frontier function specification: ``"cobb-douglas"`` or ``"translog"``.
    inefficiency : InefficiencyType
        Inefficiency distribution: ``"half-normal"``, ``"truncated-normal"``,
        or ``"exponential"``.
    cost : bool
        If ``True``, estimates a cost frontier where inefficiency *increases*
        the dependent variable.
    max_iter : int
        Maximum number of optimiser iterations.
    tol : float
        Convergence tolerance for the optimiser: the smallest relative change of
        the likelihood of the standardised data.

    Attributes (set after ``fit``)
    ----------
    coef_ : FloatArray
        Estimated coefficients of the design matrix.
    coef_names_ : list[str]
        Names of the coefficients, such as ``"ln_x1"`` or ``"0.5*ln_x1^2"``. They
        use the column names when ``X`` is a data frame.
    sigma_v_ : float
        Estimated noise standard deviation.
    sigma_u_ : float
        Estimated inefficiency scale parameter.
    mu_ : float
        Estimated location of the normal distribution before truncation. Set
        only for ``inefficiency="truncated-normal"``. ``mu_ / sigma_u_`` is
        limited to [-10, 10] because larger values are not identified.
    log_likelihood_ : float
        Maximised log-likelihood.
    n_features_in_ : int
        Number of raw input features seen during fit.
    is_fitted_ : bool
        ``True`` after a successful call to ``fit``.
    """

    def __init__(
        self,
        frontier: FrontierType = "cobb-douglas",
        inefficiency: InefficiencyType = "half-normal",
        *,
        cost: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-10,
    ) -> None:
        super().__init__(frontier=frontier, inefficiency=inefficiency, cost=cost)
        self.max_iter = max_iter
        self.tol = tol

    # -- private helpers ----------------------------------------------------

    def _get_distribution(self) -> InefficiencyDistribution:
        """Return the distribution object for the configured inefficiency type.

        Returns
        -------
        InefficiencyDistribution
            A frozen dataclass instance implementing the distribution protocol.
        """
        if self.inefficiency == "half-normal":
            return HalfNormal()
        if self.inefficiency == "truncated-normal":
            return TruncatedNormal(mu=self.mu_)
        if self.inefficiency == "exponential":
            return Exponential()
        msg = f"Unsupported inefficiency distribution: {self.inefficiency!r}"
        raise ValueError(msg)

    def _neg_log_likelihood(
        self, params: FloatArray, Z: FloatArray, y: FloatArray
    ) -> float:
        """Compute the negative log-likelihood for the current distribution.

        Parameters
        ----------
        params : FloatArray
            Packed parameter vector ``[beta, ln_sigma_v, ln_sigma_u]``, followed
            by ``mu / sigma_u`` for the truncated-normal distribution.
        Z : FloatArray
            Design matrix.
        y : FloatArray
            Observed output.

        Returns
        -------
        float
            Negative log-likelihood (for minimisation).
        """
        if self.inefficiency == "half-normal":
            return _nll_half_normal(params, Z, y, self.cost)
        if self.inefficiency == "truncated-normal":
            _, sigma_u = _unpack_sigmas(params, Z.shape[1])
            mu = float(params[-1]) * sigma_u
            return _nll_truncated_normal(params, Z, y, self.cost, mu=mu)
        if self.inefficiency == "exponential":
            return _nll_exponential(params, Z, y, self.cost)

        msg = f"Unsupported inefficiency: {self.inefficiency!r}"  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    def _init_params(self, residuals: FloatArray, k: int) -> list[FloatArray]:
        """Return the starting points, from least squares and the skewness.

        Parameters
        ----------
        residuals : FloatArray
            Least squares residuals with a standard deviation of 1.
        k : int
            Number of coefficients.

        Returns
        -------
        list[FloatArray]
            Each point has ``k`` zeros (the least squares solution), followed by
            ``ln_sigma_v``, ``ln_sigma_u`` and, for the truncated-normal
            distribution, ``mu / sigma_u``.
        """
        # The skewness of the residuals splits their variance into both parts.
        # Inefficiency makes it negative for production and positive for cost.
        skewness = float(skew(residuals)) * (1.0 if self.cost else -1.0)
        c = np.sqrt(2.0 / np.pi) * (4.0 / np.pi - 1.0)
        variance_ratio = 1.0 - 2.0 / np.pi  # of a half-normal variable to sigma_u^2
        noise_share = 0.5
        if skewness > 0.0:  # False for nan, from constant residuals
            moments = 1.0 - variance_ratio * float(np.cbrt(skewness / c)) ** 2
            noise_share = moments if moments > 0.0 else noise_share

        shares = [noise_share, _LOW_NOISE_SHARE]
        ratios: list[list[float]] = [[]]
        if self.inefficiency == "truncated-normal":
            # The likelihood can have several maxima in mu. A second share made
            # the efficiencies less accurate here.
            shares = [noise_share]
            ratios = [[ratio] for ratio in _MU_RATIO_STARTS]
        points = []
        for share in shares:
            sigma_v = max(float(np.sqrt(share)), _MIN_SIGMA)
            sigma_u = max(float(np.sqrt((1.0 - share) / variance_ratio)), _MIN_SIGMA)
            sigmas = [np.log(sigma_v), np.log(sigma_u)]
            points += [np.array([*np.zeros(k), *sigmas, *ratio]) for ratio in ratios]
        return points

    def _compute_epsilon(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Compute composed error residuals ``epsilon = y - Z @ beta``.

        Parameters
        ----------
        X : FloatArray
            Raw input matrix.
        y : FloatArray
            Observed output.

        Returns
        -------
        FloatArray
            Composed error. Production: ``v - u``.  Cost: ``v + u``.
        """
        Z = build_design_matrix(X, self.frontier)
        result: FloatArray = y - Z @ self.coef_
        return result

    def _optimise(
        self, params0: FloatArray, Z: FloatArray, y: FloatArray
    ) -> OptimizeResult:
        """Minimise the negative log-likelihood from one starting point."""
        bounds: list[tuple[float | None, float | None]] = [(None, None)] * len(params0)
        if self.inefficiency == "truncated-normal":
            bounds[-1] = (-MAX_MU_RATIO, MAX_MU_RATIO)

        # Primary optimiser: L-BFGS-B
        result = minimize(
            self._neg_log_likelihood,
            params0,
            args=(Z, y),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": self.tol},
        )

        # Fallback: Nelder-Mead when L-BFGS-B fails to converge
        if not result.success:
            result_nm = minimize(
                self._neg_log_likelihood,
                params0,
                args=(Z, y),
                method="Nelder-Mead",
                bounds=bounds,
                options={"maxiter": self.max_iter * 2, "xatol": self.tol},
            )
            if result_nm.fun < result.fun:
                result = result_nm
        return result

    def _estimate(self, Z: FloatArray, y: FloatArray) -> tuple[FloatArray, float]:
        """Maximise the likelihood on standardised data.

        The optimiser stops early if the parameters have very different scales.
        It therefore works on least squares residuals with a standard deviation
        of 1 and on orthogonal columns. This also handles collinear columns.

        Parameters
        ----------
        Z : FloatArray
            Design matrix.
        y : FloatArray
            Observed output.

        Returns
        -------
        tuple[FloatArray, float]
            Estimates in the original units, in the order of
            ``_neg_log_likelihood``, and the maximised log-likelihood.
        """
        n = len(y)
        Q, to_beta = orthogonal_basis(Z)
        k = Q.shape[1]
        origin = Q.T @ y / n
        residuals = y - Q @ origin
        scale = float(np.std(residuals))
        if scale <= np.finfo(float).eps * float(np.max(np.abs(y))):
            scale = 1.0  # y is an exact function of the inputs
        residuals = residuals / scale

        candidates = [
            self._optimise(start, Q, residuals)
            for start in self._init_params(residuals, k)
        ]
        result = min(candidates, key=lambda r: float(np.nan_to_num(r.fun, nan=np.inf)))

        params = result.x
        log_sigmas = np.clip(params[k : k + 2], -MAX_LOG_SIGMA, MAX_LOG_SIGMA)
        beta = to_beta @ (origin + scale * params[:k])
        estimates = np.concatenate([beta, log_sigmas + np.log(scale), params[k + 2 :]])
        return estimates, -float(result.fun) - n * float(np.log(scale))

    def _n_params(self, n_coef: int) -> int:
        """Number of parameters: the coefficients, the scales and ``mu``."""
        return n_coef + (3 if self.inefficiency == "truncated-normal" else 2)

    def _inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """JLMS estimates of ``u`` for data that are already checked."""
        epsilon = self._compute_epsilon(X, y)
        dist = self._get_distribution()
        # epsilon = y - f.
        # Production: epsilon = v - u → pass epsilon directly to JLMS.
        # Cost: epsilon = v + u → negate so conditional_mean sees -(v+u)
        #   which mimics the production convention.
        if self.cost:
            return dist.conditional_mean(-epsilon, self.sigma_v_, self.sigma_u_)
        return dist.conditional_mean(epsilon, self.sigma_v_, self.sigma_u_)

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the parametric SFA model via maximum likelihood.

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
            For an unknown ``frontier``, or data that cannot be used.

        Warns
        -----
        UserWarning
            If there are not more observations than parameters.
        """
        check_frontier(self.frontier)
        X_val, y_val = self._validate_data(X, y)
        Z = build_design_matrix(X_val, self.frontier)
        n_obs = X_val.shape[0]
        warn_if_few_observations(n_obs, self._n_params(Z.shape[1]))

        params, self.log_likelihood_ = self._estimate(Z, y_val)
        k = Z.shape[1]
        self.coef_ = params[:k].copy()
        self.sigma_v_ = float(np.exp(params[k]))
        self.sigma_u_ = float(np.exp(params[k + 1]))
        if self.inefficiency == "truncated-normal":
            self.mu_ = float(params[k + 2]) * self.sigma_u_
        elif hasattr(self, "mu_"):
            del self.mu_  # from an earlier fit with another distribution
        self.n_features_in_ = X_val.shape[1]
        self.is_fitted_ = True
        self._n_obs = n_obs

        inputs = getattr(self, "feature_names_in_", None)
        if inputs is None:
            inputs = [f"x{j + 1}" for j in range(X_val.shape[1])]
        self.coef_names_ = coefficient_names(inputs, self.frontier)
        self._lr_statistic = 2.0 * (
            self.log_likelihood_ - normal_log_likelihood(Z, y_val)
        )
        self._covariance = coefficient_covariance(
            self._neg_log_likelihood,
            params,
            Z,
            y_val,
            cost=self.cost,
            lr_statistic=self._lr_statistic,
            max_mu_ratio=MAX_MU_RATIO,
        )
        self._mu_estimated = self.inefficiency == "truncated-normal"

        # Precompute mean efficiency for summary
        te = np.exp(-self._inefficiency(X_val, y_val))
        self._mean_efficiency = float(np.mean(te))

        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Predict frontier values for the given inputs.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        FloatArray
            Predicted frontier values ``Z @ coef_``.
        """
        Z = build_design_matrix(self._check_X(X), self.frontier)
        prediction: FloatArray = Z @ self.coef_
        return prediction

    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate technical efficiency for each observation.

        Uses the JLMS conditional expectation ``E[u | epsilon]`` to compute
        ``TE = exp(-u_hat)``.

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
        u_hat = self.get_inefficiency(X, y)
        return np.exp(-u_hat)

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate the one-sided inefficiency ``u_hat`` via JLMS.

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
        """Estimate the symmetric noise component ``v_hat``.

        For production: ``epsilon = v - u`` so ``v_hat = epsilon + u_hat``.
        For cost: ``epsilon = v + u`` so ``v_hat = epsilon - u_hat``.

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
        epsilon = self._compute_epsilon(X_arr, y_arr)
        u_hat = self._inefficiency(X_arr, y_arr)

        if self.cost:
            return epsilon - u_hat
        return epsilon + u_hat

    def coef_table(self, alpha: float = 0.05) -> pd.DataFrame:
        """Return the frontier coefficients with standard errors and tests.

        The standard errors come from the observed information matrix at the
        maximum of the likelihood, over all parameters. If the model found no
        inefficiency, they are those of least squares. They are ``nan`` where
        this theory does not apply, for example when the noise vanishes. A
        warning names the reason in both cases.

        Parameters
        ----------
        alpha : float
            The confidence limits have the level ``1 - alpha``.

        Returns
        -------
        pd.DataFrame
            One row per coefficient, with the columns ``estimate``,
            ``std_error``, ``z``, ``p_value``, ``ci_lower`` and ``ci_upper``.
        """
        self._check_fitted()
        table = coefficient_table(
            self.coef_names_, self.coef_, self._covariance.matrix, alpha
        )
        if self._covariance.warning is not None:
            msg = f"Standard errors: {self._covariance.warning}."
            warnings.warn(msg, UserWarning, stacklevel=2)
        return table

    def inefficiency_test(self) -> InefficiencyTest:
        """Test whether the data show inefficiency at all.

        Likelihood ratio test of ``sigma_u = 0``. This value is on the boundary
        of the parameter space, so the p value uses a 50:50 mixture of
        chi-squared distributions with 0 and 1 degrees of freedom
        (Coelli, 1995).

        Returns
        -------
        InefficiencyTest
            Test statistic and p value. A small p value means that the data
            show inefficiency. Both are ``nan``, with a warning, if the
            optimiser did not reach the maximum of the likelihood, or if
            ``sigma_v_`` is almost zero. The latter also happens in small
            samples without inefficiency, so it is no evidence for it.

        Raises
        ------
        NotImplementedError
            For the truncated-normal distribution, where ``mu`` is not
            identified without inefficiency.
        """
        self._check_fitted()
        if self._mu_estimated:
            msg = (
                "The test is not available for inefficiency='truncated-normal', "
                "because mu is not identified without inefficiency."
            )
            raise NotImplementedError(msg)
        if not self._covariance.regular:
            msg = f"Test for inefficiency: {self._covariance.warning}."
            warnings.warn(msg, UserWarning, stacklevel=2)
            return InefficiencyTest(float("nan"), float("nan"))
        return likelihood_ratio_test(self._lr_statistic)

    def log_likelihood(self) -> float:
        """Return the maximised log-likelihood of the fitted model.

        Returns
        -------
        float
            Log-likelihood value.
        """
        self._check_fitted()
        return self.log_likelihood_

    def summary(self) -> SFASummary:
        """Return a summary of the fitted model.

        Returns
        -------
        SFASummary
            Frozen dataclass with model diagnostics including AIC, BIC,
            sigma estimates, and mean efficiency.
        """
        self._check_fitted()

        n_params = self._n_params(len(self.coef_))
        n_obs = self._n_obs
        ll = self.log_likelihood_

        aic_val = -2.0 * ll + 2.0 * n_params
        bic_val = -2.0 * ll + n_params * float(np.log(n_obs))

        return SFASummary(
            n_obs=n_obs,
            n_params=n_params,
            log_likelihood=ll,
            aic=aic_val,
            bic=bic_val,
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type=self.frontier,
            inefficiency_dist=self.inefficiency,
        )
