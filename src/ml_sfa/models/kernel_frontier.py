"""Local polynomial Stochastic Frontier Analysis estimator.

Implements ``KernelSFA``, a nonparametric local polynomial SFA estimator
based on Fan, Li & Weersink (1996) and Kumbhakar et al. (2007).  For each
observation, a kernel-weighted SFA MLE is solved using nearby observations.
"""

from __future__ import annotations

from numbers import Real
from typing import Self

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

from ml_sfa._types import FloatArray, InefficiencyType
from ml_sfa.models.base import BaseSFAEstimator, SFASummary, same_inputs
from ml_sfa.utils.distributions import HalfNormal

__all__ = ["KernelSFA"]

_LOG_2_OVER_PI = float(np.log(2.0 / np.pi))
_MIN_SIGMA = 1e-8
_MAX_EXP_ARG = 20.0
# Multiples of Scott's rule that bandwidth="auto" compares. The rule is meant for
# densities; a local likelihood with two variances often needs more observations.
_AUTO_FACTORS = (1.0, 1.5, 2.0, 3.0, 4.5)


def _gaussian_kernel(u: FloatArray) -> FloatArray:
    """Evaluate the standard Gaussian kernel (product form)."""
    p = u.shape[1]
    norm = (2.0 * np.pi) ** (p / 2.0)
    result: FloatArray = np.exp(-0.5 * np.sum(u**2, axis=1)) / norm
    return result


def _scott_bandwidth(X: FloatArray) -> FloatArray:
    """Scott's rule bandwidth: ``h_j = n^{-1/(p+4)} * std(X_j)``."""
    n, p = X.shape
    stds = np.maximum(np.std(X, axis=0), _MIN_SIGMA)
    bw: FloatArray = n ** (-1.0 / (p + 4)) * stds
    return bw


def _leave_one_out_errors(ln_x: FloatArray, y: FloatArray, h: FloatArray) -> FloatArray:
    """Squared leave-one-out errors of a local linear regression."""
    n, p = ln_x.shape
    errors = np.empty(n)
    for i in range(n):
        Z = np.column_stack([np.ones(n), ln_x - ln_x[i]])
        ZtW = (Z * np.exp(-0.5 * np.sum((Z[:, 1:] / h) ** 2, axis=1))[:, None]).T
        smoother = np.linalg.solve(ZtW @ Z + 1e-6 * np.eye(p + 1), ZtW)[0]
        leverage = min(float(smoother[i]), 1.0 - 1e-6)
        errors[i] = ((y[i] - smoother @ y) / (1.0 - leverage)) ** 2
    return errors


def _auto_bandwidth(ln_x: FloatArray, y: FloatArray) -> FloatArray:
    """Widest bandwidth that is not clearly worse than the best one.

    "Clearly" means by more than two standard errors of the difference between the
    leave-one-out errors. The minimum itself is often too narrow to separate noise
    and inefficiency (issue #38).
    """
    candidates = [factor * _scott_bandwidth(ln_x) for factor in _AUTO_FACTORS]
    errors = np.array([_leave_one_out_errors(ln_x, y, h) for h in candidates])
    excess = errors - errors[np.argmin(errors.mean(axis=1))]
    standard_errors = excess.std(axis=1) / np.sqrt(len(y))
    good = np.flatnonzero(excess.mean(axis=1) <= 2.0 * standard_errors)
    return candidates[int(good[-1])]


def _nll_half_normal_weighted(
    params: FloatArray,
    Z: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    cost: bool,
) -> float:
    """Kernel-weighted negative log-likelihood for half-normal SFA."""
    k = Z.shape[1]
    beta = params[:k]
    sv_raw = np.clip(params[k], -_MAX_EXP_ARG, _MAX_EXP_ARG)
    su_raw = np.clip(params[k + 1], -_MAX_EXP_ARG, _MAX_EXP_ARG)
    sv = max(float(np.exp(sv_raw)), _MIN_SIGMA)
    su = max(float(np.exp(su_raw)), _MIN_SIGMA)

    sigma_sq = sv**2 + su**2
    sigma = np.sqrt(sigma_sq)
    lam = su / sv
    epsilon = y - Z @ beta
    phi_sign = 1.0 if cost else -1.0

    ll_i = (
        -np.log(sigma)
        + log_ndtr(phi_sign * epsilon * lam / sigma)
        - epsilon**2 / (2.0 * sigma_sq)
        + 0.5 * _LOG_2_OVER_PI
    )
    return -float(np.sum(weights * ll_i))


def _is_text(value: object, expected: str) -> bool:
    """Compare with a string; arrays would compare element by element."""
    return isinstance(value, str) and value == expected


def _is_positive_finite(value: object) -> bool:
    """Whether *value* is a real number that is a valid positive float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        number = float(value)
    except OverflowError:  # integers beyond the range of float
        return False
    return 0.0 < number < float("inf")


class KernelSFA(BaseSFAEstimator):
    """Local polynomial SFA estimator with kernel-weighted MLE.

    For each observation, solves a kernel-weighted SFA maximum likelihood
    problem using nearby observations, producing observation-specific
    frontier predictions and variance parameters. The model uses the logarithms
    of the inputs, so it is a local Cobb-Douglas frontier, and the units of the
    inputs do not matter.

    Parameters
    ----------
    inefficiency : InefficiencyType
        Inefficiency distribution (only ``"half-normal"`` supported).
    cost : bool
        If ``True``, estimate a cost frontier.
    bandwidth : float or str
        Kernel bandwidth for ``ln X``. ``"auto"`` compares 1 to 4.5 times Scott's
        rule by leave-one-out prediction of ``y``, and takes the widest one that
        is not clearly worse than the best. ``"scott"`` is the rule itself, which
        is too narrow for smooth frontiers. A positive number is used for every
        input, in units of ``ln X``. ``bandwidth_`` holds the values used.
    kernel : str
        Kernel function (only ``"gaussian"`` supported).
    seed : int or None
        Random seed for reproducibility.

    Notes
    -----
    ``fit`` raises ``ValueError`` for unsupported parameter values.
    ``log_likelihood`` is the sum of the local kernel-weighted likelihoods. It is
    not the likelihood of a model, so ``summary`` reports ``nan`` for AIC and BIC.

    If the frontier bends strongly, ``bandwidth="auto"`` can be too wide when a
    single firm is far larger than all others. Compare with ``"scott"`` then.
    """

    _FRONTIER_TYPE = "kernel"

    def __init__(
        self,
        inefficiency: InefficiencyType = "half-normal",
        *,
        cost: bool = False,
        bandwidth: float | str = "auto",
        kernel: str = "gaussian",
        seed: int | None = None,
    ) -> None:
        super().__init__(frontier="cobb-douglas", inefficiency=inefficiency, cost=cost)
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.seed = seed

    def _check_params(self) -> None:
        """Raise ``ValueError`` for parameter values that are not supported."""
        if not _is_text(self.inefficiency, "half-normal"):
            msg = (
                f"KernelSFA does not support inefficiency={self.inefficiency!r}. "
                "Only 'half-normal' is supported."
            )
            raise ValueError(msg)
        if not _is_text(self.kernel, "gaussian"):
            msg = (
                f"KernelSFA does not support kernel={self.kernel!r}. "
                "Only 'gaussian' is supported."
            )
            raise ValueError(msg)
        named = any(_is_text(self.bandwidth, name) for name in ("auto", "scott"))
        if not named and not _is_positive_finite(self.bandwidth):
            msg = (
                "bandwidth must be 'auto', 'scott' or a positive finite number, "
                f"got {self.bandwidth!r}."
            )
            raise ValueError(msg)

    def _compute_bandwidth(self, ln_x: FloatArray, y: FloatArray) -> FloatArray:
        """Return bandwidth vector from the configured strategy."""
        if isinstance(self.bandwidth, str):
            if self.bandwidth == "auto":
                return _auto_bandwidth(ln_x, y)
            return _scott_bandwidth(ln_x)
        return np.full(ln_x.shape[1], float(self.bandwidth))

    def _fit_local(
        self,
        X: FloatArray,
        y: FloatArray,
        idx: int,
        h: FloatArray,
        rng: np.random.Generator,
    ) -> tuple[float, float, float, float]:
        """Solve a single local kernel-weighted SFA MLE.

        Returns ``(frontier_hat, sigma_v, sigma_u, local_ll)``.
        """
        x_i = X[idx]
        weights = _gaussian_kernel((X - x_i) / h)
        weights = weights / (np.sum(weights) + _MIN_SIGMA)

        n_obs = X.shape[0]
        ones = np.ones((n_obs, 1), dtype=X.dtype)
        Z = np.hstack([ones, X - x_i])
        k = Z.shape[1]

        # Weighted OLS initialisation (element-wise for O(nk) memory)
        ZtW = (Z * weights[:, None]).T
        try:
            beta_init = np.linalg.solve(ZtW @ Z + 1e-6 * np.eye(k), ZtW @ y)
        except np.linalg.LinAlgError:
            beta_init = np.zeros(k)
            beta_init[0] = y[idx]

        var_e = max(float(np.average((y - Z @ beta_init) ** 2, weights=weights)), 1e-6)
        log_s = np.log(max(np.sqrt(var_e / 2.0), _MIN_SIGMA))
        params0 = np.concatenate([beta_init, [log_s, log_s]])
        params0 += rng.normal(0, 0.01, size=params0.shape)

        result = minimize(
            _nll_half_normal_weighted,
            params0,
            args=(Z, y, weights, self.cost),
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-6},
        )
        # A failed line search can end at a worse point than the start.
        if not result.success:
            result_nm = minimize(
                _nll_half_normal_weighted,
                params0,
                args=(Z, y, weights, self.cost),
                method="Nelder-Mead",
                options={"maxiter": 2000, "xatol": 1e-6},
            )
            if result_nm.fun < result.fun:
                result = result_nm

        sv_r = np.clip(result.x[k], -_MAX_EXP_ARG, _MAX_EXP_ARG)
        su_r = np.clip(result.x[k + 1], -_MAX_EXP_ARG, _MAX_EXP_ARG)
        sv = max(float(np.exp(sv_r)), _MIN_SIGMA)
        su = max(float(np.exp(su_r)), _MIN_SIGMA)
        return float(result.x[0]), sv, su, -float(result.fun)

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the local polynomial SFA model.

        Parameters
        ----------
        X : FloatArray
            Input matrix ``(n_samples, n_features)`` with positive values.
        y : FloatArray
            Logarithm of the output, or of the cost with ``cost=True``,
            ``(n_samples,)``.

        Returns
        -------
        Self
            The fitted estimator.
        """
        self._check_params()
        X_val, y_val = self._validate_data(X, y)
        n, p = X_val.shape
        if np.any(X_val <= 0.0):
            msg = "All values in X must be strictly positive (KernelSFA uses ln X)."
            raise ValueError(msg)
        ln_x = np.log(X_val)
        h = self._compute_bandwidth(ln_x, y_val)
        rng = np.random.default_rng(self.seed)

        frontier_hat = np.empty(n)
        sigma_v_local = np.empty(n)
        sigma_u_local = np.empty(n)
        local_ll = np.empty(n)

        for i in range(n):
            f_hat, sv, su, ll_i = self._fit_local(ln_x, y_val, i, h, rng)
            frontier_hat[i] = f_hat
            sigma_v_local[i] = sv
            sigma_u_local[i] = su
            local_ll[i] = ll_i

        self._X_fit = X_val.copy()
        self._y_fit = y_val.copy()
        self._frontier_hat = frontier_hat
        self._sigma_v_local = sigma_v_local
        self._sigma_u_local = sigma_u_local
        self._local_ll = local_ll

        self.sigma_v_ = float(np.median(sigma_v_local))
        self.sigma_u_ = float(np.median(sigma_u_local))
        self.log_likelihood_ = float(np.sum(local_ll))
        self.n_features_in_ = p
        self.is_fitted_ = True
        self._n_obs = n
        self.bandwidth_ = h

        te = np.exp(-self._inefficiency(X_val, y_val))
        self._mean_efficiency = float(np.mean(te))
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Return frontier predictions (in-sample only).

        Raises ``NotImplementedError`` for out-of-sample data.
        """
        return self._predict(self._check_X(X))

    def _predict(self, X: FloatArray) -> FloatArray:
        """``predict`` for inputs that are already checked."""
        if not same_inputs(X, self._X_fit):
            msg = (
                "KernelSFA does not support out-of-sample prediction. "
                "Pass the same X used during fit()."
            )
            raise NotImplementedError(msg)
        return self._frontier_hat.copy()

    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate technical efficiency ``exp(-u_hat)`` via JLMS."""
        u_hat = self.get_inefficiency(X, y)
        return np.exp(-u_hat)

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate inefficiency via JLMS with per-observation sigmas."""
        return self._inefficiency(*self._check_X_y(X, y))

    def _inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """JLMS estimates of ``u`` for data that are already checked."""
        epsilon = y - self._predict(X)

        dist = HalfNormal()
        n = len(epsilon)
        u_hat = np.empty(n)
        for i in range(n):
            eps_i = np.array([epsilon[i]])
            sv_i, su_i = self._sigma_v_local[i], self._sigma_u_local[i]
            if self.cost:
                u_hat[i] = dist.conditional_mean(-eps_i, sv_i, su_i)[0]
            else:
                u_hat[i] = dist.conditional_mean(eps_i, sv_i, su_i)[0]
        return u_hat

    def get_noise(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate noise component v."""
        X_arr, y_arr = self._check_X_y(X, y)
        epsilon = y_arr - self._predict(X_arr)
        u_hat = self._inefficiency(X_arr, y_arr)
        if self.cost:
            return epsilon - u_hat
        return epsilon + u_hat

    def log_likelihood(self) -> float:
        """Return the sum of local log-likelihoods."""
        self._check_fitted()
        return self.log_likelihood_

    def summary(self) -> SFASummary:
        """Return a summary of the fitted kernel SFA model."""
        self._check_fitted()
        p = self.n_features_in_
        # Effective DoF: n local fits × (p+3) params each.
        n_params_per_obs = p + 1 + 2
        n_params = self._n_obs * n_params_per_obs
        n_obs = self._n_obs
        ll = self.log_likelihood_
        return SFASummary(
            n_obs=n_obs,
            n_params=n_params,
            log_likelihood=ll,
            aic=float("nan"),
            bic=float("nan"),
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type=self._FRONTIER_TYPE,
            inefficiency_dist=self.inefficiency,
        )
