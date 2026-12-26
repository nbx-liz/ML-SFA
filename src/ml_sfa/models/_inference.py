"""Standard errors and the test for inefficiency of the parametric model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, skew

from ml_sfa._types import FloatArray, FrontierType

__all__ = [
    "Covariance",
    "InefficiencyTest",
    "coefficient_covariance",
    "coefficient_names",
    "coefficient_table",
    "likelihood_ratio_test",
    "normal_log_likelihood",
    "orthogonal_basis",
]

# Without inefficiency in the data, the optimiser stops at a small sigma_u whose
# likelihood ratio statistic is below 2e-4 in simulations. Fits that found some
# inefficiency are above 1e-3.
MIN_LR_STATISTIC = 1e-3
# Least squares is a special case of the model, so a fit that is clearly worse
# has not reached the maximum. The loss from the tolerance of the optimiser grows
# with the number of observations.
_MIN_CONVERGED_LR = -0.1
_MIN_CONVERGED_LR_PER_OBS = -1e-6
# sigma_u = 0 is a maximum only if the least squares residuals are not skewed
# towards inefficiency (Waldman, 1982). The limit applies to n * skewness^2 / 6,
# which was below 0.02 in simulated fits that ended there correctly.
_MAX_SKEWNESS_STATISTIC = 0.1
# Above this sigma_u / sigma_v, the likelihood hardly depends on sigma_v.
_MAX_SIGMA_RATIO = 1e3
# Largest accepted distance from the maximum, in standard errors.
_MAX_DISTANCE = 0.5
# Smallest accepted eigenvalue of the information matrix, relative to the
# largest. Smaller ones are within the error of the finite differences.
_MIN_EIGENVALUE = 1e-6
# Step of the finite differences, in units of sigma_v or of a log scale.
_STEP = 1e-3


@dataclass(frozen=True, slots=True)
class InefficiencyTest:
    """Result of the likelihood ratio test of "no inefficiency".

    Attributes
    ----------
    statistic : float
        Twice the gain in log-likelihood over the model without inefficiency.
    p_value : float
        P value from the 50:50 mixture of chi-squared distributions with 0 and
        1 degrees of freedom.
    """

    statistic: float
    p_value: float


@dataclass(frozen=True, slots=True)
class Covariance:
    """Covariance of the frontier coefficients.

    Attributes
    ----------
    matrix : FloatArray
        Covariance matrix, ``nan`` if unknown.
    warning : str or None
        What a user of the standard errors must know.
    regular : bool
        ``False`` if the likelihood ratio test is not valid either.
    """

    matrix: FloatArray
    warning: str | None = None
    regular: bool = True


def coefficient_names(inputs: Sequence[str], frontier: FrontierType) -> list[str]:
    """Return the names of the columns made by ``build_design_matrix``."""
    logs = [f"ln_{name}" for name in inputs]
    if frontier == "cobb-douglas":
        return ["const", *logs]
    squares = [f"0.5*{name}^2" for name in logs]
    products = [f"{a}*{b}" for j, a in enumerate(logs) for b in logs[j + 1 :]]
    return ["const", *logs, *squares, *products]


def orthogonal_basis(Z: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return orthogonal columns ``Q`` that span the same space as ``Z``.

    ``Q.T @ Q`` is ``n`` times the identity matrix. The second matrix turns
    coefficients of ``Q`` into those of ``Z``. Collinear columns of ``Z`` only
    reduce the number of columns of ``Q``.
    """
    n, k = Z.shape
    U, singular, Vt = np.linalg.svd(Z, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(n, k) * np.finfo(float).eps))
    root_n = np.sqrt(n)
    return U[:, :rank] * root_n, Vt[:rank].T * (root_n / singular[:rank])


def normal_log_likelihood(Z: FloatArray, y: FloatArray) -> float:
    """Return the maximised log-likelihood of the model without inefficiency."""
    residuals = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    with np.errstate(divide="ignore"):
        log_variance = np.log(np.mean(residuals**2))
    return float(-0.5 * len(y) * (np.log(2.0 * np.pi) + log_variance + 1.0))


def _derivatives(
    f: Callable[[FloatArray], float], point: FloatArray, steps: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return gradient and Hessian by central differences, per unit of ``steps``."""
    k = len(point)
    shifts = np.diag(steps)
    gradient = np.array([(f(point + e) - f(point - e)) / 2.0 for e in shifts])
    hessian = np.empty((k, k))
    for i in range(k):
        for j in range(i + 1):
            a, b = shifts[i], shifts[j]
            hessian[i, j] = hessian[j, i] = (
                f(point + a + b)
                - f(point + a - b)
                - f(point - a + b)
                + f(point - a - b)
            ) / 4.0
    return gradient, hessian


def coefficient_covariance(
    nll: Callable[[FloatArray, FloatArray, FloatArray], float],
    params: FloatArray,
    Z: FloatArray,
    y: FloatArray,
    *,
    cost: bool,
    lr_statistic: float,
    max_mu_ratio: float,
) -> Covariance:
    """Return the covariance of the coefficients from the observed information.

    Parameters
    ----------
    nll : Callable[[FloatArray, FloatArray, FloatArray], float]
        Negative log-likelihood as a function of the parameters, the design
        matrix and the output.
    params : FloatArray
        Estimates ``[beta, ln_sigma_v, ln_sigma_u]``, followed by
        ``mu / sigma_u`` for the truncated-normal distribution.
    Z : FloatArray
        Design matrix.
    y : FloatArray
        Observed output.
    cost : bool
        ``True`` for a cost frontier.
    lr_statistic : float
        Likelihood ratio statistic against the model without inefficiency.
    max_mu_ratio : float
        Bound of ``mu / sigma_u`` in the optimisation.

    Returns
    -------
    Covariance
        The covariance matrix. It is ``nan`` when the information matrix does
        not describe the uncertainty, and that of least squares when the model
        found no inefficiency.
    """
    n, k = Z.shape
    unknown = np.full((k, k), np.nan)
    not_at_maximum = Covariance(
        unknown,
        "the estimates are not at a clear maximum of the likelihood. A larger "
        "max_iter may help",
        regular=False,
    )
    if not lr_statistic > _MIN_CONVERGED_LR + _MIN_CONVERGED_LR_PER_OBS * n:
        return not_at_maximum

    # Work with orthogonal columns: correlated translog terms would otherwise
    # make the finite differences inaccurate. Collinear inputs only reduce the
    # number of columns, so the checks of the fit apply to them as well.
    Q, to_beta = orthogonal_basis(Z)
    rank = Q.shape[1]
    collinear = Covariance(
        unknown, "the inputs are collinear, so the coefficients are not unique"
    )

    if lr_statistic < MIN_LR_STATISTIC:
        residuals = y - Q @ (Q.T @ y / n)
        skewness = float(skew(residuals)) * (1.0 if cost else -1.0)
        if skewness > 0.0 and n * skewness**2 / 6.0 > _MAX_SKEWNESS_STATISTIC:
            return not_at_maximum
        if rank < k:
            return collinear
        variance = float(np.mean(residuals**2))
        return Covariance(
            variance / n * to_beta @ to_beta.T,
            "the model found no inefficiency; the standard errors are those of "
            "least squares",
        )
    if params[k + 1] - params[k] > np.log(_MAX_SIGMA_RATIO):
        return Covariance(
            unknown,
            "sigma_v is almost zero, so the usual theory does not apply",
            regular=False,
        )
    if len(params) > k + 2 and abs(params[k + 2]) > 0.999 * max_mu_ratio:
        return Covariance(
            unknown, "mu / sigma_u is at its limit, so mu is not identified"
        )

    # Measure y in units of sigma_v. The likelihood limits the log scales, so with y
    # in extreme units it would be evaluated at another point than the estimates.
    sigma_v = float(np.exp(params[k]))
    point = np.append(Q.T @ (Z @ params[:k]) / n / sigma_v, params[k:])
    point[rank : rank + 2] -= params[k]
    y_scaled = y / sigma_v
    gradient, hessian = _derivatives(
        lambda p: nll(p, Q, y_scaled), point, np.full(len(point), _STEP)
    )
    gradient, hessian = gradient / _STEP, hessian / _STEP**2

    if not np.all(np.isfinite(hessian)):
        return not_at_maximum
    eigenvalues = np.linalg.eigvalsh(hessian)
    if eigenvalues[0] <= _MIN_EIGENVALUE * eigenvalues[-1]:
        return not_at_maximum
    inverse = np.linalg.inv(hessian)
    if np.sqrt(gradient @ inverse @ gradient) > _MAX_DISTANCE:
        return not_at_maximum
    if rank < k:
        return collinear
    return Covariance(sigma_v**2 * to_beta @ inverse[:rank, :rank] @ to_beta.T)


def coefficient_table(
    names: Sequence[str], coef: FloatArray, covariance: FloatArray, alpha: float
) -> pd.DataFrame:
    """Return estimates, standard errors, z tests and confidence limits."""
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be between 0 and 1, got {alpha!r}."
        raise ValueError(msg)
    std_error = np.sqrt(np.diag(covariance))
    z = coef / std_error
    margin = float(norm.ppf(1.0 - alpha / 2.0)) * std_error
    return pd.DataFrame(
        {
            "estimate": coef,
            "std_error": std_error,
            "z": z,
            "p_value": 2.0 * norm.sf(np.abs(z)),
            "ci_lower": coef - margin,
            "ci_upper": coef + margin,
        },
        index=list(names),
    )


def likelihood_ratio_test(statistic: float) -> InefficiencyTest:
    """Return the test result for a likelihood ratio statistic."""
    if statistic < MIN_LR_STATISTIC:
        return InefficiencyTest(statistic=0.0, p_value=1.0)
    return InefficiencyTest(statistic, 0.5 * float(chi2.sf(statistic, df=1)))
