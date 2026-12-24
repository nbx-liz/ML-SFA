"""Inefficiency distribution implementations for SFA models.

Provides HalfNormal, TruncatedNormal, and Exponential distributions
with JLMS (Jondrow et al., 1982) conditional moment formulas for
estimating technical inefficiency from composed error residuals.

Numerical stability is ensured via ``scipy.special.log_ndtr``,
``scipy.special.erfcx`` and a tail series for extreme values.
"""

from __future__ import annotations

import dataclasses
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.special import erfcx, log_ndtr
from scipy.stats import norm

from ml_sfa._types import FloatArray

__all__ = [
    "Exponential",
    "HalfNormal",
    "InefficiencyDistribution",
    "TruncatedNormal",
]

# Constants
_LOG_2 = np.log(2.0)
_LOG_2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class InefficiencyDistribution(Protocol):
    """Protocol for one-sided inefficiency distributions.

    All methods accept and return numpy arrays.  Implementations must
    be stateless with respect to the sigma parameters (passed per-call)
    so that the same instance can be reused across fits.
    """

    def log_pdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """Log probability density for *u >= 0*.

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter of the distribution.

        Returns:
            Element-wise log-density values.
        """
        ...

    def cdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """Cumulative distribution function for *u >= 0*.

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter of the distribution.

        Returns:
            Element-wise CDF values.
        """
        ...

    def conditional_mean(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS conditional expectation E[u | epsilon].

        Args:
            epsilon: Composed error residuals (y - frontier).
            sigma_v: Noise standard deviation.
            sigma_u: Inefficiency scale parameter.

        Returns:
            Non-negative conditional mean estimates.
        """
        ...

    def conditional_mode(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS conditional mode of u | epsilon.

        Args:
            epsilon: Composed error residuals (y - frontier).
            sigma_v: Noise standard deviation.
            sigma_u: Inefficiency scale parameter.

        Returns:
            Non-negative conditional mode estimates.
        """
        ...


# Bound on mu / sigma_u, beyond which mu is not identified in practice.
MAX_MU_RATIO = 10.0
# Bound on |log(sigma)|, which keeps squares and ratios of scales finite.
MAX_LOG_SIGMA = 20.0

# ---------------------------------------------------------------------------
# Helper: mean of a normal distribution truncated at zero
# ---------------------------------------------------------------------------

# Below this ratio, m + s * phi / Phi loses all digits to cancellation.
_TAIL_RATIO = -100.0


def _truncated_mean(location: FloatArray, scale: float) -> FloatArray:
    """Mean of ``N(location, scale^2)`` truncated to positive values.

    Equals ``scale * (r + phi(r) / Phi(r))`` with ``r = location / scale``. The
    ratio is computed from ``erfcx`` and, in the far left tail, the sum from its
    asymptotic series ``1/t - 2/t^3 + 10/t^5`` with ``t = -r``.

    Args:
        location: Mean before truncation.
        scale: Standard deviation before truncation (> 0).

    Returns:
        Positive mean values.
    """
    r = np.asarray(location, dtype=np.float64) / scale
    near = np.maximum(r, _TAIL_RATIO)
    body = near + np.sqrt(2.0 / np.pi) / erfcx(-near / np.sqrt(2.0))
    t = -np.minimum(r, _TAIL_RATIO)
    tail = (1.0 - 2.0 / t**2 + 10.0 / t**4) / t
    result: FloatArray = scale * np.where(r > _TAIL_RATIO, body, tail)
    return result


# ---------------------------------------------------------------------------
# HalfNormal
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class HalfNormal:
    """Half-normal inefficiency distribution.

    The density for u >= 0 is:
        f(u) = (2 / sigma_u) * phi(u / sigma_u)

    where phi is the standard normal PDF.
    """

    def log_pdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """Log-density of half-normal distribution.

        ``log f(u) = -(u^2)/(2*sigma_u^2) - ln(sigma_u) + ln(2) - 0.5*ln(2*pi)``

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise log-density values.
        """
        z = u / sigma_u
        return -(z * z) / 2.0 - np.log(sigma_u) + _LOG_2 - 0.5 * _LOG_2PI  # type: ignore[no-any-return]

    def cdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """CDF of half-normal: ``2*Phi(u/sigma_u) - 1`` for u >= 0.

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise CDF values.
        """
        return 2.0 * norm.cdf(u / sigma_u) - 1.0  # type: ignore[no-any-return]

    def conditional_mean(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS E[u | epsilon] for half-normal inefficiency.

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mean array.
        """
        sigma_sq = sigma_v**2 + sigma_u**2
        mu_star = -epsilon * (sigma_u**2 / sigma_sq)
        sigma_star = sigma_u * (sigma_v / np.sqrt(sigma_sq))
        return _truncated_mean(mu_star, sigma_star)

    def conditional_mode(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS conditional mode: ``max(0, mu_star)``.

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mode array.
        """
        sigma_sq = sigma_v**2 + sigma_u**2
        mu_star = -epsilon * (sigma_u**2 / sigma_sq)
        return np.maximum(0.0, mu_star)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# TruncatedNormal
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class TruncatedNormal:
    """Truncated-normal inefficiency distribution (truncated at 0 from below).

    When ``mu=0`` this reduces to the half-normal distribution.

    The density for u >= 0 is:
        f(u) = phi((u - mu) / sigma_u) / (sigma_u * Phi(mu / sigma_u))

    Args:
        mu: Location parameter of the pre-truncation normal.
    """

    mu: float = 0.0

    def log_pdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """Log-density of truncated normal.

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise log-density values.
        """
        z = (u - self.mu) / sigma_u
        # log phi(z) - log sigma_u - log Phi(mu/sigma_u)
        log_phi_z = -0.5 * (z * z + _LOG_2PI)
        log_norm = log_ndtr(self.mu / sigma_u)
        return log_phi_z - np.log(sigma_u) - log_norm  # type: ignore[no-any-return]

    def cdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """CDF of truncated normal for u >= 0.

        ``F(u) = [Phi((u - mu)/sigma_u) - Phi(-mu/sigma_u)] / Phi(mu/sigma_u)``

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise CDF values.
        """
        Phi_upper = norm.cdf((u - self.mu) / sigma_u)
        Phi_lower = norm.cdf(-self.mu / sigma_u)
        Phi_norm = norm.cdf(self.mu / sigma_u)
        return (Phi_upper - Phi_lower) / Phi_norm  # type: ignore[no-any-return]

    def conditional_mean(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS E[u | epsilon] for truncated-normal inefficiency.

        Generalized formula:
            mu_star = (-epsilon * sigma_u^2 + mu * sigma_v^2) / sigma^2
            sigma_star^2 = sigma_u^2 * sigma_v^2 / sigma^2

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mean array.
        """
        sigma_sq = sigma_v**2 + sigma_u**2
        mu_star = (-epsilon * sigma_u**2 + self.mu * sigma_v**2) / sigma_sq
        sigma_star = sigma_u * (sigma_v / np.sqrt(sigma_sq))
        return _truncated_mean(mu_star, sigma_star)

    def conditional_mode(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS conditional mode: ``max(0, mu_star)``.

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mode array.
        """
        sigma_sq = sigma_v**2 + sigma_u**2
        mu_star = (-epsilon * sigma_u**2 + self.mu * sigma_v**2) / sigma_sq
        return np.maximum(0.0, mu_star)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Exponential
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class Exponential:
    """Exponential inefficiency distribution.

    The density for u >= 0 is:
        f(u) = (1 / sigma_u) * exp(-u / sigma_u)
    """

    def log_pdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """Log-density of exponential distribution.

        ``log f(u) = -ln(sigma_u) - u / sigma_u``

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise log-density values.
        """
        return -np.log(sigma_u) - u / sigma_u  # type: ignore[no-any-return]

    def cdf(self, u: FloatArray, sigma_u: float) -> FloatArray:
        """CDF of exponential distribution for u >= 0.

        ``F(u) = 1 - exp(-u / sigma_u)``

        Args:
            u: Non-negative inefficiency values.
            sigma_u: Scale parameter (> 0).

        Returns:
            Element-wise CDF values.
        """
        return 1.0 - np.exp(-u / sigma_u)  # type: ignore[no-any-return]

    def conditional_mean(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS E[u | epsilon] for exponential inefficiency.

        ``mu_star = -epsilon - sigma_v^2 / sigma_u``
        ``E[u|e] = mu_star + sigma_v * phi(mu_star/sigma_v) / Phi(mu_star/sigma_v)``

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mean array.
        """
        mu_star = -epsilon - sigma_v**2 / sigma_u
        return _truncated_mean(mu_star, sigma_v)

    def conditional_mode(
        self,
        epsilon: FloatArray,
        sigma_v: float,
        sigma_u: float,
    ) -> FloatArray:
        """JLMS conditional mode for exponential: ``max(0, mu_star)``.

        Args:
            epsilon: Composed error residuals.
            sigma_v: Noise standard deviation (> 0).
            sigma_u: Inefficiency scale parameter (> 0).

        Returns:
            Non-negative conditional mode array.
        """
        mu_star = -epsilon - sigma_v**2 / sigma_u
        return np.maximum(0.0, mu_star)  # type: ignore[no-any-return]
