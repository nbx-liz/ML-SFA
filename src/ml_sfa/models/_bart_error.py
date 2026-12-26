"""Composite error of ``BARTFrontierSFA`` with the inefficiency integrated out.

All functions take the *shortfall* ``u - v`` of an observation: frontier minus
``y`` for production, and ``y`` minus frontier for cost. ``v`` is normal, and ``u``
is half-normal or exponential.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytensor.tensor as pt
from pymc.distributions.dist_math import normal_lcdf
from scipy.special import log_ndtr, ndtri_exp

from ml_sfa._types import FloatArray

__all__ = ["composite_error_logp", "draw_inefficiency", "mean_inefficiency"]

_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))
_LOG_2_OVER_PI = float(np.log(2.0 / np.pi))


def composite_error_logp(
    shortfall: Any, sigma_v: Any, sigma_u: Any, inefficiency: str
) -> Any:
    """Log density of ``u - v`` as a PyTensor expression."""
    if inefficiency == "exponential":
        return (
            -pt.log(sigma_u)
            - shortfall / sigma_u
            + 0.5 * (sigma_v / sigma_u) ** 2
            + normal_lcdf(0.0, 1.0, shortfall / sigma_v - sigma_v / sigma_u)
        )
    variance = sigma_v**2 + sigma_u**2
    skew = sigma_u / (sigma_v * pt.sqrt(variance))
    return (
        0.5 * _LOG_2_OVER_PI
        - 0.5 * pt.log(variance)
        - 0.5 * shortfall**2 / variance
        + normal_lcdf(0.0, 1.0, shortfall * skew)
    )


def mean_inefficiency(sigma_u: Any, inefficiency: str) -> Any:
    """Mean of the inefficiency distribution."""
    return sigma_u if inefficiency == "exponential" else _SQRT_2_OVER_PI * sigma_u


def draw_inefficiency(
    shortfall: FloatArray,
    sigma_v: FloatArray,
    sigma_u: FloatArray,
    inefficiency: str,
    rng: np.random.Generator,
) -> FloatArray:
    """Draw ``u`` given the shortfall, one value per posterior draw and firm.

    The conditional distribution is a normal one, truncated to positive values.
    *shortfall* has one more axis than the scales, for the observations.
    """
    s_v, s_u = sigma_v[..., None], sigma_u[..., None]
    if inefficiency == "exponential":
        location, scale = shortfall - s_v**2 / s_u, s_v
    else:
        variance = s_v**2 + s_u**2
        location = shortfall * s_u**2 / variance
        scale = s_v * s_u / np.sqrt(variance)
    # Inverse distribution function of the upper tail, in logarithms because the
    # probability of positive values can be too small for a float.
    log_p = np.log(1.0 - rng.random(shortfall.shape)) + log_ndtr(location / scale)
    draws: FloatArray = np.maximum(location - scale * ndtri_exp(log_p), 0.0)
    return draws
