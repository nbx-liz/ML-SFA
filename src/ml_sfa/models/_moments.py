"""Noise and inefficiency from the moments of regression residuals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml_sfa._types import FloatArray
from ml_sfa.utils.distributions import Exponential, HalfNormal

__all__ = ["MomentEstimates", "conditional_inefficiency", "moment_estimates"]


@dataclass(frozen=True, slots=True)
class _Shape:
    """Mean, variance and third central moment of ``u`` for a scale of 1."""

    mean: float
    variance: float
    third: float


_SHAPES = {
    "half-normal": _Shape(
        mean=float(np.sqrt(2.0 / np.pi)),
        variance=1.0 - 2.0 / float(np.pi),
        third=float(np.sqrt(2.0 / np.pi) * (4.0 / np.pi - 1.0)),
    ),
    "exponential": _Shape(mean=1.0, variance=1.0, third=2.0),
}


@dataclass(frozen=True, slots=True)
class MomentEstimates:
    """Scales of noise and inefficiency.

    Attributes
    ----------
    sigma_v, sigma_u : float
        Standard deviation of the noise and scale of the inefficiency.
    mean_u : float
        Mean inefficiency, the distance from the regression to the frontier.
    warning : str or None
        What a user of the estimates must know.
    """

    sigma_v: float
    sigma_u: float
    mean_u: float
    warning: str | None = None


def moment_estimates(residuals: FloatArray, inefficiency: str) -> MomentEstimates:
    """Split the residuals into noise and inefficiency.

    The third moment gives the scale of the inefficiency, because the noise is
    symmetric. The rest of the variance is noise.

    Parameters
    ----------
    residuals : FloatArray
        Residuals with the sign of production, ``v - u`` plus a constant.
    inefficiency : str
        ``"half-normal"`` or ``"exponential"``.
    """
    shape = _SHAPES[inefficiency]
    centred = residuals - np.mean(residuals)
    scale = float(np.std(centred))
    if scale == 0.0:
        warning = "the frontier fits the data exactly, so all efficiencies are 1"
        return MomentEstimates(0.0, 0.0, 0.0, warning)
    skewness = float(np.mean((centred / scale) ** 3))
    if skewness >= 0.0:
        warning = (
            "the residuals are not skewed towards inefficiency, so the model found "
            "no inefficiency and all efficiencies are 1"
        )
        return MomentEstimates(scale, 0.0, 0.0, warning)
    ratio = float(np.cbrt(-skewness / shape.third))
    noise_share = 1.0 - shape.variance * ratio**2
    if noise_share > 0.0:
        sigma_v = scale * float(np.sqrt(noise_share))
        return MomentEstimates(sigma_v, scale * ratio, scale * ratio * shape.mean)
    sigma_u = scale / float(np.sqrt(shape.variance))
    warning = (
        "the residuals are more skewed than the distribution of the inefficiency "
        "allows, so the model found no noise; check for outliers"
    )
    return MomentEstimates(0.0, sigma_u, sigma_u * shape.mean, warning)


def conditional_inefficiency(
    epsilon: FloatArray, sigma_v: float, sigma_u: float, inefficiency: str | None
) -> FloatArray:
    """Return ``E[u | epsilon]``, also if one of the scales is zero.

    Parameters
    ----------
    epsilon : FloatArray
        Deviations from the frontier with the sign of production, ``v - u``.
    sigma_v, sigma_u : float
        Scales of noise and inefficiency. Without noise, each deviation below the
        frontier is inefficiency.
    inefficiency : str or None
        Distribution of the inefficiency; not used without noise.
    """
    if sigma_u == 0.0:
        return np.zeros_like(epsilon)
    if sigma_v == 0.0:
        below: FloatArray = np.maximum(0.0, -epsilon)
        return below
    dist = HalfNormal() if inefficiency == "half-normal" else Exponential()
    return dist.conditional_mean(epsilon, sigma_v, sigma_u)
