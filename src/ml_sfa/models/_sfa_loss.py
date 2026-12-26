"""PyTorch SFA negative log-likelihood functions.

Provides differentiable NLL functions for half-normal, exponential, and
truncated-normal inefficiency distributions.  These are used by
``NNFrontierSFA`` for joint estimation via autograd.

Numerical stability is ensured via ``torch.special.erfcx`` and its series.

Requires ``torch`` (install via ``pip install ml-sfa[nn]``).
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "sfa_nll_exponential",
    "sfa_nll_half_normal",
    "sfa_nll_truncated_normal",
]

_LOG_2_OVER_PI = math.log(2.0 / math.pi)
_LOG_2PI = math.log(2.0 * math.pi)
_ERFCX_SERIES_START = 100.0


def _log_half_erfcx(a: torch.Tensor) -> torch.Tensor:
    """Return ``log(erfcx(a / sqrt(2)) / 2)`` for ``a >= 0``.

    The derivative that autograd uses for ``erfcx`` subtracts two nearly equal
    numbers when ``a`` is large, so the asymptotic series is used there.
    """
    # Each form gets an argument in its own range, so that the gradient of the
    # unused one stays finite. The condition is that of the result: clamp() can
    # have a gradient of 0 at its limit, depending on the PyTorch version.
    is_far = a > _ERFCX_SERIES_START
    near = torch.where(is_far, _ERFCX_SERIES_START, a)
    body = torch.log(0.5 * torch.special.erfcx(near / math.sqrt(2.0)))
    far = torch.where(is_far, a, _ERFCX_SERIES_START)
    r = far**-2
    tail = (
        -torch.log(far)
        - 0.5 * _LOG_2PI
        + torch.log1p(r * (-1.0 + r * (3.0 + r * (-15.0 + 105.0 * r))))
    )
    return torch.where(is_far, tail, body)


def _log_ndtr(x: torch.Tensor) -> torch.Tensor:
    """Return ``log(Phi(x))`` with a correct gradient for very negative ``x``.

    The gradient of ``torch.special.log_ndtr`` is wrong there and can be infinite.
    For ``x < 0`` this uses ``log(Phi(x)) = -x^2 / 2 + log(erfcx(-x / sqrt(2)) / 2)``.
    """
    is_negative = x < 0.0
    negative = torch.where(is_negative, x, 0.0)
    lower = -0.5 * negative**2 + _log_half_erfcx(-negative)
    upper = torch.special.log_ndtr(torch.where(is_negative, 0.0, x))
    return torch.where(is_negative, lower, upper)


def sfa_nll_half_normal(
    epsilon: torch.Tensor,
    log_sigma_v: float | torch.Tensor,
    log_sigma_u: float | torch.Tensor,
    *,
    cost: bool = False,
) -> torch.Tensor:
    """Negative log-likelihood for half-normal SFA model.

    Parameters
    ----------
    epsilon : torch.Tensor
        Composed error residuals ``y - f(x)`` of shape ``(n,)``.
    log_sigma_v : float or torch.Tensor
        Log of noise standard deviation.
    log_sigma_u : float or torch.Tensor
        Log of inefficiency scale parameter.
    cost : bool
        If ``True``, use cost frontier convention.

    Returns
    -------
    torch.Tensor
        Scalar negative log-likelihood.
    """
    sigma_v = torch.exp(torch.as_tensor(log_sigma_v, dtype=epsilon.dtype))
    sigma_u = torch.exp(torch.as_tensor(log_sigma_u, dtype=epsilon.dtype))

    sigma_sq = sigma_v**2 + sigma_u**2
    sigma = torch.sqrt(sigma_sq)
    lam = sigma_u / sigma_v

    phi_sign = 1.0 if cost else -1.0

    n = epsilon.shape[0]
    ll = (
        -n * torch.log(sigma)
        + torch.sum(_log_ndtr(phi_sign * epsilon * lam / sigma))
        - torch.sum(epsilon**2) / (2.0 * sigma_sq)
        + 0.5 * n * _LOG_2_OVER_PI
    )
    return -ll


def sfa_nll_exponential(
    epsilon: torch.Tensor,
    log_sigma_v: float | torch.Tensor,
    log_sigma_u: float | torch.Tensor,
    *,
    cost: bool = False,
) -> torch.Tensor:
    """Negative log-likelihood for exponential SFA model.

    Parameters
    ----------
    epsilon : torch.Tensor
        Composed error residuals ``y - f(x)`` of shape ``(n,)``.
    log_sigma_v : float or torch.Tensor
        Log of noise standard deviation.
    log_sigma_u : float or torch.Tensor
        Log of inefficiency scale parameter.
    cost : bool
        If ``True``, use cost frontier convention.

    Returns
    -------
    torch.Tensor
        Scalar negative log-likelihood.
    """
    sigma_v = torch.exp(torch.as_tensor(log_sigma_v, dtype=epsilon.dtype))
    sigma_u = torch.exp(torch.as_tensor(log_sigma_u, dtype=epsilon.dtype))

    eps_adj = -epsilon if cost else epsilon

    n = epsilon.shape[0]
    a = eps_adj / sigma_v + sigma_v / sigma_u
    # Both forms are equal. The usual one (lower) loses its digits for small
    # sigma_u, where a is large; the one with erfcx for small sigma_v, where a
    # is very negative. As above, each gets an argument in its own range.
    is_upper = a > 0.0
    upper = _log_half_erfcx(torch.where(is_upper, a, 0.0)) - eps_adj**2 / (
        2.0 * sigma_v**2
    )
    lower = (
        sigma_v**2 / (2.0 * sigma_u**2)
        + eps_adj / sigma_u
        + _log_ndtr(-torch.where(is_upper, 0.0, a))
    )
    ll = -n * torch.log(sigma_u) + torch.sum(torch.where(is_upper, upper, lower))
    return -ll


def sfa_nll_truncated_normal(
    epsilon: torch.Tensor,
    log_sigma_v: float | torch.Tensor,
    log_sigma_u: float | torch.Tensor,
    *,
    mu: float | torch.Tensor = 0.0,
    cost: bool = False,
) -> torch.Tensor:
    """Negative log-likelihood for truncated-normal SFA model.

    Parameters
    ----------
    epsilon : torch.Tensor
        Composed error residuals ``y - f(x)`` of shape ``(n,)``.
    log_sigma_v : float or torch.Tensor
        Log of noise standard deviation.
    log_sigma_u : float or torch.Tensor
        Log of inefficiency scale parameter.
    mu : float or torch.Tensor
        Location parameter of the pre-truncation normal.
    cost : bool
        If ``True``, use cost frontier convention.

    Returns
    -------
    torch.Tensor
        Scalar negative log-likelihood.
    """
    sigma_v = torch.exp(torch.as_tensor(log_sigma_v, dtype=epsilon.dtype))
    sigma_u = torch.exp(torch.as_tensor(log_sigma_u, dtype=epsilon.dtype))

    sigma_sq = sigma_v**2 + sigma_u**2
    sigma = torch.sqrt(sigma_sq)
    sigma_star = torch.sqrt(sigma_u**2 * sigma_v**2 / sigma_sq)

    eps_adj = -epsilon if cost else epsilon

    mu_star = (-eps_adj * sigma_u**2 + mu * sigma_v**2) / sigma_sq

    n = epsilon.shape[0]
    ll = (
        -n * _log_ndtr(torch.as_tensor(mu / sigma_u, dtype=epsilon.dtype))
        - n * torch.log(sigma)
        + torch.sum(_log_ndtr(mu_star / sigma_star))
        - torch.sum((eps_adj + mu) ** 2) / (2.0 * sigma_sq)
        - 0.5 * n * _LOG_2PI
    )
    result: torch.Tensor = -ll
    return result
