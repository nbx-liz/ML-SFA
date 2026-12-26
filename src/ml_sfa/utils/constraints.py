"""Monotonicity constraint modules for neural network frontiers.

Provides ``MonotonicLinear`` and ``MonotonicMLP`` that guarantee
non-decreasing output with respect to each input dimension by
constraining weights to be non-negative via softplus transformation.

Requires ``torch`` (install via ``pip install ml-sfa[nn]``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ConvexConcaveActivation", "MonotonicLinear", "MonotonicMLP"]


class MonotonicLinear(nn.Module):
    """Linear layer with non-negative weights via softplus transform.

    The effective weight matrix is ``softplus(raw_weight)``, ensuring all
    weights are non-negative.  The bias is unrestricted.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        # Effective weights average 1 / in_features, so that the sum over the
        # inputs does not grow with the layer width. All weights are positive
        # and do not cancel, unlike in an ordinary layer.
        weight = 2.0 * torch.rand(in_features, out_features) / in_features + 1e-3
        self.raw_weight = nn.Parameter(torch.log(torch.expm1(weight)))
        # Different offsets place the bends of the units at different inputs.
        self.bias = nn.Parameter(0.5 * torch.randn(out_features))

    def weight(self) -> torch.Tensor:
        """Return the effective, non-negative weights."""
        return F.softplus(self.raw_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear transform with non-negative weights.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, in_features)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_features)``.
        """
        return x @ self.weight() + self.bias


class ConvexConcaveActivation(nn.Module):
    """Increasing activation that is convex for one half of the units.

    The first half uses ``softplus(h)`` and the second half its reflection
    ``-softplus(-h)``, which is concave.
    """

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Apply the activation along the last dimension.

        Parameters
        ----------
        h : torch.Tensor
            Input of shape ``(..., units)``.

        Returns
        -------
        torch.Tensor
            Output of the same shape.
        """
        n_convex = (h.shape[-1] + 1) // 2
        convex, concave = h[..., :n_convex], h[..., n_convex:]
        return torch.cat([F.softplus(convex), -F.softplus(-concave)], dim=-1)


class MonotonicMLP(nn.Module):
    """Multi-layer perceptron with monotonicity guarantee.

    All hidden layers use ``MonotonicLinear`` (non-negative weights) with
    ``ConvexConcaveActivation``.  The output layer is also ``MonotonicLinear``
    but without activation, producing an unbounded scalar output.

    The combination of non-negative weights and monotone-increasing activation
    guarantees that the network output is non-decreasing in each input
    dimension.  Convex units alone would make the whole network convex, which
    excludes decreasing returns; mixing both kinds removes that restriction
    (Runje and Shankaranarayana, "Constrained Monotonic Neural Networks",
    ICML 2023).  Use at least two units per hidden layer.

    Parameters
    ----------
    in_dim : int
        Number of input features.
    hidden_dims : list[int]
        Width of each hidden layer.
    """

    def __init__(self, in_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(MonotonicLinear(prev_dim, h_dim))
            layers.append(ConvexConcaveActivation())
            prev_dim = h_dim

        # Output layer: monotonic linear, no activation
        layers.append(MonotonicLinear(prev_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the monotonic MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, in_dim)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, 1)``.
        """
        result: torch.Tensor = self.net(x)
        return result
