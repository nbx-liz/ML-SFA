"""Least squares with shape constraints, the first stage of StoNED.

The model is ``y = ln phi(X) + e``. ``phi`` is increasing, and concave for
production or convex for cost. It is described by one supporting hyperplane
``a + X b`` per observation (Kuosmanen, 2008).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.optimize import linprog

from ml_sfa._types import FloatArray

try:
    import clarabel
except ImportError as error:
    msg = 'StoNED needs Clarabel: pip install "ml-sfa[stoned]"'
    raise ImportError(msg) from error

__all__ = ["ConvergenceError", "envelope", "shape_constrained_regression"]

_MAX_STEPS = 50
# Largest accepted violation of a constraint, relative to the frontier.
_TOLERANCE = 1e-6
# Smallest relative change of the sum of squares that counts as progress.
_MIN_CHANGE = 1e-8
_CUTS_PER_ROW = 3


class ConvergenceError(RuntimeError):
    """The solver did not find a solution."""


def _planes(X: FloatArray, constant: bool) -> FloatArray:
    """Columns of the hyperplanes: an intercept, unless returns are constant."""
    return X if constant else np.column_stack([np.ones(len(X)), X])


def _solve(
    Z: FloatArray,
    n_free: int,
    weight: FloatArray,
    target: FloatArray,
    pairs: npt.NDArray[np.intp],
    sign: float,
) -> FloatArray:
    """Minimise ``sum (weight * phi - target)^2`` under the given constraints.

    ``pairs`` lists rows ``(i, h)``: the plane of ``i`` must be the lowest at
    ``i`` (the highest with ``sign=-1``), so it may not exceed the plane of ``h``.
    """
    n, k = Z.shape
    index = np.arange(n * k).reshape(n, k)
    A = sparse.csc_matrix(
        ((Z * weight[:, None]).ravel(), (np.repeat(np.arange(n), k), index.ravel())),
        (n, n * k),
    )
    i, h = pairs[:, 0], pairs[:, 1]
    rows = np.repeat(np.arange(len(i)), k)
    values = sign * Z[i].ravel()
    order = sparse.csc_matrix(
        (
            np.concatenate([values, -values]),
            (
                np.concatenate([rows, rows]),
                np.concatenate([index[i].ravel(), index[h].ravel()]),
            ),
        ),
        (len(i), n * k),
    )
    slopes = index[:, n_free:].ravel()
    increasing = sparse.csc_matrix(
        (-np.ones(len(slopes)), (np.arange(len(slopes)), slopes)),
        (len(slopes), n * k),
    )
    G = sparse.vstack([order, increasing]).tocsc()
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    solution = clarabel.DefaultSolver(
        sparse.triu(2.0 * (A.T @ A)).tocsc(),
        -2.0 * (A.T @ target),
        G,
        np.zeros(G.shape[0]),
        [clarabel.NonnegativeConeT(G.shape[0])],
        settings,
    ).solve()
    if str(solution.status) not in {"Solved", "AlmostSolved"}:
        msg = f"The quadratic programme was not solved: {solution.status}."
        raise ConvergenceError(msg)
    result: FloatArray = np.array(solution.x).reshape(n, k)
    return result


def shape_constrained_regression(
    X: FloatArray,
    y: FloatArray,
    *,
    cost: bool,
    constant: bool,
    start: FloatArray | None = None,
) -> FloatArray:
    """Return the fitted ``ln phi`` for each observation.

    Gauss-Newton steps lead to quadratic programmes. Each contains only the
    constraints that were violated so far.

    Parameters
    ----------
    X : FloatArray
        Positive inputs ``(n, p)``.
    y : FloatArray
        Logarithm of the output or cost.
    cost : bool
        Convex instead of concave.
    constant : bool
        Constant returns to scale: no intercepts.
    start : FloatArray or None
        Starting values of ``ln phi``.
    """
    sign = -1.0 if cost else 1.0
    X = X / X.mean(axis=0)
    shift = float(np.mean(y))
    y = y - shift
    n, p = X.shape
    Z = _planes(X, constant)
    distance = ((X[:, None] - X[None]) ** 2).sum(axis=-1)
    near = np.argsort(distance, axis=1, kind="stable")[:, : 2 * p + 3]
    pairs = {(i, int(h)) for i in range(n) for h in near[i] if h != i}

    phi = np.ones(n) if start is None else np.exp(start - shift)
    loss = np.inf
    floor = n * (100.0 * np.finfo(float).eps * (1.0 + float(np.max(np.abs(y))))) ** 2
    for _ in range(_MAX_STEPS):
        # Near phi, ln t is close to ln phi + t / phi - 1.
        target = y - np.log(phi) + 1.0
        while True:
            listed = np.array(sorted(pairs), dtype=np.intp).reshape(-1, 2)
            coef = _solve(Z, Z.shape[1] - p, 1.0 / phi, target, listed, sign)
            values = Z @ coef.T  # [i, h]: plane of h at the inputs of i
            own = np.diag(values).copy()
            size = np.maximum(np.abs(own), 1e-9)[:, None]
            gap = sign * (own[:, None] - values) / size
            worst = np.argsort(-gap, axis=1, kind="stable")[:, :_CUTS_PER_ROW]
            new = {
                (i, int(h))
                for i in range(n)
                for h in worst[i]
                if gap[i, h] > _TOLERANCE
            }
            if new <= pairs:
                break
            pairs |= new
        step = 1.0
        while step > 1e-6:
            trial = phi + step * (own - phi)
            if np.all(trial > 0.0):
                value = float(np.sum((y - np.log(trial)) ** 2))
                if value < loss:
                    break
            step /= 2.0
        else:
            break  # no step improves the fit
        change = loss - value
        phi, loss = trial, value
        if change <= _MIN_CHANGE * value or loss <= floor:
            break
    else:
        msg = f"The regression did not converge in {_MAX_STEPS} steps."
        raise ConvergenceError(msg)
    return np.log(phi) + shift


def envelope(
    X: FloatArray, X_fit: FloatArray, phi_log: FloatArray, *, cost: bool, constant: bool
) -> FloatArray:
    """Return the tightest frontier through the fitted values at new inputs.

    For production it is the smallest increasing concave function that is not
    below the fitted values, for cost the largest convex one that is not above
    them. ``nan`` where none exists.
    """
    scale = X_fit.mean(axis=0)
    shift = float(np.max(phi_log))
    phi = np.exp(phi_log - shift)
    points, targets = X_fit / scale, X / scale
    sign = -1.0 if cost else 1.0
    equality = {} if constant else {"A_eq": np.ones((1, len(phi))), "b_eq": [1.0]}
    result = np.full(len(X), np.nan)
    for row, target in enumerate(targets):
        # Production: best mix of observations that needs no more inputs.
        # Cost: cheapest mix that makes at least the outputs.
        found = linprog(
            -sign * phi,
            A_ub=sign * points.T,
            b_ub=sign * target,
            method="highs",
            **equality,
        )
        if found.status == 0:
            value = -sign * float(found.fun)
            if value > 0.0:
                result[row] = np.log(value) + shift
        elif found.status != 2:  # 2: infeasible
            msg = f"The linear programme was not solved: {found.message}"
            raise ConvergenceError(msg)
    return result
