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

_MAX_STEPS = 200
# Largest accepted violation of a constraint, relative to the frontier.
_TOLERANCE = 1e-6
# Smallest relative change of the sum of squares that counts as progress.
_MIN_CHANGE = 1e-8
# The same per observation, for data that a frontier fits (almost) exactly.
_MIN_CHANGE_PER_ROW = 1e-14
_CUTS_PER_ROW = 3
# Rows whose inputs all differ by less than this share are treated as equal.
_SAME_INPUTS = 1e-4
# Settings of the solver, tried in this order. The data are already scaled, and
# scaling them again can stop the solver early, for example with one input and
# constant returns, or with equal inputs. Shorter steps are slower but safer.
_SETTINGS = (
    {"equilibrate_enable": False},
    {"max_step_fraction": 0.9, "static_regularization_constant": 1e-10},
    {"max_step_fraction": 0.9, "equilibrate_enable": False},
)


class ConvergenceError(RuntimeError):
    """The solver did not find a solution."""


def _merge_rows(
    X: FloatArray,
) -> tuple[FloatArray, npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return the distinct rows, the index of each row in them, and their counts.

    Almost equal rows count as equal. Between them the best frontier can be a
    cliff, which the solver finds only inaccurately and which means nothing.
    """
    logarithm = np.log(X)
    group = np.full(len(X), -1, dtype=np.intp)
    first: list[int] = []
    for row in np.lexsort(X.T[::-1]):
        if group[row] < 0:
            near = np.abs(logarithm - logarithm[row]).max(axis=1) <= _SAME_INPUTS
            group[near & (group < 0)] = len(first)
            first.append(int(row))
    return X[first], group, np.bincount(group)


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
    P, q = sparse.triu(2.0 * (A.T @ A)).tocsc(), -2.0 * (A.T @ target)
    limits, cones = np.zeros(G.shape[0]), [clarabel.NonnegativeConeT(G.shape[0])]
    for options in _SETTINGS:
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        for name, value in options.items():
            setattr(settings, name, value)
        solution = clarabel.DefaultSolver(P, q, G, limits, cones, settings).solve()
        if str(solution.status) in {"Solved", "AlmostSolved"}:
            result: FloatArray = np.array(solution.x).reshape(n, k)
            return result
    msg = f"The quadratic programme was not solved: {solution.status}."
    raise ConvergenceError(msg)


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
    # Rows with the same inputs have the same value. One weighted row for them gives
    # the same fit with fewer constraints.
    X, group, count = _merge_rows(X)
    mean = np.bincount(group, y) / count
    within = float(np.sum((y - mean[group]) ** 2))
    root = np.sqrt(count)
    n, p = X.shape
    Z = _planes(X, constant)
    distance = ((X[:, None] - X[None]) ** 2).sum(axis=-1)
    near = np.argsort(distance, axis=1, kind="stable")[:, : 2 * p + 3]
    pairs = {(i, int(h)) for i in range(n) for h in near[i] if h != i}

    phi = np.ones(n)
    if start is not None:
        phi = np.exp(np.bincount(group, start - shift) / count)
    loss = np.inf
    for _ in range(_MAX_STEPS):
        # Near phi, ln t is close to ln phi + t / phi - 1.
        target = root * (mean - np.log(phi) + 1.0)
        while True:
            listed = np.array(sorted(pairs), dtype=np.intp).reshape(-1, 2)
            coef = _solve(Z, Z.shape[1] - p, root / phi, target, listed, sign)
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
                value = within + float(np.sum(count * (mean - np.log(trial)) ** 2))
                if value < loss:
                    break
            step /= 2.0
        else:
            break  # no step improves the fit
        change = loss - value
        phi, loss = trial, value
        if change <= _MIN_CHANGE * value + _MIN_CHANGE_PER_ROW * len(y):
            break
    else:
        msg = f"The regression did not converge in {_MAX_STEPS} steps."
        raise ConvergenceError(msg)
    return np.log(phi)[group] + shift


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
