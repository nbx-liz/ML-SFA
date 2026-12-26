# Adding a model

This page is for contributors. Read [CONTRIBUTING.md](../CONTRIBUTING.md) first:
a change of the public API needs an issue before the code.

## Steps

1. Add `src/ml_sfa/models/<name>.py` with a subclass of `BaseSFAEstimator`.
2. Export it from `ml_sfa.models`.
3. Write tests.
4. Update the documentation and the benchmark.

## The interface

| Method | Returns |
|---|---|
| `fit(X, y)` | `self` |
| `predict(X)` | frontier, on the scale of `y` |
| `efficiency(X, y)` | `exp(-u_hat)`, between 0 and 1 |
| `get_inefficiency(X, y)` | `u_hat >= 0` |
| `get_noise(X, y)` | `v_hat` |
| `log_likelihood()` | float |
| `summary()` | `SFASummary` |

All are abstract in [`BaseSFAEstimator`](api.md#basesfaestimator).

### Sign conventions

| | `eps = y - frontier` | `v_hat` |
|---|---|---|
| production | `v - u` | `eps + u_hat` |
| cost | `v + u` | `eps - u_hat` |

The classes in `ml_sfa.utils.distributions` expect the production sign, so pass
`-eps` for a cost frontier.

### Rules

- `__init__` only stores its parameters, without checks or changes. This is the
  scikit-learn convention; `clone` and grid search depend on it. Check the values
  in `fit` and raise `ValueError` for unsupported ones; never ignore one.
- Validate with `self._validate_data(X, y)` in `fit`. It sets `n_features_in_`
  and, for data frames, `feature_names_in_`.
- In later methods, validate with `self._check_X(X)` or `self._check_X_y(X, y)`.
  They check that the model is fitted, the number and the names of the columns,
  finite values and the length of `y`. Check once per public method: arrays that
  come out of a check have no column names, and scikit-learn would warn.
- Fitted attributes end in `_`. Set `is_fitted_ = True`.
- Report `nan` for AIC and BIC if they are not defined.
- Warn (`UserWarning`) when a result should not be trusted.
- Take a `seed` if the fit is random, and do not change global random states.

## A working example

A frontier from least squares, with the variances from the moments of the
residuals. It shows the structure; it is not a recommended estimator.

```python
from __future__ import annotations

from typing import Self

import numpy as np
from scipy.special import log_ndtr

from ml_sfa.models import BaseSFAEstimator, SFASummary
from ml_sfa.utils.distributions import HalfNormal


class MomentsSFA(BaseSFAEstimator):
    """Cobb-Douglas frontier by corrected least squares, half-normal u."""

    def __init__(self, *, cost: bool = False) -> None:
        super().__init__(cost=cost)

    def _design(self, X: np.ndarray) -> np.ndarray:
        if np.any(X <= 0):
            raise ValueError("X must be strictly positive.")
        return np.column_stack([np.ones(len(X)), np.log(X)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        X_array, y_array = self._validate_data(X, y)
        Z = self._design(X_array)
        coef = np.linalg.lstsq(Z, y_array, rcond=None)[0]
        residuals = y_array - Z @ coef
        sign = 1.0 if self.cost else -1.0
        third = sign * np.mean((residuals - residuals.mean()) ** 3)
        c = np.sqrt(2 / np.pi) * (4 / np.pi - 1)
        sigma_u = max(float(np.cbrt(third / c)), 1e-6)
        noise = np.var(residuals) - (1 - 2 / np.pi) * sigma_u**2
        self.sigma_u_ = sigma_u
        self.sigma_v_ = float(np.sqrt(max(noise, 1e-12)))
        coef[0] -= sign * np.sqrt(2 / np.pi) * sigma_u  # shift to the frontier
        self.coef_ = coef
        sigma = np.hypot(self.sigma_v_, sigma_u)
        eps = y_array - Z @ coef
        self.log_likelihood_ = float(
            np.sum(
                HalfNormal().log_pdf(np.abs(eps), sigma)
                + log_ndtr(sign * eps * sigma_u / (self.sigma_v_ * sigma))
            )
        )
        self._n_obs = len(y_array)
        self.is_fitted_ = True
        u_hat = self._inefficiency(X_array, y_array)
        self._mean_efficiency = float(np.mean(np.exp(-u_hat)))
        return self

    def _inefficiency(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        eps = y - self._design(X) @ self.coef_
        if self.cost:
            eps = -eps
        return HalfNormal().conditional_mean(eps, self.sigma_v_, self.sigma_u_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._design(self._check_X(X)) @ self.coef_

    def get_inefficiency(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._inefficiency(*self._check_X_y(X, y))

    def efficiency(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.exp(-self.get_inefficiency(X, y))

    def get_noise(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X, y = self._check_X_y(X, y)
        eps = y - self._design(X) @ self.coef_
        u_hat = self._inefficiency(X, y)
        return eps - u_hat if self.cost else eps + u_hat

    def log_likelihood(self) -> float:
        self._check_fitted()
        return self.log_likelihood_

    def summary(self) -> SFASummary:
        self._check_fitted()
        ll, k = self.log_likelihood_, len(self.coef_) + 2
        return SFASummary(
            n_obs=self._n_obs,
            n_params=k,
            log_likelihood=ll,
            aic=float("nan"),  # not a maximum likelihood estimate
            bic=float("nan"),
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type="cobb-douglas",
            inefficiency_dist="half-normal",
        )

```

## Export the model

Add the class to `__all__` in `ml_sfa/models/__init__.py`. Without optional
dependencies, import it at the top of that file. With one, import it only when
the name is asked for, so that `import ml_sfa.models` works without the extra:

```python
def __getattr__(name: str) -> object:
    """Lazy import for optional-dependency models."""
    if name == "MySFA":
        from ml_sfa.models.my_model import MySFA

        return MySFA
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
```

The existing function has one such branch per model; add yours to it. Declare the
dependency as an extra in `pyproject.toml` and in the `dev` group. A new
dependency needs an issue first.

## Tests

| Folder | What to test |
|---|---|
| `tests/unit/` | parameters, errors, shapes, `clone`, `NotFittedError`, cost frontier |
| `tests/integration/` | recovery of the true efficiency on `simulate_sfa` data, against `ParametricSFA` |
| `tests/docs/` | runs the examples of the pages; nothing to add unless you add a page |

Fix every seed. Skip tests of an extra with `pytest.importorskip`. The example
above passes these checks:

```python
import warnings

import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from ml_sfa.data import simulate_sfa
from ml_sfa.evaluation import compare_models
from ml_sfa.models import ParametricSFA

data = simulate_sfa(n_obs=1000, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=0)
results = compare_models(
    {"Moments": MomentsSFA(), "Baseline": ParametricSFA()}, data
)
assert results[0].rmse_te < 1.2 * results[1].rmse_te

costs = simulate_sfa(n_obs=1000, n_inputs=2, sigma_u=0.3, seed=0, cost=True)
model = MomentsSFA(cost=True).fit(costs.X, costs.y)
assert abs(model.sigma_u_ - 0.3) < 0.1
u = model.get_inefficiency(costs.X, costs.y)
v = model.get_noise(costs.X, costs.y)
np.testing.assert_allclose(costs.y, model.predict(costs.X) + v + u)

# Columns in another order are an error, not a wrong number. A fit on a data
# frame must not warn about missing names.
frame = pd.DataFrame(costs.X, columns=["a", "b"])
with warnings.catch_warnings():
    warnings.simplefilter("error")
    named = MomentsSFA(cost=True).fit(frame, costs.y)
for wrong in (frame[["b", "a"]], frame[["a"]]):
    try:
        named.predict(wrong)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong columns were accepted")

try:
    clone(model).predict(costs.X)
except NotFittedError:
    pass
else:
    raise AssertionError("an unfitted model predicted")
```

## Documentation and benchmark

- Docstrings in NumPy style, with the paper that defines the method.
- A section in [api.md](api.md). The tests compare it with the code.
- The model table and known limitations in the README, the
  [guide](guide.md), and the changelog.
- Add the model to `MODELS` and `make_model` in `benchmarks/model_comparison.py`,
  run it, and regenerate [benchmarks.md](benchmarks.md) with the commands on that
  page. Do not edit its tables by hand.
