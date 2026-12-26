# Migrating from v0.1.0

This page is for users of v0.1.0 who move to the next release. All changes are in
the [changelog](../CHANGELOG.md).

**Numerical results change for every model.** Fit again, and do not mix numbers
of the two versions in one analysis.

## What you have to check

| Your code | Change | Action |
|---|---|---|
| `KernelSFA(bandwidth=<number>)` | the number is now in units of `ln X` | choose it again, or remove it |
| `KernelSFA` with `X` of zero or below | raises `ValueError` | use positive inputs |
| `KernelSFA(inefficiency=..., kernel=...)` with another value than the default | raises `ValueError`; v0.1.0 accepted and ignored it | remove the argument |
| `ParametricSFA(frontier=...)` with another value than `"cobb-douglas"` or `"translog"` | raises `ValueError`; v0.1.0 fitted a translog | correct the value |
| `predict`, `efficiency` and other methods with other columns than in `fit`, or with missing values | raise `ValueError`; v0.1.0 could return wrong numbers | pass the columns of `fit`, in the same order |
| scikit-learn 1.4 or 1.5 | not supported | install 1.6 or later |
| the `bart` extra with PyMC before 5.24 or PyMC-BART before 0.10 | not supported | install these versions or later; they need NumPy 2 |
| `statsmodels` or `matplotlib` used in your own code | ML-SFA no longer installs them | install them yourself |
| `BARTFrontierSFA(inefficiency="truncated-normal")` | raises `ValueError` | use `"half-normal"` or `"exponential"` |
| `credible_interval` on new data | raises `NotImplementedError` | use it on the training data |
| AIC or BIC of `KernelSFA` or `BARTFrontierSFA` | now `nan` | compare models by [simulation](guide.md#compare-models-by-simulation) |
| `inefficiency="truncated-normal"` with `ParametricSFA` or `NNFrontierSFA` | `mu_` is now estimated; the log-likelihood of v0.1.0 was too high | redo every AIC or BIC comparison |
| saved (pickled) models | the fitted attributes changed, so new methods can fail on them | fit again |

## New defaults

| Parameter | v0.1.0 | Now |
|---|---|---|
| `ParametricSFA(tol=)` | `1e-8` | `1e-10` |
| `KernelSFA(bandwidth=)` | `"scott"` | `"auto"` |
| `NNFrontierSFA(finetune_epochs=)` | `20` | `100` |
| `NNFrontierSFA(finetune_penalty=)` | did not exist | `None`: 0.3 if `monotonic`, else 1.0 |
| `BARTFrontierSFA(n_draws=)` | `2000` | `1000` |

## Code to change

Kernel bandwidth. A number that was right before now means something else:

```python old
model = KernelSFA(bandwidth=1.0)  # units of X
```

```python
from ml_sfa.data import simulate_sfa
from ml_sfa.models import KernelSFA

data = simulate_sfa(n_obs=60, n_inputs=2, seed=1)
model = KernelSFA(seed=0).fit(data.X, data.y)  # "auto", units of ln X
print(model.bandwidth_)
```

`bandwidth="scott"` still names Scott's rule, now applied to `ln X`.

Ignored arguments are errors:

```python old
model = KernelSFA(inefficiency="exponential").fit(X, y)  # fitted half-normal
```

```python raises ValueError
KernelSFA(inefficiency="exponential").fit(data.X, data.y)
```

## Changes in results

- `ParametricSFA` has a more accurate optimiser. v0.1.0 could stop before the
  maximum when `y` has a large spread, and for some translog frontiers with
  inputs in large units, and then often found no inefficiency. With little noise or small
  samples a fit can end in another maximum. With much noise, truncated-normal
  models have a larger error of the efficiencies than before.
- `NNFrontierSFA` with `monotonic=True` could only represent convex frontiers. It
  now represents increasing frontiers of any curvature, standardises its inputs,
  and finds zero inefficiency or zero noise less often.
- `KernelSFA` uses the logarithms of the inputs and chooses its bandwidth from the
  data.
- `BARTFrontierSFA` uses another sampler model, so that its chains mostly agree.
  A fit takes longer than before. `seed` now makes fits reproducible, and `fit`
  no longer changes the NumPy global random state.
- `compare_models` and `run_benchmark` compute `frontier_mse` correctly for cost
  data.

## New features

| Feature | What it gives |
|---|---|
| `ParametricSFA.coef_table()` | standard errors, p values, confidence limits |
| `ParametricSFA.coef_names_` | names of the coefficients |
| `ParametricSFA.inefficiency_test()` | test of "no inefficiency" |
| `BARTFrontierSFA.max_rhat_` | convergence of the chains, with a warning |
| `KernelSFA.bandwidth_` | bandwidth used |
| `SFADataset.cost` | whether simulated data are cost data |
| warnings | when a fit is not reliable, see [checking a fit](guide.md#checking-a-fit) |

```python
from ml_sfa.models import ParametricSFA

model = ParametricSFA().fit(data.X, data.y)
print(model.coef_table().round(3))
print(model.inefficiency_test())
```
