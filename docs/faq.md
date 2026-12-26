# Frequently asked questions

See also the [user guide](guide.md) and the [API reference](api.md).

The examples on this page share these names:

```python
import warnings

import numpy as np

from ml_sfa.data import simulate_sfa
from ml_sfa.models import KernelSFA, ParametricSFA

data = simulate_sfa(n_obs=200, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=1)
X, y = data.X, data.y


def messages(call):
    """Run a call and return its warnings as one string."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return " ".join(str(w.message) for w in caught)
```

## Why are all efficiencies close to 1?

**Cause.** The estimate of `sigma_u` is zero. Either there is little
inefficiency, or this sample does not show it. A maximum likelihood SFA model
finds no inefficiency when the residuals are not skewed to the expected side,
which can happen by chance even when there is inefficiency.

```python
noisy = simulate_sfa(n_obs=100, n_inputs=2, sigma_v=0.3, sigma_u=0.15, seed=0)
model = ParametricSFA().fit(noisy.X, noisy.y)
assert model.sigma_u_ < 0.01
assert model.inefficiency_test().p_value == 1.0
assert "no inefficiency" in messages(model.coef_table)
print(model.efficiency(noisy.X, noisy.y).min())
```

**What to do.**

1. Check `cost`. Cost data need `cost=True`.
2. Check that `y` is the logarithm of output or cost.
3. Correct errors in the data, and collect more observations if you can. Do not
   drop observations only to obtain inefficiency.
4. Report that the data show no inefficiency. Do not rank firms on these scores.

## I fitted cost data and found no inefficiency

**Cause.** Without `cost=True`, the model expects inefficiency to lower `y`.

```python
costs = simulate_sfa(n_obs=300, n_inputs=2, sigma_u=0.3, seed=1, cost=True)
assert ParametricSFA().fit(costs.X, costs.y).sigma_u_ < 0.01
assert ParametricSFA(cost=True).fit(costs.X, costs.y).sigma_u_ > 0.2
```

**What to do.** Set `cost=True`.

## What is the difference between a production and a cost frontier?

| | Production | Cost (`cost=True`) |
|---|---|---|
| `y` | `ln output` | `ln cost` |
| `X` | input quantities | output quantities and input prices |
| frontier | largest output | smallest cost |
| equation | `y = frontier + v - u` | `y = frontier + v + u` |

In both, efficiency is between 0 and 1, and 1 is best.

## Can I pass output in levels?

No. `y` must be the logarithm. Levels run without an error and give wrong
results.

```python
right = ParametricSFA().fit(X, y).efficiency(X, y)
wrong = ParametricSFA().fit(X, np.exp(y)).efficiency(X, np.exp(y))
assert np.abs(right - wrong).mean() > 0.2
```

**What to do.** Pass `np.log(output)`.

## Can I pass inputs that are already logarithms?

Not to `ParametricSFA`, `CorrectedOLS` or `KernelSFA`. They take the logarithm
themselves, so you would take it twice. `StoNED` assumes a shape in original
units, which logarithms do not have. Values of 1 or below then raise an
error; larger ones give a different model without one.

```python
once = ParametricSFA().fit(X, y)
twice = ParametricSFA().fit(np.log(X), y)
assert not np.allclose(once.efficiency(X, y), twice.efficiency(np.log(X), y))
```

**What to do.** Pass `X` in original units. If you only have logarithms, pass
`np.exp(log_x)`.

## What about zero or negative inputs?

**Cause.** The logarithm of zero or of a negative number does not exist, so
`ParametricSFA`, `CorrectedOLS` and `KernelSFA` reject them. `StoNED` rejects them
too.

```python
with_zero = X.copy()
with_zero[0, 0] = 0.0
```

```python raises ValueError
ParametricSFA().fit(with_zero, y)
```

**What to do.** Find out what the zero means. If it is a missing value, drop or
fill the row. If the firm really uses none of that input, merge the input with a
related one, or model those firms separately. Do not add a small constant without
checking: its size changes the result.

```python
small = ParametricSFA().fit(np.where(with_zero > 0, with_zero, 1e-6), y)
tiny = ParametricSFA().fit(np.where(with_zero > 0, with_zero, 1e-12), y)
assert not np.allclose(small.coef_, tiny.coef_)
```

`NNFrontierSFA` and `BARTFrontierSFA` do not take logarithms and accept zeros.

## Why are the standard errors nan?

`coef_table` warns with the reason.

| Warning | Cause | What to do |
|---|---|---|
| inputs are collinear | a column is constant or a combination of others | drop or combine columns |
| sigma_v is almost zero | the model sees no noise | look for outliers, or output computed from the inputs |
| not at a clear maximum | see the next question | |
| mu / sigma_u is at its limit | `mu` of the truncated normal is not identified | fit `"exponential"` and `"half-normal"` and compare their AIC, see [the guide](guide.md#mu-at-its-limit) |

```python
collinear = np.column_stack([X, X[:, 0] * 2.0])
model = ParametricSFA().fit(collinear, y)
assert "collinear" in messages(model.coef_table)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert model.coef_table()["std_error"].isna().all()

exact = simulate_sfa(n_obs=100, n_inputs=2, sigma_v=1e-4, sigma_u=0.3, seed=0)
model = ParametricSFA().fit(exact.X, exact.y)
assert "sigma_v is almost zero" in messages(model.coef_table)
```

The other models have no standard errors.

## What does "not at a clear maximum" mean?

**Cause.** The likelihood is flat or still rising at the estimates: the optimiser
stopped too early, or the data do not determine all parameters.

```python
model = ParametricSFA(frontier="translog", max_iter=1).fit(X, y)
assert "not at a clear maximum" in messages(model.coef_table)
```

**What to do.** Raise `max_iter`. If that does not help, use `"cobb-douglas"`,
fewer inputs or more data. Do not use the estimates for decisions.

## What happens with collinear inputs?

The fit runs. A column that repeats another changes neither predictions nor
efficiencies, but the coefficients are one of many equally good solutions.
`coef_table` shows `nan` standard errors and warns (see above). Drop or combine
columns before you interpret coefficients.

```python
repeated = np.column_stack([X, X[:, 0] * 2.0])
with_copy = ParametricSFA().fit(repeated, y).efficiency(repeated, y)
without = ParametricSFA().fit(X, y).efficiency(X, y)
np.testing.assert_allclose(with_copy, without, atol=1e-5)
```

## Why does predict raise NotImplementedError?

**Cause.** `KernelSFA` and `BARTFrontierSFA` estimate the frontier only at the
training observations.

```python
kernel = KernelSFA(seed=0).fit(X[:50], y[:50])
```

```python raises NotImplementedError
kernel.predict(X[50:])
```

**What to do.** Use `ParametricSFA`, `CorrectedOLS`, `StoNED` or `NNFrontierSFA`
for new observations, or refit with all observations.

## Why is BARTFrontierSFA slow, and why has it not converged?

**Cause.** It draws thousands of MCMC samples in several chains, and takes
minutes where `ParametricSFA` takes less than a second (see
[fit times](benchmarks.md#fit-time)). It warns when the largest R-hat,
`max_rhat_`, is above 1.05.

**What to do.** Raise `n_tune` and `n_draws`, for example to twice their values.
This makes the fit slower. Do not reduce them or the number of chains to save
time when you need the results. An R-hat near 1 does not prove that the
intervals are right, see [BART](benchmarks.md#bart-intervals-and-convergence).
The [guide](guide.md#bartfrontiersfa) has an example with the warning.

## NNFrontierSFA warns that there is no noise

**Cause.** The network is flexible enough to treat every deviation from the
frontier as inefficiency. This happens mostly with about 100 observations or
with little noise, also with the default penalty. `sigma_v_` is then close to
zero and the efficiencies are not reliable.

**What to do.** Raise `finetune_penalty` (the default is 0.3 with
`monotonic=True`), use more observations, or use a translog `ParametricSFA`. A
parametric fit can miss the noise in a small sample too, so look at its
`sigma_v_` first. In the example, which needs the `nn` extra, the default
penalty is enough.

```python torch
import warnings

from ml_sfa.data import simulate_sfa
from ml_sfa.models import NNFrontierSFA

data = simulate_sfa(n_obs=80, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=7)
small = dict(pretrain_epochs=100, finetune_epochs=40, n_inits=1, seed=0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    weak = NNFrontierSFA(finetune_penalty=0.0, **small).fit(data.X, data.y)
assert any("almost no noise" in str(w.message) for w in caught)
default = NNFrontierSFA(**small).fit(data.X, data.y)
assert default.sigma_v_ > 0.03 > weak.sigma_v_
```

## Why are AIC and BIC nan?

**Cause.** `KernelSFA` and `BARTFrontierSFA` have no likelihood with a defined
number of parameters, `StoNED` has no likelihood, and `CorrectedOLS` does not
maximise its own.

```python
summary = KernelSFA(seed=0).fit(X[:50], y[:50]).summary()
assert np.isnan(summary.aic) and np.isnan(summary.bic)
```

**What to do.** Compare them with other models by [simulation](guide.md#compare-models-by-simulation).

## How many observations do I need?

There is no fixed number. With as many parameters as rows, or more, a model
still returns numbers that mean nothing. `fit` of `ParametricSFA` and
`CorrectedOLS` warns then; the other models do not:

```python
model = ParametricSFA(frontier="translog").fit(X[:4], y[:4])
assert model.summary().n_params > model.summary().n_obs
assert model.summary().mean_efficiency > 0.999
```

**What to do.** Count the parameters (`summary().n_params`) and use many more
observations than that. Splitting noise from inefficiency needs more data than a
regression. [The benchmark](benchmarks.md) shows results for 100, 300 and 1000
observations; simulate your own case to judge your sample.

## Can I use panel data?

There are no panel data models. If you pass several years of the same firm, each
row is treated as an independent observation: the model cannot separate lasting
differences between firms from inefficiency, and its standard errors ignore that
rows of one firm belong together.

**What to do.** Fit one year at a time, or one row per firm (for example
averages), or add time as a variable and keep these limits in mind. `X` must be
positive for `ParametricSFA`, and it takes the logarithm, so a year index enters
as `ln(index)`.

## Can I explain inefficiency by other variables?

The library has no model for determinants of inefficiency. A regression of the
estimated `u` on the variables afterwards is not a correct substitute: the
estimates are shrunk towards their mean, and the fit ignored the variables (Wang
and Schmidt, 2002). In a simulation, the slope of this two-step regression is
smaller than the true one:

```python
two_step, true = [], []
for seed in range(10):
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(1, 10, (1000, 2))
    z = rng.normal(size=1000)
    u = np.abs(rng.normal(0, 0.3 * np.exp(0.4 * z)))  # z raises inefficiency
    output = 1 + 0.4 * np.log(inputs).sum(axis=1) + rng.normal(0, 0.2, 1000) - u
    fitted = ParametricSFA().fit(inputs, output)
    two_step.append(np.polyfit(z, fitted.get_inefficiency(inputs, output), 1)[0])
    true.append(np.polyfit(z, u, 1)[0])
assert np.mean(two_step) < 0.9 * np.mean(true)
```

**What to do.** Use software with a one-step model if the effect of the variables
is your question.

## Do scikit-learn pipelines and grid search work?

Partly. Estimators support `get_params`, `set_params` and `clone`.

| Feature | Works? |
|---|---|
| `GridSearchCV` with your own `scoring` | yes |
| `GridSearchCV` or `cross_val_score` without `scoring` | no: there is no `score` method |
| a transformer before `ParametricSFA` | only if it keeps `X` positive |
| `pipeline.efficiency` | no: a pipeline does not have this method |
| `sample_weight` | no |

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer


def log_likelihood(estimator, X, y):
    """Score of the fit on its training part. Higher is better."""
    return estimator.log_likelihood()


grid = GridSearchCV(
    ParametricSFA(),
    {"inefficiency": ["half-normal", "exponential"]},
    scoring=log_likelihood,
)
grid.fit(X, y)
print(grid.best_params_)

pipeline = make_pipeline(FunctionTransformer(lambda a: a / 100), ParametricSFA())
pipeline.fit(X, y)
assert not hasattr(pipeline, "efficiency")
efficiency = pipeline[-1].efficiency(pipeline[:-1].transform(X), y)
```

This score is computed on the training part, so it is not a test of prediction.
To choose a model, use AIC or BIC. A standard scaler gives negative values, which
raise:

```python
from sklearn.preprocessing import StandardScaler
```

```python raises ValueError
make_pipeline(StandardScaler(), ParametricSFA()).fit(X, y)
```

## Do the units of my data matter?

For `ParametricSFA`, the efficiencies do not change when you change the units of
inputs or output (beyond small numerical differences):

```python
base = ParametricSFA(frontier="translog").fit(X, y).efficiency(X, y)
shifted = y + np.log(1000.0)
other = ParametricSFA(frontier="translog").fit(X * 1000.0, shifted)
np.testing.assert_allclose(base, other.efficiency(X * 1000.0, shifted), atol=1e-6)
```

## Why does another program report other efficiencies?

**Cause.** There are several usual definitions:

| Definition | Reported by |
|---|---|
| `exp(-E[u])` (Jondrow, Lovell, Materov and Schmidt, 1982) | ML-SFA |
| `E[exp(-u)]` (Battese and Coelli, 1988), never lower than the first one | FRONTIER 4.1 for production |
| `E[exp(u)]`, 1 or higher: the cost relative to the frontier | FRONTIER 4.1 for cost, according to its guide |

In the [comparison](validation.md) with FRONTIER for a production frontier, the
first two differ by up to 0.011 for a firm, although the estimates are the same.

**What to do.** Compare the coefficients and the log-likelihood first. For the
other definitions in a half-normal model:

```python
from scipy.special import log_ndtr

model = ParametricSFA().fit(X, y)
shortfall = model.predict(X) - y  # for a cost frontier: y - model.predict(X)
variance = model.sigma_v_**2 + model.sigma_u_**2
location = shortfall * model.sigma_u_**2 / variance
scale = model.sigma_v_ * model.sigma_u_ / np.sqrt(variance)
a = location / scale

production = np.exp(scale**2 / 2 - location + log_ndtr(a - scale) - log_ndtr(a))
cost = np.exp(scale**2 / 2 + location + log_ndtr(a + scale) - log_ndtr(a))

assert np.all(production >= model.efficiency(X, y) - 1e-9)
assert np.all(cost >= 1.0)
```

`production` is `E[exp(-u)]` and `cost` is `E[exp(u)]`.

## Why does a method after fit raise for my columns?

**Cause.** After `fit` on a data frame, later data frames must have the same
column names in the same order. An array must have the same number of columns.

**What to do.** Select columns by name in one fixed list, and use that list for
`fit` and for every later call:

```python
import pandas as pd

columns = ["labour", "capital", "energy"][: X.shape[1]]
frame = pd.DataFrame(X, columns=columns)
named = ParametricSFA().fit(frame, y)
np.testing.assert_allclose(
    named.predict(frame[::-1][columns]), named.predict(frame)[::-1]
)
```

```python raises ValueError
named.predict(frame[columns[::-1]])
```

An array has no names, so its columns are matched by position. scikit-learn warns
then, if the names of the data frame are strings.
