# User guide

This guide goes from your data to efficiency scores you can defend. Every
parameter is listed in the [API reference](api.md); problems are in the
[FAQ](faq.md).

## The model

A stochastic frontier model splits the distance between an observation and the
best achievable value into two parts:

| Frontier | Equation | `u` |
|---|---|---|
| production (default) | `ln output = frontier + v - u` | lowers output |
| cost (`cost=True`) | `ln cost = frontier + v + u` | raises cost |

`v` is random noise and can have either sign. `u >= 0` is inefficiency. The
efficiency of an observation is the estimate of `u`, written as `exp(-u)`: 0.8
means that output is about 80% of what the frontier allows, or that cost would
be about 80% without inefficiency.

## Data format

| Argument | Production | Cost |
|---|---|---|
| `X` | input quantities, in original units | output quantities and input prices, in original units |
| `y` | **logarithm** of output | **logarithm** of cost |

- One row is one observation, one column one variable.
- `ParametricSFA`, `CorrectedOLS` and `KernelSFA` need `X > 0` and take the
  logarithm themselves. `StoNED` needs `X > 0` too. Do not pass logarithms. `NNFrontierSFA` and
  `BARTFrontierSFA` use `X` as it is.
- Missing values are not accepted. Drop or fill them first.
- Nothing checks that `y` is a logarithm. Output in levels gives results without
  an error, and they are wrong.

With a pandas data frame, the column names appear in `coef_names_`:

```python
import numpy as np
import pandas as pd

from ml_sfa.data import simulate_sfa
from ml_sfa.models import ParametricSFA

data = simulate_sfa(n_obs=300, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=1)
# A table as you might load it: quantities in original units.
firms = pd.DataFrame(data.X, columns=["labour", "capital"])
firms["output"] = np.exp(data.y)

X = firms[["labour", "capital"]]
y = np.log(firms["output"])
model = ParametricSFA(frontier="cobb-douglas").fit(X, y)
assert model.coef_names_ == ["const", "ln_labour", "ln_capital"]
```

**Keep the columns of `fit`.** After a `fit` on a data frame, `predict`,
`efficiency` and the other methods need the same column names in the same order.
Other columns raise an error:

```python raises ValueError
model.efficiency(X[["capital", "labour"]], y)
```

## Fit and read the results

### Summary

```python
summary = model.summary()
print(f"sigma_v (noise)        {summary.sigma_v:.3f}")
print(f"sigma_u (inefficiency) {summary.sigma_u:.3f}")
print(f"mean efficiency        {summary.mean_efficiency:.3f}")
print(f"log-likelihood         {summary.log_likelihood:.1f}")
print(f"AIC {summary.aic:.1f}  BIC {summary.bic:.1f}")
```

### Coefficients and elasticities

```python
table = model.coef_table()  # alpha=0.05 gives 95% limits
print(table.round(3))
```

The frontier is in logarithms. In a **Cobb-Douglas** frontier, the coefficient of
`ln_labour` is the elasticity of output with respect to labour: the percentage
change of output for a 1% change of labour. It is the same for every firm. The
sum of the elasticities shows the returns to scale (above 1: increasing).

In a **translog** frontier, elasticities differ between firms. There is no method
for them; compute them from the coefficients. For input `j`:

`elasticity_j = b_j + b_jj ln x_j + sum over k != j of b_jk ln x_k`

```python
translog = ParametricSFA(frontier="translog").fit(X, y)


def elasticities(model: ParametricSFA, X: pd.DataFrame) -> pd.DataFrame:
    """Elasticities of a translog frontier for every row of X."""
    names = list(X.columns)
    coef = dict(zip(model.coef_names_, model.coef_, strict=True))
    result = {}
    for name in names:
        value = coef[f"ln_{name}"] + coef[f"0.5*ln_{name}^2"] * np.log(X[name])
        for other in names:
            if other != name:
                first, second = sorted((name, other), key=names.index)
                value = value + coef[f"ln_{first}*ln_{second}"] * np.log(X[other])
        result[name] = value
    return pd.DataFrame(result)


values = elasticities(translog, X)
print(values.describe().round(3))

# Check against a numerical derivative of the frontier.
step = 1e-6
moved = X.assign(labour=X["labour"] * np.exp(step))
numeric = (translog.predict(moved) - translog.predict(X)) / step
np.testing.assert_allclose(values["labour"], numeric, atol=1e-5)
```

### Is there inefficiency at all?

Test this before you rank firms.

```python
test = model.inefficiency_test()
print(f"statistic {test.statistic:.2f}, p value {test.p_value:.2g}")
assert test.p_value < 0.05
```

| Result | Meaning |
|---|---|
| small p value | the data show inefficiency |
| large p value | the data cannot tell it apart from noise; efficiency scores then mean little |
| `nan` with a warning | the test is not valid for this fit, see [checking a fit](#checking-a-fit) |

The test is not available for `inefficiency="truncated-normal"`.

### Efficiency of each firm

```python
efficiency = model.efficiency(X, y)  # exp(-u), between 0 and 1
u = model.get_inefficiency(X, y)  # estimate of u
v = model.get_noise(X, y)  # residual without u
frontier = model.predict(X)  # best achievable ln output

firms["efficiency"] = efficiency
print(firms.sort_values("efficiency").head().round(3))
np.testing.assert_allclose(y, frontier + v - u)
```

A score is an estimate from one noisy observation. Use it to compare groups or to
find candidates for a closer look, and not as an exact measurement of one firm.

The score is `exp(-E[u])`, with the expected `u` of the firm given its residual.
Other programs can use another definition, for example `E[exp(-u)]`, see
[the FAQ](faq.md#why-does-another-program-report-other-efficiencies).

New observations work the same way, with `ParametricSFA`, `CorrectedOLS`,
`StoNED` and `NNFrontierSFA`.

## Choose the frontier and the distribution

| Choice | Options | Start with |
|---|---|---|
| `frontier` | `"cobb-douglas"`, `"translog"` | `"translog"`, see [which model](benchmarks.md) |
| `inefficiency` | `"half-normal"`, `"exponential"`, `"truncated-normal"` | `"half-normal"` |

Compare fits on the same data with AIC or BIC (lower is better):

```python
for frontier_name in ("cobb-douglas", "translog"):
    for distribution in ("half-normal", "exponential", "truncated-normal"):
        fit = ParametricSFA(frontier=frontier_name, inefficiency=distribution)
        result = fit.fit(X, y).summary()
        print(
            f"{frontier_name:13s} {distribution:16s} "
            f"AIC {result.aic:7.1f}  BIC {result.bic:7.1f}"
        )
```

- Compare only fits with the same `y` and the same rows.
- `CorrectedOLS`, `KernelSFA`, `StoNED` and `BARTFrontierSFA` report `nan`,
  because AIC and BIC are not defined for them.
- `NNFrontierSFA` reports numbers that count every network weight. Do not compare
  them with those of `ParametricSFA`.
- The truncated normal estimates one more parameter, `mu_`, which is imprecise in
  small samples. With much noise the efficiencies can be far off. Compare with a
  half-normal fit: a clearly smaller `sigma_v_` is a warning sign.

## Cost frontier

Set `cost=True`. `y` is the logarithm of cost, and `X` holds output quantities
and input prices. The library does not impose that cost doubles when all prices
double. To impose it, divide cost and the other prices by one price before you
take logarithms:

```python
rng = np.random.default_rng(0)
n = 300
output = rng.uniform(1, 10, n)
wage = rng.uniform(1, 3, n)
rent = rng.uniform(1, 3, n)
log_cost = (
    1.0
    + 0.9 * np.log(output)
    + 0.6 * np.log(wage)
    + 0.4 * np.log(rent)
    + rng.normal(0, 0.1, n)  # noise
    + np.abs(rng.normal(0, 0.3, n))  # inefficiency raises cost
)

X_cost = pd.DataFrame({"output": output, "wage_over_rent": wage / rent})
y_cost = log_cost - np.log(rent)
cost_model = ParametricSFA(cost=True).fit(X_cost, y_cost)
print(cost_model.coef_table().round(3))
print(cost_model.efficiency(X_cost, y_cost)[:5].round(3))
```

If you forget `cost=True`, the model looks for inefficiency on the wrong side and
usually finds none.

## Checking a fit

`coef_table` and `inefficiency_test` warn when their numbers are not reliable.
`fit` of `NNFrontierSFA` and `BARTFrontierSFA` warns too.

| Warning | Meaning | What to do |
|---|---|---|
| found no inefficiency | the estimate of `sigma_u` is zero; all efficiencies are close to 1; standard errors are those of least squares | see [the FAQ](faq.md#why-are-all-efficiencies-close-to-1) |
| inputs are collinear | coefficients are not unique; standard errors are `nan` | drop or combine columns |
| sigma_v is almost zero | all deviations count as inefficiency; standard errors and test are `nan` | check for outliers and for output computed from the inputs; try another distribution |
| not at a clear maximum | the optimiser did not reach a clear maximum | raise `max_iter`; simplify the frontier; use more data |
| mu / sigma_u is at its limit | `mu` is not identified | fit `"exponential"` and `"half-normal"` and compare their AIC, see [below](#mu-at-its-limit) |
| almost no noise (`NNFrontierSFA`) | the network follows the noise | raise `finetune_penalty`; use more data |
| have not converged (`BARTFrontierSFA`) | MCMC chains disagree | raise `n_tune` and `n_draws` |
| single chain (`BARTFrontierSFA`) | convergence cannot be checked | use `n_chains` of 2 or more |

`ParametricSFA.fit` warns only if there are not more observations than
parameters, so call `coef_table()` and `inefficiency_test()` after it.

### mu at its limit

When `mu_ / sigma_u_` reaches its lower limit of -10, the truncated normal is
close to an exponential distribution. This is often a sign that inefficiency
is exponential, and then a half-normal fit gives efficiencies that are too low.
Fit both simpler distributions. At this limit the exponential nearly always has
the lower AIC, so look at the size of the difference: below about 4, the data do
not decide, and you should report both.

```python
skewed = simulate_sfa(
    n_obs=300,
    n_inputs=2,
    inefficiency_dist="exponential",
    sigma_v=0.1,
    sigma_u=0.3,
    seed=0,
)
fits = {
    name: ParametricSFA(inefficiency=name).fit(skewed.X, skewed.y)
    for name in ("truncated-normal", "half-normal", "exponential")
}
truncated = fits["truncated-normal"]
assert truncated.mu_ / truncated.sigma_u_ < -9.9
aic = {name: fit.summary().aic for name, fit in fits.items()}
assert aic["exponential"] < aic["half-normal"] - 10
```

## A baseline without an optimiser

`CorrectedOLS` fits the same frontiers by least squares and then shifts the
intercept. Use it to check a maximum likelihood fit, or to reproduce a study that
used COLS or MOLS.

```python
from ml_sfa.models import CorrectedOLS

likelihood = ParametricSFA().fit(X, y).efficiency(X, y)
moments = CorrectedOLS().fit(X, y).efficiency(X, y)
no_noise = CorrectedOLS(inefficiency=None).fit(X, y).efficiency(X, y)
assert abs(moments.mean() - likelihood.mean()) < 0.05
assert no_noise.mean() < likelihood.mean() - 0.1
```

- With a distribution, the shift is the mean inefficiency, estimated from the
  moments of the residuals. The efficiencies are often close to those of maximum
  likelihood. If they are not, look for outliers and compare the distributions.
- With `inefficiency=None`, the best firm defines the frontier and there is no
  noise. The efficiencies are then too low if the data have noise, and one outlier
  changes all of them.
- There are no standard errors, and AIC and BIC are `nan`.

`fit` warns if the moments leave no inefficiency or no noise. See the
[API reference](api.md#correctedols) for the names COLS and MOLS.

## Models with extras

| Model | Frontier | Predicts new data | Extra |
|---|---|---|---|
| `KernelSFA` | local Cobb-Douglas | no | none |
| `StoNED` | increasing and concave, no functional form | yes, inside the range of the training data | `pip install "ml-sfa[stoned]"` |
| `NNFrontierSFA` | neural network | yes | `pip install "ml-sfa[nn]"` |
| `BARTFrontierSFA` | sum of trees, with credible intervals | no | `pip install "ml-sfa[bart]"` |

[Which model should I use?](benchmarks.md) compares them.

### KernelSFA

No extra is needed. It returns results for the training data only.

```python
from ml_sfa.models import KernelSFA

X_part, y_part = X[:100], y[:100]  # it fits one model per observation
kernel = KernelSFA(seed=0).fit(X_part, y_part)
print(kernel.bandwidth_)
print(kernel.efficiency(X_part, y_part)[:5].round(3))
```

```python raises NotImplementedError
kernel.predict(X_part * 1.1)  # new inputs
```

### StoNED

Needs the `stoned` extra. Use it if you can defend the shape of the frontier, but
not a formula: more input never reduces output, and each further unit adds less.

```python clarabel
import warnings

import numpy as np

from ml_sfa.data import simulate_sfa
from ml_sfa.models import StoNED

data = simulate_sfa(n_obs=100, n_inputs=2, sigma_v=0.15, sigma_u=0.3, seed=0)
model = StoNED().fit(data.X, data.y)
print(model.sigma_v_, model.sigma_u_)
print(model.efficiency(data.X, data.y)[:5].round(3))

# With constant returns to scale, twice the inputs give twice the output.
constant = StoNED(returns_to_scale="constant").fit(data.X, data.y)
gain = constant.predict(2.0 * data.X) - constant.predict(data.X)
np.testing.assert_allclose(np.exp(gain), 2.0, rtol=1e-4)

# No combination of the data has as little input as this one.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    outside = model.predict(data.X.min(axis=0, keepdims=True) / 2.0)
assert np.isnan(outside).all()
assert "not defined for 1 of 1 rows" in str(caught[0].message)
```

It has the same warnings as `CorrectedOLS` when the residuals leave no
inefficiency or no noise. Above 500 observations it warns that the fit takes long:
a fit with 1000 observations took 3 to 5 minutes.

### NNFrontierSFA

Needs the `nn` extra. This example is small to run fast; keep the defaults for
real work.

```python torch
from ml_sfa.data import simulate_sfa
from ml_sfa.models import NNFrontierSFA

data = simulate_sfa(n_obs=100, n_inputs=2, seed=0)
network = NNFrontierSFA(
    hidden_dims=[8], pretrain_epochs=100, finetune_epochs=40, n_inits=1, seed=0
)
network.fit(data.X, data.y)
print(network.efficiency(data.X, data.y)[:5].round(3))
print(network.predict(data.X[:3] * 1.1).round(3))  # new inputs work
```

By default the frontier does not decrease in any column of `X`
(`monotonic=True`).

### BARTFrontierSFA

Needs the `bart` extra. This example draws far too few samples, on purpose, so
that it runs fast and shows the convergence warning. Keep the defaults for real
work.

```python pymc
import warnings

from ml_sfa.data import simulate_sfa
from ml_sfa.models import BARTFrontierSFA

data = simulate_sfa(n_obs=40, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=1)
bart = BARTFrontierSFA(n_trees=10, n_draws=20, n_tune=20, n_chains=2, seed=0)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bart.fit(data.X, data.y)
assert bart.max_rhat_ > 1.05
assert any("have not converged" in str(w.message) for w in caught)

lower, upper = bart.credible_interval(data.X, data.y)  # 95% by default
efficiency = bart.efficiency(data.X, data.y)
print(efficiency[:3].round(2), lower[:3].round(2), upper[:3].round(2))

try:
    bart.predict(data.X * 1.1)
except NotImplementedError as error:
    print(error)
else:
    raise AssertionError("predict accepted new inputs")
```

## Compare models by simulation

`simulate_sfa` knows the true efficiency, so you can measure how well a model
recovers it. Choose a sample size, noise and inefficiency that resemble your data.

```python
from ml_sfa.evaluation import compare_models, results_to_dataframe

data = simulate_sfa(
    n_obs=300,
    n_inputs=2,
    frontier_type="translog",
    sigma_v=0.15,
    sigma_u=0.3,
    seed=0,
)
results = compare_models(
    {
        "Cobb-Douglas": ParametricSFA(frontier="cobb-douglas"),
        "Translog": ParametricSFA(frontier="translog"),
    },
    data,
)
print(results_to_dataframe(results)[["model", "rmse_te", "rank_corr"]].round(3))
```

One data set says little. Repeat with several seeds, or use `run_benchmark`:

```python
from ml_sfa.evaluation import run_benchmark

table = run_benchmark(
    {"Translog": {"class": ParametricSFA, "kwargs": {"frontier": "translog"}}},
    [{"n_obs": 200, "seed": seed} for seed in range(5)],
)
print(table[["model", "dgp_seed", "rmse_te"]].round(3))
```

## Reproducibility

| Model | Randomness |
|---|---|
| `ParametricSFA`, `CorrectedOLS`, `StoNED` | none; the same data give the same result |
| `KernelSFA`, `NNFrontierSFA` | set `seed` |
| `BARTFrontierSFA` | set `seed`; the result is the same in one environment, unless other threads use the NumPy global random generator during `fit` |

```python
first = KernelSFA(seed=0).fit(X_part, y_part).predict(X_part)
second = KernelSFA(seed=0).fit(X_part, y_part).predict(X_part)
np.testing.assert_array_equal(first, second)
```

Record the version of the package (`ml_sfa.__version__`) with your results,
because numerical results can change between versions.

## Limitations

The [known limitations](../README.md#known-limitations) in the README apply. In
particular, there are no panel data models, and only `ParametricSFA` has standard
errors.
