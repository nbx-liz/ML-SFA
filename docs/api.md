# API reference

The public names are in `ml_sfa.models`, `ml_sfa.data` and `ml_sfa.evaluation`.
The package root exports only the version.

See also the [user guide](guide.md) and the [FAQ](faq.md).

```python
from ml_sfa import __version__
from ml_sfa.data import SFADataset, simulate_sfa
from ml_sfa.evaluation import compare_models, results_to_dataframe
from ml_sfa.models import CorrectedOLS, KernelSFA, ParametricSFA

print(__version__)
```

## Conventions

These hold for all estimators.

| Item | Meaning |
|---|---|
| `X` | inputs, shape `(n_samples, n_features)`, finite numbers |
| `y` | **logarithm** of output, or of cost with `cost=True`; shape `(n_samples,)` |
| frontier | value of `predict`, on the scale of `y` |
| production | `y = frontier + v - u` |
| cost | `y = frontier + v + u` |
| `v`, `u` | noise (`get_noise`) and inefficiency `u >= 0` (`get_inefficiency`) |
| efficiency | `efficiency` returns a value between 0 and 1; 1 is on the frontier |
| columns | as in `fit`. After `fit` on a data frame, a later data frame must have the same column names in the same order |

`fit` returns the estimator. Calling another method before `fit` raises
`sklearn.exceptions.NotFittedError`. All warnings of this library are
`UserWarning`.

Methods after `fit` check their data and raise `ValueError` if `X` has another
number of columns or other column names than in `fit`, if `X` or `y` has NaN or
infinity, or if `y` does not have one value per row of `X`. As in `fit`, a `y`
of one column is flattened with a warning. `X` without rows raises `ValueError`;
sparse `X`, a single number as `y`, and column names of which only some are
strings raise `TypeError`.

Names can only be compared between two data frames, and not between a polars and
a PyArrow one. If only one of `fit` and the later call gets a data frame, columns
are matched by position. scikit-learn warns then if the names are strings, but
not for polars.

## ml_sfa.models

Three models need an extra: `StoNED` (`pip install "ml-sfa[stoned]"`),
`NNFrontierSFA` (`pip install "ml-sfa[nn]"`) and `BARTFrontierSFA`
(`pip install "ml-sfa[bart]"`). Their modules are imported only when you ask for
the name.

### ParametricSFA

Cobb-Douglas or translog frontier, estimated by maximum likelihood.

```python signature
ParametricSFA(
    frontier="cobb-douglas",
    inefficiency="half-normal",
    *,
    cost=False,
    max_iter=1000,
    tol=1e-10,
)
ParametricSFA.fit(X, y)
ParametricSFA.predict(X)
ParametricSFA.efficiency(X, y)
ParametricSFA.get_inefficiency(X, y)
ParametricSFA.get_noise(X, y)
ParametricSFA.log_likelihood()
ParametricSFA.summary()
ParametricSFA.coef_table(alpha=0.05)
ParametricSFA.inefficiency_test()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `frontier` | str | `"cobb-douglas"` | `"cobb-douglas"` or `"translog"` |
| `inefficiency` | str | `"half-normal"` | `"half-normal"`, `"truncated-normal"` or `"exponential"` |
| `cost` | bool | `False` | cost frontier instead of production frontier |
| `max_iter` | int | `1000` | largest number of iterations of the optimiser |
| `tol` | float | `1e-10` | smallest relative change of the likelihood of the standardised data |

`X` must be strictly positive. The model takes the logarithm itself.

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `coef_` | coefficients of the frontier in the logarithms of the inputs |
| `coef_names_` | their names: `const`, `ln_x1`, `0.5*ln_x1^2`, `ln_x1*ln_x2`. With a data frame, the column names replace `x1`, `x2` |
| `sigma_v_` | standard deviation of the noise |
| `sigma_u_` | scale of the inefficiency distribution |
| `mu_` | location before truncation; only with `"truncated-normal"`. `mu_ / sigma_u_` is limited to [-10, 10] |
| `log_likelihood_` | maximised log-likelihood |
| `n_features_in_` | number of inputs |
| `feature_names_in_` | column names; only if `X` was a data frame with string names |
| `is_fitted_` | `True` |

Methods:

- `predict` returns the frontier for any positive inputs.
- `efficiency` and `get_inefficiency` use the conditional mean of `u`
  (Jondrow et al., 1982); `efficiency` is its `exp(-u)`.
- `get_noise` returns the residual without the estimated inefficiency.
- `summary` returns an [`SFASummary`](#sfasummary).
- `coef_table` returns a data frame with one row per coefficient and the columns
  `estimate`, `std_error`, `z`, `p_value`, `ci_lower`, `ci_upper`. The limits
  have the level `1 - alpha`.
- `inefficiency_test` returns an [`InefficiencyTest`](#inefficiencytest), a
  likelihood ratio test of "no inefficiency".

Errors:

| Error | When |
|---|---|
| `ValueError` | `X` has a value of zero or below; in `fit`, `X` or `y` has NaN or infinity, or a wrong shape; unknown `frontier` or `inefficiency` (in `fit`); `alpha` outside (0, 1); data that do not fit those of `fit` ([conventions](#conventions)) |
| `NotImplementedError` | `inefficiency_test` with `"truncated-normal"` |

Warnings of `coef_table` and `inefficiency_test`:

| Message contains | Standard errors | Test |
|---|---|---|
| `found no inefficiency` | those of least squares | no warning: statistic 0, p value 1 |
| `collinear` | `nan` | valid, no warning |
| `sigma_v is almost zero` | `nan` | `nan`, with the warning |
| `not at a clear maximum` | `nan` | `nan`, with the warning |
| `mu / sigma_u is at its limit` | `nan` | not available |

`fit` warns (`UserWarning`, `more observations`) if there are not more
observations than parameters.

### CorrectedOLS

Least squares with a shifted intercept: a simple baseline without an optimiser.

```python signature
CorrectedOLS(
    frontier="cobb-douglas",
    inefficiency="half-normal",
    *,
    cost=False,
)
CorrectedOLS.fit(X, y)
CorrectedOLS.predict(X)
CorrectedOLS.efficiency(X, y)
CorrectedOLS.get_inefficiency(X, y)
CorrectedOLS.get_noise(X, y)
CorrectedOLS.log_likelihood()
CorrectedOLS.summary()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `frontier` | str | `"cobb-douglas"` | `"cobb-douglas"` or `"translog"` |
| `inefficiency` | str or None | `"half-normal"` | `"half-normal"`, `"exponential"` or `None`, see below |
| `cost` | bool | `False` | cost frontier instead of production frontier |

| `inefficiency` | Shift of the intercept | Noise |
|---|---|---|
| a distribution | the mean inefficiency, from the second and third moments of the residuals | yes |
| `None` | the largest residual; with `cost=True` the smallest | none: every distance to the frontier is inefficiency |

Both variants are called COLS (corrected) or MOLS (modified ordinary least
squares), but authors use the two names in opposite ways. Olson, Schmidt and
Waldman (1980) call the first one COLS; Greene (2008) gives this name to the
second one.

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `coef_`, `coef_names_` | as for [`ParametricSFA`](#parametricsfa); all but the constant are those of least squares |
| `sigma_v_` | standard deviation of the noise; 0 with `None` |
| `sigma_u_` | scale of the inefficiency distribution; `nan` with `None` |
| `log_likelihood_` | log-likelihood at these estimates. It is not the maximum. `nan` if `sigma_v_` is 0 |
| `n_features_in_`, `is_fitted_` | number of inputs; `True` |
| `feature_names_in_` | column names of a data frame |

Methods:

- `predict` returns the frontier for any positive inputs.
- `efficiency` and `get_inefficiency` use the conditional mean of `u`, as
  `ParametricSFA` does. If `sigma_v_` is 0, `u` is the distance to the frontier,
  and 0 for observations beyond it.
- `summary` reports `nan` for AIC and BIC, because the likelihood is not
  maximised. With `None`, `inefficiency_dist` is `"none"`.

Errors and warnings:

| Kind | When |
|---|---|
| `ValueError` | unknown `frontier` or `inefficiency`, also `"truncated-normal"` (in `fit`); `X` of zero or below; in `fit`, NaN or infinity, or a wrong shape; data that do not fit those of `fit` ([conventions](#conventions)) |
| warning `found no inefficiency` | the residuals are skewed in the wrong direction. `sigma_u_` is 0 and all efficiencies are 1 |
| warning `found no noise` | the residuals are more skewed than the distribution allows, often from outliers. `sigma_v_` is 0 |
| warning `fits the data exactly` | with a distribution: the output is computed from the inputs. All efficiencies are 1 |
| warning `more observations` | there are not more observations than parameters |

### KernelSFA

Local Cobb-Douglas frontier: one kernel-weighted likelihood per observation, on
the logarithms of the inputs.

```python signature
KernelSFA(
    inefficiency="half-normal",
    *,
    cost=False,
    bandwidth="auto",
    kernel="gaussian",
    seed=None,
)
KernelSFA.fit(X, y)
KernelSFA.predict(X)
KernelSFA.efficiency(X, y)
KernelSFA.get_inefficiency(X, y)
KernelSFA.get_noise(X, y)
KernelSFA.log_likelihood()
KernelSFA.summary()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `inefficiency` | str | `"half-normal"` | only `"half-normal"` |
| `cost` | bool | `False` | cost frontier |
| `bandwidth` | float or str | `"auto"` | in units of `ln X`. `"auto"`: the widest of 1 to 4.5 times Scott's rule that predicts `y` not clearly worse than the best. `"scott"`: the rule itself. A positive number: used for every input |
| `kernel` | str | `"gaussian"` | only `"gaussian"` |
| `seed` | int or None | `None` | seed of the small random shift of the starting values |

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `bandwidth_` | bandwidth of each input |
| `sigma_v_`, `sigma_u_` | medians of the local estimates |
| `log_likelihood_` | sum of the local weighted log-likelihoods; not the likelihood of a model |
| `n_features_in_`, `is_fitted_` | number of inputs; `True` |
| `feature_names_in_` | column names of a data frame |

Methods:

- `predict` returns the frontier **for the training inputs only**.
- `efficiency`, `get_inefficiency` and `get_noise` need the training `X`. They
  accept another `y` for the same `X`.
- `summary` reports `nan` for AIC and BIC.

Errors:

| Error | When |
|---|---|
| `ValueError` | unsupported `inefficiency`, `kernel` or `bandwidth` (in `fit`); `X` of zero or below; in `fit`, NaN or infinity, or a wrong shape; data that do not fit those of `fit` ([conventions](#conventions)) |
| `NotImplementedError` | `X` other than the training inputs |

### StoNED

Stochastic nonparametric envelopment of data (Kuosmanen and Kortelainen, 2012): a
frontier with a shape instead of a functional form. For output it is increasing
and concave in the inputs, for cost increasing and convex. Inefficiency is
half-normal. Needs the `stoned` extra.

```python signature
StoNED(
    *,
    cost=False,
    returns_to_scale="variable",
    method="moments",
)
StoNED.fit(X, y)
StoNED.predict(X)
StoNED.efficiency(X, y)
StoNED.get_inefficiency(X, y)
StoNED.get_noise(X, y)
StoNED.log_likelihood()
StoNED.summary()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `cost` | bool | `False` | cost frontier; `X` then holds the outputs |
| `returns_to_scale` | str | `"variable"` | `"variable"` or `"constant"`. With constant returns, twice the inputs give twice the output |
| `method` | str | `"moments"` | how noise and inefficiency are separated: by the `"moments"` of the residuals, as in [`CorrectedOLS`](#correctedols), or by `"quasi-likelihood"` (Fan, Li and Weersink, 1996) |

`X` must be strictly positive. Do not take the logarithm.

The model first fits the average output by least squares under the shape
constraints. The frontier is this function times a constant, which follows from
the mean inefficiency. Rows with equal inputs have the same frontier value.

Almost equal inputs, with differences of about 0.1% or less, need care. The
constraints allow the frontier to jump between them, mostly at the edge of the
data. There, `predict` is less accurate for inputs that are not in the training
data. With differences of about 0.01% or less, or if all inputs span only 0.1%,
the fit still has the required shape but can miss the least squares optimum, and
in rare cases the solver finds no solution. Rounding almost equal inputs to the
same value avoids these problems.

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `sigma_v_` | standard deviation of the noise |
| `sigma_u_` | scale of the half-normal inefficiency |
| `n_features_in_`, `is_fitted_` | number of inputs; `True` |
| `feature_names_in_` | column names of a data frame |

Methods:

- `predict` returns the frontier for any inputs where it is defined. Between the
  training data it is not unique; this is the smallest one that fits the
  estimates, and the largest one for cost. With variable returns, it does not
  exist if an input is below those of all combinations of the training data (for
  cost: an output above them). The result is then `nan`, with a warning.
  Rows of the training data get their fitted values if their inputs agree to
  within a relative difference of 1e-7, as after a conversion to `float32`. If you
  round inputs more, for example in a file, rows at the edge of the data can get
  `nan`. Round them before `fit` instead.
- `efficiency` and `get_inefficiency` use the conditional mean of `u`, as
  `ParametricSFA` does, and are `nan` where `predict` is.
- `log_likelihood` and, in `summary`, AIC and BIC are `nan`. `n_params` counts the
  coefficients of one hyperplane per observation; most of them are not free.

Errors and warnings:

| Kind | When |
|---|---|
| `ImportError` | the extra is not installed |
| `ValueError` | unknown `returns_to_scale` or `method` (in `fit`); `X` of zero or below; in `fit`, NaN or infinity, or a wrong shape; data that do not fit those of `fit` ([conventions](#conventions)) |
| `RuntimeError` | the solver finds no solution |
| warning `can take minutes or hours` | more than 500 observations, see the [fit times](benchmarks.md#fit-time) |
| warning `found no inefficiency` | the residuals are skewed in the wrong direction. `sigma_u_` is 0 and all efficiencies are 1 |
| warning `found no noise` | only with `"moments"`: the residuals are more skewed than the distribution allows. `sigma_v_` is 0 |
| warning `fits the data exactly` | the output is computed from the inputs. All efficiencies are 1 |
| warning `not defined for` | `predict` returned `nan` for some rows |

### NNFrontierSFA

Neural network frontier and error decomposition, estimated together. Needs the
`nn` extra.

```python signature
NNFrontierSFA(
    inefficiency="half-normal",
    *,
    cost=False,
    hidden_dims=None,
    monotonic=True,
    pretrain_epochs=200,
    finetune_epochs=100,
    pretrain_lr=0.001,
    weight_decay=0.0001,
    finetune_penalty=None,
    n_inits=5,
    seed=None,
)
NNFrontierSFA.fit(X, y)
NNFrontierSFA.predict(X)
NNFrontierSFA.efficiency(X, y)
NNFrontierSFA.get_inefficiency(X, y)
NNFrontierSFA.get_noise(X, y)
NNFrontierSFA.log_likelihood()
NNFrontierSFA.summary()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `inefficiency` | str | `"half-normal"` | `"half-normal"`, `"truncated-normal"` or `"exponential"` |
| `cost` | bool | `False` | cost frontier |
| `hidden_dims` | list of int or None | `None` | widths of the hidden layers; `None` means `[64, 32]` |
| `monotonic` | bool | `True` | frontier does not decrease in any column of `X` |
| `pretrain_epochs` | int | `200` | epochs of least squares training (Adam) |
| `finetune_epochs` | int | `100` | largest number of likelihood epochs (L-BFGS); starts are compared after 20 |
| `pretrain_lr` | float | `0.001` | learning rate of the pre-training |
| `weight_decay` | float | `0.0001` | L2 penalty of the pre-training |
| `finetune_penalty` | float or None | `None` | penalty on the squared weights in the likelihood training; `None` means 0.3 if `monotonic`, else 1.0 |
| `n_inits` | int | `5` | number of random starts |
| `seed` | int or None | `None` | seed of the starts |

`X` is used as it is, not as logarithms. It is standardised internally, so zero
and negative values are accepted.

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `sigma_v_`, `sigma_u_` | scales of noise and inefficiency |
| `mu_` | location before truncation; only with `"truncated-normal"` |
| `log_likelihood_` | log-likelihood without the penalty |
| `n_features_in_`, `is_fitted_` | number of inputs; `True` |
| `feature_names_in_` | column names of a data frame |

Methods:

- `predict` returns the frontier for new inputs too.
- `summary` computes AIC and BIC with the number of network weights, although
  the fit is penalised. Do not compare them with those of `ParametricSFA`.

Errors and warnings:

| Kind | When |
|---|---|
| `ValueError` | `n_inits < 1`; `finetune_penalty` negative or not finite; unknown `inefficiency`; in `fit`, NaN or infinity, or a wrong shape; data that do not fit those of `fit` ([conventions](#conventions)) |
| `RuntimeError` | no start gives a finite likelihood |
| `UserWarning` (`almost no noise`) | `sigma_v_` is below 1% of `sigma_u_` |

### BARTFrontierSFA

Bayesian additive regression trees, estimated by MCMC. Needs the `bart` extra.

```python signature
BARTFrontierSFA(
    inefficiency="half-normal",
    *,
    cost=False,
    n_trees=50,
    n_draws=1000,
    n_tune=1000,
    n_chains=4,
    seed=None,
)
BARTFrontierSFA.fit(X, y)
BARTFrontierSFA.predict(X)
BARTFrontierSFA.efficiency(X, y)
BARTFrontierSFA.get_inefficiency(X, y)
BARTFrontierSFA.get_noise(X, y)
BARTFrontierSFA.log_likelihood()
BARTFrontierSFA.summary()
BARTFrontierSFA.credible_interval(X, y, *, alpha=0.05)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `inefficiency` | str | `"half-normal"` | `"half-normal"` or `"exponential"` |
| `cost` | bool | `False` | cost frontier |
| `n_trees` | int | `50` | number of trees |
| `n_draws` | int | `1000` | posterior draws per chain |
| `n_tune` | int | `1000` | tuning steps per chain |
| `n_chains` | int | `4` | chains; at least 2 to check convergence |
| `seed` | int or None | `None` | same seed, data and parameters give the same result in one environment |

`X` is used as it is, not as logarithms.

Attributes after `fit`:

| Attribute | Meaning |
|---|---|
| `max_rhat_` | largest R-hat over the two scales and the frontier values; `nan` with one chain |
| `sigma_v_`, `sigma_u_` | posterior means |
| `log_likelihood_` | value at the posterior means; not a marginal likelihood |
| `n_features_in_`, `is_fitted_` | number of inputs; `True` |
| `feature_names_in_` | column names of a data frame |

Methods:

- `predict` returns the posterior mean of the frontier **for the training inputs
  only**.
- `efficiency` and `get_inefficiency` return posterior means for the training
  data. For the training `X` with another `y`, they use the conditional mean of
  `u` at the posterior means. For another `X`, they raise.
- `credible_interval` returns `(lower, upper)` of the efficiency of each
  observation, with the level `1 - alpha`, for the training data only.
- `summary` reports `nan` for AIC and BIC. `n_params` is `n_trees + 2`.

The training inputs are recognised with a relative tolerance of `1e-5`, so
that their units do not matter. The training output is recognised with a
tolerance of `1e-5` of its standard deviation, plus rounding.

Errors and warnings:

| Kind | When |
|---|---|
| `ValueError` | unsupported `inefficiency`; `alpha` outside (0, 1); in `fit`, NaN or infinity, or a wrong shape; data that do not fit those of `fit` ([conventions](#conventions)) |
| `NotImplementedError` | other data than described above |
| `UserWarning` (`have not converged`) | R-hat above 1.05 |
| `UserWarning` (`single chain`) | `n_chains=1` |

### BaseSFAEstimator

Abstract base class of the estimators, a scikit-learn `BaseEstimator`, so that
`get_params`, `set_params` and `sklearn.base.clone` work. It has no `score`
method. To write a subclass, see [adding a model](add-model.md).

```python signature
BaseSFAEstimator(frontier="cobb-douglas", inefficiency="half-normal", *, cost=False)
BaseSFAEstimator.fit(X, y)
BaseSFAEstimator.predict(X)
BaseSFAEstimator.efficiency(X, y)
BaseSFAEstimator.get_inefficiency(X, y)
BaseSFAEstimator.get_noise(X, y)
BaseSFAEstimator.log_likelihood()
BaseSFAEstimator.summary()
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `frontier` | str | `"cobb-douglas"` | functional form of the frontier |
| `inefficiency` | str | `"half-normal"` | distribution of `u` |
| `cost` | bool | `False` | cost frontier |

All methods listed above are abstract. The class itself cannot be instantiated.

### SFASummary

Frozen dataclass that `summary()` returns.

```python signature
SFASummary(
    n_obs,
    n_params,
    log_likelihood,
    aic,
    bic,
    sigma_v,
    sigma_u,
    mean_efficiency,
    frontier_type,
    inefficiency_dist,
)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `n_obs` | int | required | observations used in `fit` |
| `n_params` | int | required | number of parameters (see each estimator; for `KernelSFA`, observations times (inputs + 3)) |
| `log_likelihood` | float | required | log-likelihood |
| `aic` | float | required | Akaike criterion; `nan` if not defined |
| `bic` | float | required | Bayesian criterion; `nan` if not defined |
| `sigma_v` | float | required | scale of the noise |
| `sigma_u` | float | required | scale of the inefficiency |
| `mean_efficiency` | float | required | mean efficiency of the training data |
| `frontier_type` | str | required | `frontier`, `"kernel"`, `"nn"` or `"bart"` |
| `inefficiency_dist` | str | required | `inefficiency` |

### InefficiencyTest

Frozen dataclass that `ParametricSFA.inefficiency_test()` returns.

```python signature
InefficiencyTest(statistic, p_value)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `statistic` | float | required | twice the gain in log-likelihood over the model without inefficiency |
| `p_value` | float | required | from the 50:50 mixture of chi-squared distributions with 0 and 1 degrees of freedom (Coelli, 1995). Small: the data show inefficiency |

## ml_sfa.data

### simulate_sfa

Simulate data with known efficiency.

```python signature
simulate_sfa(
    n_obs=500,
    n_inputs=3,
    frontier_type="cobb-douglas",
    inefficiency_dist="half-normal",
    sigma_v=0.1,
    sigma_u=0.2,
    seed=42,
    cost=False,
)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `n_obs` | int | `500` | observations |
| `n_inputs` | int | `3` | inputs, uniform on [1, 10] |
| `frontier_type` | str | `"cobb-douglas"` | `"cobb-douglas"`, `"translog"` or `"nonlinear"` (powers of the inputs and a sine term) |
| `inefficiency_dist` | str | `"half-normal"` | `"half-normal"`, `"truncated-normal"` or `"exponential"`. The truncated normal has location 0, so it is the half-normal distribution |
| `sigma_v` | float | `0.1` | standard deviation of the noise |
| `sigma_u` | float | `0.2` | scale of the inefficiency |
| `seed` | int | `42` | random seed |
| `cost` | bool | `False` | `y = frontier + v + u` instead of `frontier + v - u` |

Returns an [`SFADataset`](#sfadataset). Raises `ValueError` for an unknown
`frontier_type` or `inefficiency_dist`.

### SFADataset

Frozen dataclass with simulated data and the truth.

```python signature
SFADataset(
    X,
    y,
    te,
    u,
    v,
    beta,
    frontier_type,
    inefficiency_dist,
    sigma_v,
    sigma_u,
    n_obs,
    n_inputs,
    cost=False,
)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `X` | array | required | inputs, `(n_obs, n_inputs)` |
| `y` | array | required | logarithm of output or cost |
| `te` | array | required | true efficiency `exp(-u)` |
| `u` | array | required | true inefficiency |
| `v` | array | required | true noise |
| `beta` | array | required | true coefficients |
| `frontier_type` | str | required | frontier used |
| `inefficiency_dist` | str | required | distribution used |
| `sigma_v` | float | required | noise scale used |
| `sigma_u` | float | required | inefficiency scale used |
| `n_obs` | int | required | observations |
| `n_inputs` | int | required | inputs |
| `cost` | bool | `False` | cost data |

## ml_sfa.evaluation

### compare_models

Fit copies of several estimators on one simulated data set and measure them
against the truth. The estimators you pass stay unfitted. Set `cost=True` on the
estimators yourself for cost data.

```python signature
compare_models(models, dataset)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `models` | dict | required | name to unfitted estimator |
| `dataset` | SFADataset | required | simulated data |

Returns a list of [`ComparisonResult`](#comparisonresult) in the order of
`models`. Errors and warnings of a fit are not caught.

### run_benchmark

`compare_models` on several simulated scenarios.

```python signature
run_benchmark(model_factories, dgp_configs)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `model_factories` | dict | required | name to `{"class": estimator class, "kwargs": {...}}`; `kwargs` may be left out |
| `dgp_configs` | list of dict | required | keyword arguments of `simulate_sfa`, one dict per scenario |

Returns a data frame as from `results_to_dataframe`, with one more column
`dgp_<name>` for each argument of the scenario. It is empty without scenarios.
Raises `ValueError` if an entry has no `"class"`.

### results_to_dataframe

```python signature
results_to_dataframe(results)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `results` | list of ComparisonResult | required | results of `compare_models` |

Returns a data frame with the columns `model`, `rmse_te`, `rank_corr`,
`frontier_mse`, `mean_efficiency`, `sigma_v`, `sigma_u`, `log_likelihood` and
`elapsed_s`.

### ComparisonResult

Frozen dataclass with the result of one model.

```python signature
ComparisonResult(
    model_name,
    rmse_te,
    rank_corr,
    frontier_mse,
    mean_efficiency,
    sigma_v,
    sigma_u,
    log_likelihood,
    elapsed_seconds,
)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `model_name` | str | required | name given in `models` |
| `rmse_te` | float | required | root mean squared error of the efficiency |
| `rank_corr` | float | required | Spearman correlation of estimated and true efficiency |
| `frontier_mse` | float | required | mean squared error of the frontier |
| `mean_efficiency` | float | required | mean estimated efficiency |
| `sigma_v` | float | required | estimated noise scale |
| `sigma_u` | float | required | estimated inefficiency scale |
| `log_likelihood` | float | required | log-likelihood |
| `elapsed_seconds` | float | required | wall-clock time of `fit` |

### aic

`-2 * log_likelihood + 2 * n_params`; lower is better.

```python signature
aic(log_likelihood, n_params)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `log_likelihood` | float | required | log-likelihood |
| `n_params` | int | required | number of parameters |

### bic

`-2 * log_likelihood + n_params * log(n_obs)`; lower is better.

```python signature
bic(log_likelihood, n_params, n_obs)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `log_likelihood` | float | required | log-likelihood |
| `n_params` | int | required | number of parameters |
| `n_obs` | int | required | number of observations |

### rmse_efficiency

Root mean squared error. The four functions from here on take arrays and raise
`ValueError` if they are empty or differ in length.

```python signature
rmse_efficiency(true_te, pred_te)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `true_te` | array | required | true efficiency |
| `pred_te` | array | required | estimated efficiency |

### rank_correlation

Spearman rank correlation.

```python signature
rank_correlation(true_te, pred_te)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `true_te` | array | required | true efficiency |
| `pred_te` | array | required | estimated efficiency |

### frontier_mse

Mean squared error of the frontier.

```python signature
frontier_mse(true_frontier, pred_frontier)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `true_frontier` | array | required | true frontier |
| `pred_frontier` | array | required | estimated frontier |

### coverage_rate

Share of the true values inside the limits, both included.

```python signature
coverage_rate(true_values, lower_bound, upper_bound)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `true_values` | array | required | true values |
| `lower_bound` | array | required | lower limits |
| `upper_bound` | array | required | upper limits |

## Examples

```python
data = simulate_sfa(n_obs=200, n_inputs=2, seed=1)
model = ParametricSFA().fit(data.X, data.y)
print(model.summary())

results = compare_models({"Cobb-Douglas": ParametricSFA()}, data)
print(results_to_dataframe(results).round(3))
```
