# ML-SFA

[![CI](https://github.com/nbx-liz/ML-SFA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nbx-liz/ML-SFA/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/ml-sfa.svg)](https://pypi.org/project/ml-sfa/)
[![Python versions](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/nbx-liz/ML-SFA/blob/main/LICENSE)

Stochastic Frontier Analysis (SFA) for Python, with a scikit-learn style API.
It estimates how close each firm, plant or branch operates to the best
achievable output (or lowest cost), and separates inefficiency from random
noise. Classical maximum likelihood models and machine learning frontiers share
one interface.

> **Status: alpha.** The API and numerical results can still change.
> `ParametricSFA` is the recommended model. See
> [Known limitations](#known-limitations) before using the others.

## Installation

Requires Python 3.11 or later.

```bash
pip install ml-sfa          # ParametricSFA, CorrectedOLS and KernelSFA
pip install "ml-sfa[nn]"    # adds NNFrontierSFA (PyTorch)
pip install "ml-sfa[bart]"  # adds BARTFrontierSFA (PyMC)
pip install "ml-sfa[stoned]"  # adds StoNED (Clarabel)
```

## Quick start

```python
from ml_sfa.data import simulate_sfa
from ml_sfa.models import ParametricSFA

# 500 firms, 2 inputs, known true efficiency
data = simulate_sfa(n_obs=500, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=42)

model = ParametricSFA(frontier="cobb-douglas", inefficiency="half-normal")
model.fit(data.X, data.y)

efficiency = model.efficiency(data.X, data.y)  # one value in (0, 1] per firm
summary = model.summary()
print(f"mean efficiency: {summary.mean_efficiency:.3f}")
print(
    f"noise sigma_v={summary.sigma_v:.3f}, inefficiency sigma_u={summary.sigma_u:.3f}"
)

print(model.coef_table())  # estimates, standard errors, p values, 95% intervals
print(model.inefficiency_test())  # small p value: the data show inefficiency
```

**Data format.** `X` holds the inputs in original units. It must be positive for
all models except `NNFrontierSFA` and `BARTFrontierSFA`. No model needs `X` in
logarithms. `y` is the **logarithm** of output. With `cost=True`, `y` is the
logarithm of cost, and `X` holds the output quantities and input prices.

## Models

| Model | Frontier | Extra | Predicts for new data |
|---|---|---|---|
| `ParametricSFA` | Cobb-Douglas or translog, maximum likelihood | none | yes |
| `CorrectedOLS` | Cobb-Douglas or translog, least squares with a shifted intercept (COLS, MOLS) | none | yes |
| `KernelSFA` | local polynomial | none | no |
| `StoNED` | increasing and concave (convex for cost), without a functional form | `stoned` | yes, inside the range of the training data |
| `NNFrontierSFA` | neural network | `nn` | yes |
| `BARTFrontierSFA` | Bayesian additive regression trees, credible intervals | `bart` | no |

Compare models on simulated data with known efficiency:

```python
from ml_sfa.data import simulate_sfa
from ml_sfa.evaluation import compare_models
from ml_sfa.models import ParametricSFA

data = simulate_sfa(n_obs=300, n_inputs=2, frontier_type="translog", seed=0)
results = compare_models(
    {
        "Cobb-Douglas": ParametricSFA(frontier="cobb-douglas"),
        "Translog": ParametricSFA(frontier="translog"),
    },
    data,
)
for result in results:
    print(f"{result.model_name}: RMSE of efficiency {result.rmse_te:.3f}")
```

## Known limitations

- Some samples look as if there were no inefficiency, even when there is some.
  The maximum likelihood models then estimate it as zero for every firm. This is
  a known property of SFA.
- `inefficiency="truncated-normal"` estimates one more parameter, `mu_`, which is
  imprecise in small samples. With much noise, the efficiencies can be far off
  even with 1000 or more observations. Compare with a half-normal fit.
- `NNFrontierSFA` can estimate the noise as almost zero with about 100
  observations or with little noise. It then counts every deviation from the
  frontier as inefficiency, and `fit` warns.
- `KernelSFA` supports only half-normal inefficiency and a Gaussian kernel. It
  often reports inefficiency where there is almost none, and fits one model per
  observation, so it is slow on large data.
- `BARTFrontierSFA` supports half-normal and exponential inefficiency. Its
  `credible_interval` is only available for the training data. A fit takes some
  minutes, and warns when the chains have not converged (see `max_rhat_`).
- `CorrectedOLS` is a baseline. With `inefficiency=None` it has no noise, so one
  outlier lowers the efficiency of all firms.
- `StoNED` supports only half-normal inefficiency. It compares all pairs of
  observations, so more than 500 of them can take minutes or hours.
- `CorrectedOLS`, `KernelSFA`, `StoNED` and `BARTFrontierSFA` report `nan` for AIC
  and BIC, because these are not defined for them.
- Only `ParametricSFA` has standard errors. They are `nan`, with a warning, where
  the usual theory does not apply, for example when the noise vanishes.
- There are no panel data models.

## Documentation

- [User guide](https://github.com/nbx-liz/ML-SFA/blob/main/docs/guide.md): data format, results, checks of a fit, comparisons
- [API reference](https://github.com/nbx-liz/ML-SFA/blob/main/docs/api.md): every public class and function
- [FAQ](https://github.com/nbx-liz/ML-SFA/blob/main/docs/faq.md): usual problems, their causes and what to do
- [Migrating from v0.1.0](https://github.com/nbx-liz/ML-SFA/blob/main/docs/migration.md)
- [Adding a model](https://github.com/nbx-liz/ML-SFA/blob/main/docs/add-model.md): for contributors
- [Tutorial notebooks](https://github.com/nbx-liz/ML-SFA/blob/main/notebooks/README.md): eight, from a first fit to model comparison
- [Which model should I use?](https://github.com/nbx-liz/ML-SFA/blob/main/docs/benchmarks.md): comparison on simulated data
- [Validation](https://github.com/nbx-liz/ML-SFA/blob/main/docs/validation.md): `ParametricSFA` against published results
- [Changelog](https://github.com/nbx-liz/ML-SFA/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/nbx-liz/ML-SFA/blob/main/CONTRIBUTING.md)
- Background notes, partly in Japanese: [survey of ML approaches to SFA](https://github.com/nbx-liz/ML-SFA/blob/main/docs/research/ml_sfa_survey.md) and [design](https://github.com/nbx-liz/ML-SFA/blob/main/BLUEPRINT.md)

## Citation

Use the "Cite this repository" button on GitHub, or
[CITATION.cff](https://github.com/nbx-liz/ML-SFA/blob/main/CITATION.cff).

## License

[MIT](https://github.com/nbx-liz/ML-SFA/blob/main/LICENSE)
