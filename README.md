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
pip install ml-sfa          # ParametricSFA and KernelSFA
pip install "ml-sfa[nn]"    # adds NNFrontierSFA (PyTorch)
pip install "ml-sfa[bart]"  # adds BARTFrontierSFA (PyMC)
```

## Quick start

```python
from ml_sfa.data.simulator import simulate_sfa
from ml_sfa.models import ParametricSFA

# 500 firms, 2 inputs, known true efficiency
data = simulate_sfa(n_obs=500, n_inputs=2, sigma_v=0.1, sigma_u=0.3, seed=42)

model = ParametricSFA(frontier="cobb-douglas", inefficiency="half-normal")
model.fit(data.X, data.y)

efficiency = model.efficiency(data.X, data.y)  # one value in (0, 1] per firm
summary = model.summary()
print(f"mean efficiency: {summary.mean_efficiency:.3f}")
print(f"noise sigma_v={summary.sigma_v:.3f}, inefficiency sigma_u={summary.sigma_u:.3f}")
```

**Data format.** `X` holds the inputs in original units and must be positive for
`ParametricSFA`, which takes the logarithm itself. `y` is the **logarithm** of
output, or of cost when `cost=True`.

## Models

| Model | Frontier | Extra | Predicts for new data |
|---|---|---|---|
| `ParametricSFA` | Cobb-Douglas or translog, maximum likelihood | none | yes |
| `KernelSFA` | local polynomial | none | no |
| `NNFrontierSFA` | neural network | `nn` | yes |
| `BARTFrontierSFA` | Bayesian additive regression trees, credible intervals | `bart` | no |

Compare models on simulated data with known efficiency:

```python
from ml_sfa.data.simulator import simulate_sfa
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

- `NNFrontierSFA` with its default `monotonic=True` can only represent convex
  frontiers and estimates efficiency poorly. Pass `monotonic=False`.
- `inefficiency="truncated-normal"` fixes the location parameter at 0, which
  makes it the half-normal model.
- `KernelSFA` always uses the half-normal likelihood and a Gaussian kernel,
  whatever `inefficiency` and `kernel` say.
- `BARTFrontierSFA` reports a half-normal log-likelihood, AIC and BIC for every
  inefficiency distribution. Outside the training data,
  `credible_interval` cannot be used.
- `BARTFrontierSFA` with `inefficiency="truncated-normal"` can take more than
  15 minutes to start sampling even on small data.
- There are no standard errors for the coefficients and no panel data models.

## Documentation

- [Tutorial notebook](https://github.com/nbx-liz/ML-SFA/blob/main/notebooks/model_showcase.ipynb): all four models
- [Changelog](https://github.com/nbx-liz/ML-SFA/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/nbx-liz/ML-SFA/blob/main/CONTRIBUTING.md)
- Background notes, partly in Japanese: [survey of ML approaches to SFA](https://github.com/nbx-liz/ML-SFA/blob/main/docs/research/ml_sfa_survey.md) and [design](https://github.com/nbx-liz/ML-SFA/blob/main/BLUEPRINT.md)

## Citation

Use the "Cite this repository" button on GitHub, or
[CITATION.cff](https://github.com/nbx-liz/ML-SFA/blob/main/CITATION.cff).

## License

[MIT](https://github.com/nbx-liz/ML-SFA/blob/main/LICENSE)
