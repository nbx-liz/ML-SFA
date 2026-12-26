# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-27

Two new models. The existing models, their results and their requirements do not
change.

### Added

- `CorrectedOLS`, least squares with a shifted intercept (COLS and MOLS), as a
  simple baseline. It is part of the model comparison. (#76)
- `StoNED`, a frontier with shape constraints instead of a functional form, in
  the new extra `stoned`. `docs/validation.md` compares it with pyStoNED. (#77, #80)

## [0.2.0] - 2026-12-26

The numerical results of every model change, and wrong input now raises errors.
`docs/migration.md` says what users of v0.1.0 have to check.

### Added

- LICENSE file, citation metadata, contribution guide, security policy and code
  of conduct
- README with tested examples, a model overview and known limitations
- `docs/benchmarks.md` compares the models on simulated data and says when to use
  which. (#8)
- `SFADataset.cost` records whether simulated data are cost data. (#27)
- `ParametricSFA` has `coef_table()` with standard errors and confidence
  intervals, `coef_names_`, and `inefficiency_test()`, a likelihood ratio test of
  "no inefficiency" that returns an `InefficiencyTest`. (#41, #47)
- `BARTFrontierSFA` has `max_rhat_`, the largest R-hat of a fit. `fit` warns when
  it is above 1.05, or when a single chain does not allow the check. (#39)
- A user guide, API reference, FAQ, migration notes and a page on adding a
  model in `docs/`, with tests that keep them true. (#51)
- Eight tutorial notebooks in `notebooks/` that replace `model_showcase.ipynb`;
  the tests run them. (#51)
- Tests with Python 3.13 and the newest versions of the dependencies, among them
  PyMC 6. (#51, #58)
- `docs/validation.md` compares `ParametricSFA` with published results of FRONTIER
  4.1 and FronPy. (#59)

### Changed

- `statsmodels` and `matplotlib` are no longer required. The package never used
  them. (#60)
- Methods after `fit` raise `ValueError` for wrong input: another number of
  columns, columns of a data frame with other names or in another order, NaN or
  infinity, or `y` that is not one value per row. Before, they could return
  wrong numbers, such as an n by n table for a `y` of shape (n, 1), which is
  now flattened as in `fit`. `X` without rows is also refused now, and a single
  number as `y` raises an error. (#52)
- `ParametricSFA.fit` raises `ValueError` for an unknown `frontier`, which fitted
  a translog before, and warns when there are not more observations than
  parameters. (#52)
- `NNFrontierSFA` keeps `hidden_dims=None` as it is passed; `fit` uses
  `[64, 32]`. `n_inits` below 1 raises `ValueError` instead of `RuntimeError`. (#52)
- The minimum version of scikit-learn is 1.6. `ml_sfa.models` needs it, so older
  versions could not be imported. (#52)
- The `bart` extra needs PyMC 5.24 and PyMC-BART 0.10 or later. The old minimum
  versions could not be imported together. (#51)
- `BARTFrontierSFA` integrates the inefficiency out of the likelihood, and its
  trees model the mean of `y`. The chains now mostly agree; before, they did not
  converge with the default settings. All results change, and a fit takes about
  twice as long. In the benchmark, the median error of the efficiencies is 1 to
  5% higher than that of the old fits without convergence. The default of
  `n_draws` is 1000 instead of 2000. (#39)
- `NNFrontierSFA` has the new parameter `finetune_penalty`, which limits the
  weights of the network, and trains until convergence (`finetune_epochs=100`).
  It finds no noise less often, and `fit` warns when that happens. Results
  change. (#43)
- `ParametricSFA` standardises the data for the optimiser, has new starting
  points and a stricter default tolerance (`tol=1e-10`). Results change. In
  usual units the change is mostly small, but with little noise or in small
  samples the fit can end in another maximum of the likelihood. With much
  noise, truncated-normal models have a larger error of the efficiencies than
  before, because the optimiser no longer stops early. (#44)
- `NNFrontierSFA` standardises its inputs internally, so results differ from
  v0.1.0 for both values of `monotonic`. (#22)
- `KernelSFA` uses the logarithms of the inputs and chooses its bandwidth from
  the data (`bandwidth="auto"`, 1 to 4.5 times Scott's rule). All results
  change. A number as `bandwidth` is now in units of `ln X`, and inputs of zero
  or below raise `ValueError`. `bandwidth="scott"` stays available, and the new
  attribute `bandwidth_` holds the values used. (#38)
- `KernelSFA.predict` raises for new data also when the inputs are below about
  1e-8. It took them for the training data. (#38)
- `KernelSFA` raises `ValueError` for values of `inefficiency`, `kernel` and
  `bandwidth` that it does not support. It ignored `inefficiency` and `kernel`
  before. (#24)
- `BARTFrontierSFA` raises `ValueError` for `inefficiency="truncated-normal"`,
  and its `credible_interval` raises `NotImplementedError` for data other than
  the training data. (#25)
- `KernelSFA` and `BARTFrontierSFA` report `nan` for AIC and BIC, which are not
  defined for them. (#24, #25)

### Fixed

- `NNFrontierSFA` raised an error for reversed arrays such as `X[::-1]`. (#52)
- `BARTFrontierSFA` took other data for the training data when they were very
  small, or when `y` was far from zero. (#52)
- `ParametricSFA` stopped before the maximum of the likelihood for large values
  of `y`, and for translog frontiers with inputs in large units. It then often
  found no inefficiency. (#44)
- `NNFrontierSFA` with `monotonic=True` (the default) could only represent convex
  frontiers, so efficiency estimates were far off. It now represents increasing
  frontiers of any curvature. (#22)
- `NNFrontierSFA` no longer fails on badly scaled data because of a wrong
  gradient of `torch.special.log_ndtr`. (#28)
- `NNFrontierSFA` no longer stops at zero inefficiency when another solution has
  a higher likelihood. (#34)
- `BARTFrontierSFA(seed=...)` now gives reproducible fits, including for
  integer-valued inputs, and `fit` no longer changes the NumPy global RNG state.
  Results for a given seed differ from v0.1.0. (#18)
- `BARTFrontierSFA` reports the log-likelihood of the chosen inefficiency
  distribution. It always used half-normal before. (#25)
- `BARTFrontierSFA` no longer leaves a process behind after each fit, which held
  about 1.7 GB with default settings. (#36)
- `inefficiency="truncated-normal"` now estimates the location `mu_` in
  `ParametricSFA` and `NNFrontierSFA`. Its log-likelihood was too high, so AIC
  and BIC favoured it over half-normal. (#23)
- The likelihood and the inefficiency estimates of the exponential model no
  longer lose precision when `sigma_u_` is close to zero. (#23)
- `KernelSFA` retries local fits whose optimiser failed. One failed fit could
  spoil the reported log-likelihood. (#24)
- `compare_models` and `run_benchmark` compute `frontier_mse` correctly for cost
  data. (#27)

## [0.1.0] - 2026-03-22

### Added

#### Phase 1: Parametric SFA
- `BaseSFAEstimator` abstract base class with sklearn-compatible API
- `ParametricSFA` estimator with MLE (Cobb-Douglas / Translog frontiers)
- Inefficiency distributions: HalfNormal, TruncatedNormal, Exponential with JLMS formulas
- SFA data simulator (`simulate_sfa`) with configurable DGPs
- Evaluation metrics: `rmse_efficiency`, `rank_correlation`, `aic`, `bic`, `frontier_mse`, `coverage_rate`

#### Phase 2: Neural Network SFA
- `NNFrontierSFA` estimator with joint NN frontier + SFA error decomposition (PyTorch)
- Two-phase optimization: MSE pretraining → SFA NLL fine-tuning (L-BFGS)
- `MonotonicMLP` for architectural monotonicity constraints
- PyTorch SFA loss functions for all 3 distributions

#### Phase 3: BART SFA
- `BARTFrontierSFA` estimator with PyMC-BART and data-augmented MCMC
- Bayesian TE credible intervals via `credible_interval()`
- Support for half-normal, exponential, truncated-normal inefficiency

#### Phase 4: Kernel SFA + Model Comparison
- `KernelSFA` estimator with local polynomial MLE (Gaussian kernel)
- Nonlinear DGP (`frontier_type="nonlinear"`) for ML method validation
- Model comparison framework: `compare_models()`, `run_benchmark()`
- Interactive showcase notebook (`notebooks/model_showcase.ipynb`)

#### Infrastructure
- Project structure with src layout and scikit-learn compatible API design
- Research survey: ML approaches to Stochastic Frontier Analysis
- Model selection analysis (9 models × 7 challenges)
- Detailed design documents for Joint NN-SFA and BART-SFM
- CI/CD pipeline (ci.yml, release.yml, auto-release.yml)
- PyPI publishing via OIDC trusted publisher
- 220 tests, 93% coverage, mypy strict, ruff clean
