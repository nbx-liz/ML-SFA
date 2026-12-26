# Which model should I use?

**Start with `ParametricSFA(frontier="translog")`.** On simulated data its median error was at most 21% above that of the best model, and it fits in a fraction of a second.

| Model | Use it when | Do not expect |
|---|---|---|
| `ParametricSFA`, translog | by default | a good fit when the frontier has strong bends |
| `ParametricSFA`, Cobb-Douglas | you know that elasticities are (almost) constant, or the sample is small | a good fit when elasticities change clearly |
| `CorrectedOLS` | you want a simple check of `ParametricSFA`, or have to reproduce a COLS or MOLS study | standard errors, or usable efficiencies with `inefficiency=None` when the data have noise |
| `StoNED` | more input surely never reduces output and adds less and less, but no formula is known, and there are up to a few hundred observations | an advantage over translog with 300 observations and a smooth frontier, or a prediction outside the range of the data |
| `NNFrontierSFA` | the shape of the frontier is unknown and may bend in ways that a translog cannot follow | a clear advantage on smooth frontiers, or a reliable split of noise and inefficiency with 100 observations or little noise |
| `KernelSFA` | the frontier may bend and the noise is small, or you want a check without a fixed functional form | a reliable answer to whether there is inefficiency at all, or a short fit time with thousands of observations |
| `BARTFrontierSFA` | you need credible intervals for the efficiency of each firm | more accurate point estimates than `NNFrontierSFA`, or a fit in less than a few minutes |

## What the results show

The numbers below come from the tables at the end of this page, except where a separate test is named.

- **Translog is a safe default.** Its median error is furthest above that of the best model with more noise than inefficiency (10 to 21%), in the nonlinear scenario with 100 observations (12%) and in the one with little noise (10%). No single model is the best one in these cases.
- **Cobb-Douglas is slightly better when it is true,** with up to 3% less error than translog. It has 28% more error in the nonlinear and 48% more in the saturating scenario with little noise.
- **`CorrectedOLS` with a distribution ("OLS + moments") is about as accurate as maximum likelihood** for the same translog frontier: with sigma_u of at least 0.15, its ratio to translog is 0.95 to 1.07. Among these scenarios it is weakest with little noise (sigma_v=0.05), where it finds no noise at all in 10 of 80 fits; maximum likelihood does so in 2.
- **`CorrectedOLS` without noise ("OLS + largest residual") is far off:** its error is 1.8 to 3.9 times that of translog with sigma_u of at least 0.15, and grows with the number of observations. It ranks the firms as well as translog, so only the order of the firms is usable.
- **`StoNED` is slightly better than translog with 100 observations and slightly worse with 300.** With n=100 its ratio to translog is 0.92 to 0.98, and it is better in 12 or 13 of 20 data sets. With n=300, sigma_v of at least 0.15 and sigma_u of at least 0.15, the ratio is 1.00 to 1.02. It gets slow with larger samples: single fits took about half a minute with 500 observations and 3 to 5 minutes with 1000.
- **With little noise, `StoNED` has 14 to 17% more error than translog for the three frontiers that have its shape,** and finds no noise at all in 15 of 60 fits. For the nonlinear frontier, which does not have this shape, it has 5% less.
- **`NNFrontierSFA` is close to translog where there is clear inefficiency, and better for the nonlinear frontier.** In the nonlinear scenarios it beats translog in 15 of 20 data sets with little noise and in 17 of 20 with n=1000, where the gain is only 3%. In all scenarios with sigma_u of at least 0.15, its ratio to translog is at most 1.04. The price is a fit time of 5 to 70 seconds and coefficients that cannot be interpreted.
- **`NNFrontierSFA` can miss the noise in small samples or with little noise:** in 12 of 80 fits with n=100 and in 13 of 80 with sigma_v=0.05, its sigma_v is near 0. It then counts every deviation from the frontier as inefficiency, and `fit` warns. A larger `finetune_penalty` may help. Choosing it by cross-validation did not: on 54 other data sets the error of the efficiency was the same as with the default (0.087), for about 15 times the fit time ([#43](https://github.com/nbx-liz/ML-SFA/issues/43)).
- **`KernelSFA` is about as accurate as translog in most scenarios.** With sigma_u of at least 0.15, its ratio to translog is 0.89 to 1.04, except for the saturating frontier with little noise (1.24). For the nonlinear frontier with little noise it beats translog in 15 of 20 data sets. Its lower error with more noise than inefficiency (0.89 to 0.92) does not help to rank firms: the rank correlation is only 0.03 to 0.09.
- **`KernelSFA` often reports inefficiency where there is almost none** (sigma_u=0.01): its median error is 0.050, that of translog 0.009. With the nonlinear frontier it is 6 times that of translog.
- **Stronger bends than in this benchmark can favour `KernelSFA`, with one or two inputs, 300 observations and little noise.** In a separate test (10 data sets each) with a strong sine wave or a wide range of inputs, its median error was 7 to 44% below that of translog with sigma_v=0.05. With sigma_v=0.15 it was between 11% lower and 21% higher. With two inputs and 100 observations, or four inputs and 300, translog was better for the sine wave even with little noise.
- **A single firm that is far larger than all others can spoil the bandwidth of `KernelSFA`** when the frontier bends strongly. Look at `bandwidth_`, and compare with `bandwidth="scott"`.
- **`BARTFrontierSFA` has 3 to 5% more error than `NNFrontierSFA`** in the only scenario where it was tested, n=300 with sigma_v=0.15 and sigma_u=0.3. Its 95% credible intervals contain the true efficiency for a median of 94% of the firms.
- **The intervals of `BARTFrontierSFA` can be too narrow in a single data set.** They contain the true efficiency for less than 90% of the firms in 8 of 80 fits, and for 66% in the worst one. In 6 of these 8 fits the noise is estimated far too low. R-hat does not show this: it is at most 1.05 in 4 of the 8.
- **`BARTFrontierSFA` mostly converges with the default settings.** R-hat is at most 1.05 in 59 of 80 fits and at most 1.1 in 75; 1.01 is the usual limit. `fit` warns above 1.05, most often for the nonlinear frontier. Then raise `n_tune` and `n_draws`.
- **More noise than inefficiency makes ranking firms nearly impossible.** With sigma_v=0.30 and sigma_u=0.15, the rank correlation with the true efficiency is below 0.3 for every model.
- **Almost no inefficiency is hard to recognise.** With sigma_u=0.01, translog reports sigma_u near 0 in 12 to 16 of 20 data sets, and `NNFrontierSFA` in 12 to 14. In the others both can report clear inefficiency that does not exist.

## How the comparison was made

- Simulated production data with 2 inputs and half-normal inefficiency; 20 data sets per scenario, the same for all models.
- Default settings for every model; nothing was tuned on these data. The models assume the same distributions as the data, so real data can be harder.
- **Frontiers:** `cobb-douglas` and `translog` are correct for the parametric models. `saturating` is increasing and concave but not a translog. `nonlinear` adds a sine term and is not monotone.
- **Efficiency RMSE:** error of the estimated technical efficiency, which lies between 0 and 1. Lower is better.
- **Ratio to translog:** median over the data sets of the RMSE divided by that of the translog model on the same data.
- **sigma_u near 0:** fits that found no inefficiency (estimate below 0.01).
- **sigma_v near 0:** fits that found no noise (estimate below 0.001). For `KernelSFA`, this is the median over its local fits.

Reproduce it with:

```bash
uv run python benchmarks/model_comparison.py run --jobs 5
uv run python benchmarks/model_comparison.py report
```

The first command continues from the results in `benchmarks/results/`. Delete the CSV file to repeat all fits, which takes one to several hours.

## Results

<!-- generated by benchmarks/model_comparison.py: begin -->

### Frontier: cobb-douglas

**n=100, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.100 (0.095-0.116) | 0.98 | 11 of 20 | 0.74 | 0.064 | 0 of 20 | 1 of 20 | 0 |
| Translog | 0.102 (0.096-0.108) | 1.00 | - | 0.73 | 0.075 | 0 of 20 | 1 of 20 | 0 |
| OLS + moments | 0.094 (0.087-0.104) | 0.95 | 12 of 20 | 0.73 | 0.067 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.191 (0.178-0.204) | 1.92 | 0 of 20 | 0.73 | 0.245 | - | 20 of 20 | 0 |
| Kernel | 0.100 (0.095-0.111) | 0.98 | 13 of 20 | 0.73 | 0.067 | 0 of 20 | 1 of 20 | 0 |
| NN | 0.103 (0.096-0.113) | 1.02 | 7 of 20 | 0.72 | 0.077 | 0 of 20 | 2 of 20 | 0 |
| StoNED | 0.098 (0.090-0.103) | 0.95 | 12 of 20 | 0.73 | 0.079 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.05, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.038 (0.036-0.039) | 0.97 | 19 of 20 | 0.95 | 0.012 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.039 (0.036-0.041) | 1.00 | - | 0.95 | 0.021 | 0 of 20 | 1 of 20 | 0 |
| OLS + moments | 0.041 (0.040-0.045) | 1.07 | 3 of 20 | 0.94 | 0.029 | 0 of 20 | 3 of 20 | 0 |
| OLS + largest residual | 0.082 (0.070-0.102) | 2.04 | 0 of 20 | 0.94 | 0.094 | - | 20 of 20 | 0 |
| Kernel | 0.038 (0.036-0.039) | 0.98 | 19 of 20 | 0.95 | 0.014 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.041 (0.039-0.044) | 1.04 | 1 of 20 | 0.94 | 0.025 | 0 of 20 | 4 of 20 | 0 |
| StoNED | 0.046 (0.043-0.049) | 1.17 | 2 of 20 | 0.93 | 0.039 | 0 of 20 | 4 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.01**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.009 (0.008-0.070) | 1.01 | 5 of 20 | 0.04 | 0.019 | 13 of 20 | 0 of 20 | 0 |
| Translog | 0.009 (0.009-0.058) | 1.00 | - | 0.03 | 0.026 | 13 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.010 (0.010-0.055) | 1.10 | 4 of 20 | 0.00 | 0.026 | 13 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.331 (0.322-0.358) | 35.78 | 0 of 20 | 0.03 | 0.395 | - | 20 of 20 | 0 |
| Kernel | 0.034 (0.011-0.065) | 1.22 | 6 of 20 | 0.00 | 0.036 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.010 (0.010-0.057) | 1.11 | 4 of 20 | 0.03 | 0.034 | 12 of 20 | 0 of 20 | 0 |
| StoNED | 0.025 (0.010-0.076) | 1.13 | 2 of 20 | 0.00 | 0.042 | 10 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.087 (0.084-0.090) | 0.98 | 15 of 20 | 0.73 | 0.030 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.088 (0.084-0.092) | 1.00 | - | 0.73 | 0.043 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.089 (0.083-0.093) | 1.00 | 9 of 20 | 0.73 | 0.040 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.234 (0.217-0.259) | 2.67 | 0 of 20 | 0.73 | 0.318 | - | 20 of 20 | 0 |
| Kernel | 0.088 (0.086-0.092) | 1.00 | 9 of 20 | 0.73 | 0.037 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.090 (0.084-0.092) | 1.01 | 6 of 20 | 0.72 | 0.047 | 0 of 20 | 0 of 20 | 0 |
| StoNED | 0.090 (0.085-0.094) | 1.01 | 9 of 20 | 0.72 | 0.053 | 0 of 20 | 0 of 20 | 0 |
| BART | 0.094 (0.089-0.097) | 1.05 | 4 of 20 | 0.72 | 0.069 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.3, sigma_u=0.15**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.124 (0.086-0.135) | 1.00 | 12 of 20 | 0.28 | 0.106 | 9 of 20 | 0 of 20 | 0 |
| Translog | 0.124 (0.108-0.135) | 1.00 | - | 0.27 | 0.116 | 10 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.128 (0.113-0.136) | 1.02 | 3 of 20 | 0.00 | 0.119 | 11 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.469 (0.441-0.504) | 3.77 | 0 of 20 | 0.27 | 0.741 | - | 20 of 20 | 0 |
| Kernel | 0.111 (0.102-0.124) | 0.89 | 13 of 20 | 0.08 | 0.099 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.132 (0.121-0.139) | 1.02 | 5 of 20 | 0.24 | 0.123 | 12 of 20 | 0 of 20 | 0 |
| StoNED | 0.126 (0.080-0.136) | 1.01 | 7 of 20 | 0.22 | 0.110 | 8 of 20 | 0 of 20 | 0 |

**n=1000, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.086 (0.085-0.088) | 1.00 | 17 of 20 | 0.73 | 0.015 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.086 (0.085-0.088) | 1.00 | - | 0.73 | 0.021 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.086 (0.085-0.088) | 1.00 | 8 of 20 | 0.73 | 0.021 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.256 (0.241-0.282) | 2.93 | 0 of 20 | 0.73 | 0.360 | - | 20 of 20 | 0 |
| Kernel | 0.086 (0.085-0.088) | 1.00 | 12 of 20 | 0.73 | 0.018 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.086 (0.085-0.089) | 1.00 | 6 of 20 | 0.73 | 0.026 | 0 of 20 | 0 of 20 | 0 |

### Frontier: translog

**n=100, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.099 (0.090-0.113) | 0.98 | 14 of 20 | 0.73 | 0.059 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.107 (0.094-0.123) | 1.00 | - | 0.73 | 0.075 | 1 of 20 | 1 of 20 | 0 |
| OLS + moments | 0.098 (0.087-0.116) | 0.99 | 11 of 20 | 0.72 | 0.070 | 1 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.196 (0.181-0.217) | 1.80 | 0 of 20 | 0.72 | 0.252 | - | 20 of 20 | 0 |
| Kernel | 0.100 (0.093-0.115) | 0.98 | 14 of 20 | 0.72 | 0.059 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.099 (0.092-0.126) | 1.00 | 11 of 20 | 0.73 | 0.077 | 2 of 20 | 3 of 20 | 0 |
| StoNED | 0.102 (0.092-0.113) | 0.98 | 12 of 20 | 0.70 | 0.085 | 1 of 20 | 1 of 20 | 0 |

**n=300, sigma_v=0.05, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.038 (0.037-0.040) | 0.99 | 15 of 20 | 0.95 | 0.016 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.040 (0.038-0.041) | 1.00 | - | 0.95 | 0.020 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.042 (0.039-0.045) | 1.04 | 4 of 20 | 0.94 | 0.025 | 0 of 20 | 3 of 20 | 0 |
| OLS + largest residual | 0.086 (0.070-0.091) | 2.17 | 0 of 20 | 0.94 | 0.103 | - | 20 of 20 | 0 |
| Kernel | 0.038 (0.037-0.040) | 0.98 | 16 of 20 | 0.95 | 0.015 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.042 (0.039-0.045) | 1.04 | 5 of 20 | 0.94 | 0.028 | 0 of 20 | 5 of 20 | 0 |
| StoNED | 0.047 (0.046-0.049) | 1.17 | 0 of 20 | 0.93 | 0.042 | 0 of 20 | 6 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.01**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.009 (0.008-0.060) | 1.01 | 9 of 20 | 0.04 | 0.020 | 14 of 20 | 0 of 20 | 0 |
| Translog | 0.009 (0.008-0.071) | 1.00 | - | 0.04 | 0.024 | 14 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.010 (0.010-0.072) | 1.13 | 2 of 20 | 0.00 | 0.025 | 14 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.326 (0.316-0.351) | 36.83 | 0 of 20 | 0.04 | 0.385 | - | 20 of 20 | 0 |
| Kernel | 0.027 (0.012-0.074) | 1.19 | 6 of 20 | 0.00 | 0.031 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.010 (0.010-0.063) | 1.13 | 3 of 20 | 0.05 | 0.030 | 14 of 20 | 0 of 20 | 0 |
| StoNED | 0.010 (0.010-0.066) | 1.16 | 2 of 20 | 0.00 | 0.037 | 14 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.087 (0.083-0.092) | 1.00 | 13 of 20 | 0.73 | 0.032 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.088 (0.084-0.092) | 1.00 | - | 0.73 | 0.044 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.087 (0.084-0.092) | 1.00 | 10 of 20 | 0.73 | 0.041 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.231 (0.218-0.255) | 2.80 | 0 of 20 | 0.73 | 0.314 | - | 20 of 20 | 0 |
| Kernel | 0.088 (0.084-0.094) | 1.00 | 9 of 20 | 0.73 | 0.031 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.087 (0.084-0.092) | 1.00 | 7 of 20 | 0.73 | 0.042 | 0 of 20 | 0 of 20 | 0 |
| StoNED | 0.089 (0.086-0.093) | 1.02 | 3 of 20 | 0.71 | 0.053 | 0 of 20 | 0 of 20 | 0 |
| BART | 0.092 (0.087-0.098) | 1.04 | 3 of 20 | 0.71 | 0.063 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.3, sigma_u=0.15**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.125 (0.102-0.137) | 1.00 | 6 of 20 | 0.28 | 0.111 | 9 of 20 | 0 of 20 | 0 |
| Translog | 0.123 (0.094-0.134) | 1.00 | - | 0.28 | 0.112 | 9 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.125 (0.090-0.138) | 1.02 | 7 of 20 | 0.22 | 0.116 | 9 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.467 (0.439-0.492) | 3.87 | 0 of 20 | 0.28 | 0.720 | - | 20 of 20 | 0 |
| Kernel | 0.109 (0.102-0.118) | 0.92 | 12 of 20 | 0.09 | 0.087 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.132 (0.114-0.138) | 1.02 | 6 of 20 | 0.24 | 0.129 | 12 of 20 | 0 of 20 | 0 |
| StoNED | 0.125 (0.088-0.138) | 1.02 | 3 of 20 | 0.22 | 0.123 | 9 of 20 | 0 of 20 | 0 |

**n=1000, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.086 (0.085-0.088) | 1.00 | 13 of 20 | 0.73 | 0.021 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.086 (0.085-0.088) | 1.00 | - | 0.73 | 0.022 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.086 (0.085-0.088) | 1.00 | 9 of 20 | 0.73 | 0.024 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.263 (0.251-0.284) | 3.06 | 0 of 20 | 0.73 | 0.380 | - | 20 of 20 | 0 |
| Kernel | 0.086 (0.085-0.088) | 1.00 | 8 of 20 | 0.72 | 0.021 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.086 (0.085-0.088) | 1.00 | 8 of 20 | 0.73 | 0.024 | 0 of 20 | 0 of 20 | 0 |

### Frontier: saturating

**n=100, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.102 (0.099-0.111) | 1.01 | 9 of 20 | 0.71 | 0.093 | 2 of 20 | 0 of 20 | 0 |
| Translog | 0.102 (0.096-0.110) | 1.00 | - | 0.73 | 0.076 | 1 of 20 | 1 of 20 | 0 |
| OLS + moments | 0.096 (0.089-0.101) | 0.97 | 11 of 20 | 0.72 | 0.071 | 1 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.194 (0.178-0.206) | 1.84 | 0 of 20 | 0.73 | 0.240 | - | 20 of 20 | 0 |
| Kernel | 0.098 (0.096-0.108) | 0.98 | 11 of 20 | 0.71 | 0.084 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.103 (0.097-0.113) | 1.02 | 6 of 20 | 0.73 | 0.074 | 1 of 20 | 2 of 20 | 0 |
| StoNED | 0.094 (0.089-0.105) | 0.96 | 13 of 20 | 0.72 | 0.078 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.05, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.060 (0.058-0.063) | 1.48 | 0 of 20 | 0.87 | 0.074 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.041 (0.039-0.043) | 1.00 | - | 0.94 | 0.031 | 0 of 20 | 1 of 20 | 0 |
| OLS + moments | 0.043 (0.042-0.046) | 1.05 | 4 of 20 | 0.94 | 0.034 | 0 of 20 | 3 of 20 | 0 |
| OLS + largest residual | 0.087 (0.076-0.099) | 2.04 | 0 of 20 | 0.94 | 0.104 | - | 20 of 20 | 0 |
| Kernel | 0.051 (0.048-0.053) | 1.24 | 2 of 20 | 0.91 | 0.053 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.040 (0.038-0.042) | 0.96 | 14 of 20 | 0.94 | 0.022 | 0 of 20 | 2 of 20 | 0 |
| StoNED | 0.047 (0.044-0.050) | 1.14 | 3 of 20 | 0.93 | 0.041 | 0 of 20 | 5 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.01**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.015 (0.009-0.083) | 0.98 | 12 of 20 | 0.02 | 0.076 | 10 of 20 | 0 of 20 | 0 |
| Translog | 0.010 (0.009-0.045) | 1.00 | - | 0.02 | 0.031 | 12 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.011 (0.010-0.045) | 1.10 | 4 of 20 | 0.00 | 0.031 | 12 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.333 (0.327-0.371) | 34.97 | 0 of 20 | 0.02 | 0.400 | - | 20 of 20 | 0 |
| Kernel | 0.068 (0.038-0.087) | 2.96 | 3 of 20 | 0.00 | 0.069 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.010 (0.010-0.056) | 1.10 | 4 of 20 | 0.03 | 0.030 | 13 of 20 | 0 of 20 | 0 |
| StoNED | 0.042 (0.010-0.073) | 1.12 | 3 of 20 | 0.00 | 0.047 | 8 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.092 (0.089-0.097) | 1.05 | 3 of 20 | 0.70 | 0.077 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.086 (0.085-0.092) | 1.00 | - | 0.72 | 0.046 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.089 (0.083-0.091) | 1.00 | 9 of 20 | 0.72 | 0.042 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.235 (0.216-0.260) | 2.70 | 0 of 20 | 0.72 | 0.322 | - | 20 of 20 | 0 |
| Kernel | 0.091 (0.087-0.095) | 1.04 | 4 of 20 | 0.71 | 0.062 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.091 (0.084-0.092) | 1.00 | 7 of 20 | 0.72 | 0.042 | 0 of 20 | 0 of 20 | 0 |
| StoNED | 0.090 (0.084-0.092) | 1.02 | 9 of 20 | 0.72 | 0.053 | 0 of 20 | 0 of 20 | 0 |
| BART | 0.094 (0.090-0.096) | 1.06 | 3 of 20 | 0.71 | 0.074 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.3, sigma_u=0.15**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.125 (0.104-0.134) | 1.00 | 10 of 20 | 0.26 | 0.131 | 10 of 20 | 0 of 20 | 0 |
| Translog | 0.123 (0.088-0.134) | 1.00 | - | 0.27 | 0.118 | 10 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.126 (0.088-0.133) | 1.02 | 3 of 20 | 0.09 | 0.114 | 10 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.472 (0.441-0.509) | 3.84 | 0 of 20 | 0.27 | 0.749 | - | 20 of 20 | 0 |
| Kernel | 0.109 (0.103-0.120) | 0.90 | 11 of 20 | 0.07 | 0.110 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.127 (0.111-0.137) | 1.02 | 4 of 20 | 0.24 | 0.118 | 11 of 20 | 0 of 20 | 0 |
| StoNED | 0.102 (0.078-0.133) | 1.02 | 8 of 20 | 0.23 | 0.094 | 6 of 20 | 0 of 20 | 0 |

**n=1000, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.092 (0.090-0.093) | 1.05 | 0 of 20 | 0.69 | 0.074 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.086 (0.085-0.088) | 1.00 | - | 0.72 | 0.028 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.086 (0.085-0.089) | 1.00 | 9 of 20 | 0.72 | 0.029 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.264 (0.245-0.277) | 3.01 | 0 of 20 | 0.72 | 0.377 | - | 20 of 20 | 0 |
| Kernel | 0.088 (0.086-0.089) | 1.01 | 5 of 20 | 0.72 | 0.042 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.086 (0.085-0.088) | 1.00 | 11 of 20 | 0.73 | 0.023 | 0 of 20 | 0 of 20 | 0 |

### Frontier: nonlinear

**n=100, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.109 (0.102-0.121) | 1.00 | 10 of 20 | 0.66 | 0.137 | 2 of 20 | 0 of 20 | 0 |
| Translog | 0.111 (0.103-0.129) | 1.00 | - | 0.69 | 0.112 | 2 of 20 | 2 of 20 | 0 |
| OLS + moments | 0.099 (0.094-0.115) | 0.98 | 12 of 20 | 0.70 | 0.096 | 2 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.204 (0.188-0.221) | 1.80 | 0 of 20 | 0.70 | 0.270 | - | 20 of 20 | 0 |
| Kernel | 0.108 (0.098-0.116) | 1.00 | 12 of 20 | 0.64 | 0.109 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.115 (0.100-0.130) | 1.01 | 8 of 20 | 0.69 | 0.119 | 2 of 20 | 5 of 20 | 0 |
| StoNED | 0.102 (0.097-0.110) | 0.92 | 13 of 20 | 0.69 | 0.104 | 1 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.05, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.080 (0.077-0.084) | 1.28 | 0 of 20 | 0.77 | 0.124 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.061 (0.060-0.064) | 1.00 | - | 0.86 | 0.077 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.061 (0.060-0.065) | 0.99 | 11 of 20 | 0.87 | 0.078 | 0 of 20 | 1 of 20 | 0 |
| OLS + largest residual | 0.157 (0.135-0.185) | 2.66 | 0 of 20 | 0.87 | 0.216 | - | 20 of 20 | 0 |
| Kernel | 0.057 (0.052-0.064) | 0.91 | 15 of 20 | 0.89 | 0.055 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.056 (0.052-0.064) | 0.88 | 15 of 20 | 0.89 | 0.059 | 0 of 20 | 2 of 20 | 0 |
| StoNED | 0.060 (0.055-0.065) | 0.95 | 12 of 20 | 0.88 | 0.073 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.01**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.009 (0.008-0.009) | 0.98 | 16 of 20 | 0.02 | 0.122 | 20 of 20 | 0 of 20 | 0 |
| Translog | 0.009 (0.009-0.010) | 1.00 | - | 0.04 | 0.076 | 16 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.010 (0.010-0.011) | 1.12 | 4 of 20 | 0.00 | 0.076 | 16 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.374 (0.339-0.413) | 43.06 | 0 of 20 | 0.04 | 0.466 | - | 20 of 20 | 0 |
| Kernel | 0.066 (0.045-0.077) | 5.89 | 4 of 20 | 0.02 | 0.079 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.010 (0.010-0.062) | 1.11 | 2 of 20 | 0.03 | 0.061 | 12 of 20 | 0 of 20 | 0 |
| StoNED | 0.010 (0.010-0.011) | 1.12 | 4 of 20 | 0.00 | 0.074 | 16 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.100 (0.096-0.111) | 1.05 | 2 of 20 | 0.65 | 0.129 | 1 of 20 | 0 of 20 | 0 |
| Translog | 0.094 (0.091-0.098) | 1.00 | - | 0.69 | 0.084 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.094 (0.090-0.103) | 1.01 | 8 of 20 | 0.69 | 0.086 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.267 (0.254-0.285) | 2.83 | 0 of 20 | 0.69 | 0.388 | - | 20 of 20 | 0 |
| Kernel | 0.100 (0.095-0.113) | 1.04 | 5 of 20 | 0.65 | 0.092 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.094 (0.091-0.098) | 0.99 | 13 of 20 | 0.70 | 0.079 | 0 of 20 | 0 of 20 | 0 |
| StoNED | 0.094 (0.091-0.099) | 1.00 | 10 of 20 | 0.69 | 0.084 | 0 of 20 | 0 of 20 | 0 |
| BART | 0.097 (0.093-0.102) | 1.03 | 9 of 20 | 0.69 | 0.092 | 0 of 20 | 0 of 20 | 0 |

**n=300, sigma_v=0.3, sigma_u=0.15**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.127 (0.123-0.134) | 1.00 | 14 of 20 | 0.26 | 0.173 | 15 of 20 | 0 of 20 | 0 |
| Translog | 0.127 (0.124-0.135) | 1.00 | - | 0.26 | 0.143 | 12 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.128 (0.120-0.137) | 1.02 | 5 of 20 | 0.00 | 0.142 | 13 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.475 (0.441-0.504) | 3.80 | 0 of 20 | 0.26 | 0.745 | - | 20 of 20 | 0 |
| Kernel | 0.115 (0.107-0.122) | 0.91 | 15 of 20 | 0.03 | 0.124 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.127 (0.115-0.139) | 1.02 | 4 of 20 | 0.25 | 0.138 | 12 of 20 | 0 of 20 | 0 |
| StoNED | 0.128 (0.121-0.136) | 1.02 | 5 of 20 | 0.00 | 0.139 | 12 of 20 | 0 of 20 | 0 |

**n=1000, sigma_v=0.15, sigma_u=0.3**

| Model | Efficiency RMSE, median (quartiles) | Ratio to translog | Better than translog | Rank correlation | Frontier RMSE | sigma_u near 0 | sigma_v near 0 | Failed fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cobb-Douglas | 0.098 (0.096-0.100) | 1.08 | 0 of 20 | 0.65 | 0.123 | 0 of 20 | 0 of 20 | 0 |
| Translog | 0.091 (0.090-0.093) | 1.00 | - | 0.70 | 0.075 | 0 of 20 | 0 of 20 | 0 |
| OLS + moments | 0.091 (0.089-0.093) | 1.00 | 16 of 20 | 0.70 | 0.076 | 0 of 20 | 0 of 20 | 0 |
| OLS + largest residual | 0.285 (0.270-0.310) | 3.15 | 0 of 20 | 0.70 | 0.430 | - | 20 of 20 | 0 |
| Kernel | 0.090 (0.089-0.096) | 1.00 | 9 of 20 | 0.70 | 0.051 | 0 of 20 | 0 of 20 | 0 |
| NN | 0.089 (0.087-0.090) | 0.97 | 17 of 20 | 0.72 | 0.053 | 0 of 20 | 0 of 20 | 0 |

### Fit time

Seconds of the fastest fit on one processor core. Other programs were running, so typical times would mostly show how busy the machine was.

| Model | n=100 | n=300 | n=1000 |
| --- | --- | --- | --- |
| Cobb-Douglas | 0.004 | 0.004 | 0.007 |
| Translog | 0.006 | 0.007 | 0.01 |
| OLS + moments | 0.0003 | 0.0002 | 0.0004 |
| OLS + largest residual | 0.0002 | 0.0002 | 0.0003 |
| Kernel | 0.2 | 0.7 | 6 |
| NN | 5 | 6 | 14 |
| StoNED | 0.3 | 5 | - |
| BART | - | 242 | - |

### Kernel: local fits without noise

Share of the local fits with sigma_v below 0.001.

| Scenario | Median | Largest |
| --- | --- | --- |
| n=100, sigma_v=0.15, sigma_u=0.3 | 0% | 79% |
| n=300, sigma_v=0.05, sigma_u=0.3 | 0% | 9% |
| n=300, sigma_v=0.15, sigma_u=0.01 | 0% | 2% |
| n=300, sigma_v=0.15, sigma_u=0.3 | 0% | 3% |
| n=300, sigma_v=0.3, sigma_u=0.15 | 0% | 0% |
| n=1000, sigma_v=0.15, sigma_u=0.3 | 0% | 0% |

### BART: intervals and convergence

Coverage of the 95% credible intervals of efficiency, and the largest R-hat over sigma_v, sigma_u and the frontier values.

| Frontier | Coverage, median (range) | Largest R-hat, median (range) |
| --- | --- | --- |
| cobb-douglas | 0.94 (0.74-0.98) | 1.02 (1.01-1.12) |
| nonlinear | 0.94 (0.78-0.97) | 1.06 (1.01-1.30) |
| saturating | 0.94 (0.76-0.98) | 1.02 (1.01-1.13) |
| translog | 0.94 (0.66-0.97) | 1.02 (1.01-1.08) |

<!-- generated by benchmarks/model_comparison.py: end -->
