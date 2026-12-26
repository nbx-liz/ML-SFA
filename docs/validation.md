# Validation against published results

`ParametricSFA` gives the results of established software on two public data
sets, and `StoNED` on one. Nothing was tuned.

## FRONTIER 4.1, production frontier

Example 1 of FRONTIER 4.1 (Coelli, 1996): 60 firms, Cobb-Douglas frontier,
half-normal inefficiency.

| Quantity | FRONTIER 4.1 | ML-SFA |
|---|---|---|
| log-likelihood | -17.02723 | -17.02723 |
| constant | 0.56162 | 0.56162 |
| standard error, constant | 0.20262 | 0.20258 |
| capital | 0.28110 | 0.28110 |
| standard error, capital | 0.04764 | 0.04750 |
| labour | 0.53648 | 0.53648 |
| standard error, labour | 0.04525 | 0.04517 |
| sigma_v^2 + sigma_u^2 | 0.21700 | 0.21700 |
| sigma_u^2 / (sigma_v^2 + sigma_u^2) | 0.79721 | 0.79721 |
| LR test of no inefficiency | 2.83924 | 2.83923 |
| mean efficiency | 0.74057 | 0.74057 |

The two programs find the standard errors in different ways, so these agree less
closely.

FRONTIER reports the efficiency as `E[exp(-u)]`, and the row "mean efficiency"
uses this formula for both programs. The largest difference for a firm is then
0.0000014. The method `efficiency` of ML-SFA returns `exp(-E[u])`, which is up to
0.011 lower here, with a mean of 0.732. See
[the FAQ](faq.md#why-does-another-program-report-other-efficiencies).

The data come with the R package "frontier" and are not in this repository.
`benchmarks/validate_frontier41.py` says where to find them and prints this
comparison.

## Electricity costs

123 electricity firms with output, its square, and the prices of labour and
capital. Costs and prices are relative to the fuel price. The reference values
are from [FronPy](https://github.com/AlexStead/FronPy), an independent Python
package. The tests of ML-SFA repeat this comparison.

| Log-likelihood | FronPy | ML-SFA |
|---|---|---|
| half-normal | 66.864907 | 66.864907 |
| exponential | 67.960884 | 67.960884 |

## pyStoNED, cost frontier

89 electricity firms with total cost and three outputs, from the paper on the
package pyStoNED ([Dai et al., 2021](https://arxiv.org/abs/2109.12962)). `StoNED`
has variable returns to scale here. The residuals are those of the first stage,
before the shift by the mean inefficiency.

| Quantity | pyStoNED | ML-SFA |
|---|---|---|
| residual, firm 1 | 0.037954 | 0.037942 |
| residual, firm 2 | 0.030100 | 0.030104 |
| residual, firm 89 | 0.048602 | 0.048598 |
| mean inefficiency, quasi-likelihood | 0.057762 | 0.057796 |

The paper also gives a mean inefficiency of 0.0286 with the method of moments.
ML-SFA reports 0, with a warning, because the residuals are skewed in the wrong
direction. The published number equals the formula for a very small skewness in
the right direction.

The data have the licence GPL-3 and are not in this repository.
`benchmarks/validate_pystoned.py` says where to find them and prints this
comparison.

## What this does not show

- Truncated-normal models have no published reference here. The tests compare
  their likelihood with numerical integration.
- The machine learning models have no reference in other software.
  [Which model should I use?](benchmarks.md) compares them with the known truth of
  simulated data.
