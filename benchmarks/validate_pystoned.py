"""Compare ``StoNED`` with published results of the package pyStoNED.

The published numbers are from Dai, Fang, Lee and Kuosmanen (2021), "pyStoNED: A
Python Package for Convex Regression and Frontier Estimation", arXiv 2109.12962.
The data are not part of this repository, because pyStoNED has the licence GPL-3.
Download ``pystoned/data/electricityFirms.csv`` from
https://github.com/ds2010/pyStoNED and run::

    uv run python benchmarks/validate_pystoned.py electricityFirms.csv

This prints the table of ``docs/validation.md``. Run it again when the estimation of
``StoNED`` changes; the tests cannot do it without the data.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ml_sfa.models.stoned import StoNED

OUTPUTS = ["Energy", "Length", "Customers"]
PUBLISHED = {
    "residual, firm 1": 0.037954,
    "residual, firm 2": 0.030100,
    "residual, firm 89": 0.048602,
    "mean inefficiency, quasi-likelihood": 0.057762,
}


def estimates(data: pd.DataFrame) -> dict[str, float]:
    """Fit the cost frontier with variable returns to scale."""
    X, y = data[OUTPUTS], np.log(data["TOTEX"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the residuals have the wrong skewness
        moments = StoNED(cost=True).fit(X, y)
    # Then the frontier is the average cost, so this is the regression residual.
    assert moments.sigma_u_ == 0.0
    residuals = y.to_numpy() - moments.predict(X)
    likelihood = StoNED(cost=True, method="quasi-likelihood").fit(X, y)
    mean = likelihood.sigma_u_ * np.sqrt(2.0 / np.pi)
    return dict(zip(PUBLISHED, [*residuals[[0, 1, 88]], mean], strict=True))


def main() -> None:
    """Print the comparison as a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    found = estimates(pd.read_csv(parser.parse_args().data))
    print("| Quantity | pyStoNED | ML-SFA |\n|---|---|---|")
    for name, value in PUBLISHED.items():
        print(f"| {name} | {value:.6f} | {found[name]:.6f} |")


if __name__ == "__main__":
    main()
