"""Compare ``ParametricSFA`` with example 1 of the program FRONTIER 4.1.

The data are not part of this repository. Both files are in the R package
"frontier" (GPL), for example in its mirror https://github.com/cran/frontier:
``data/front41Data.txt.gz`` and ``inst/front41/EG1.OUT``. Then run::

    uv run python benchmarks/validate_frontier41.py front41Data.txt.gz EG1.OUT

This prints the table of ``docs/validation.md``. Run it again when the estimation of
``ParametricSFA`` changes; the tests cannot do it without the data.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from ml_sfa.models import ParametricSFA

_NUMBER = r"(-?\d+\.\d+E[+-]\d+)"


def read_output(text: str) -> tuple[dict[str, float], np.ndarray]:
    """Return the final estimates and the efficiencies from a FRONTIER output."""
    final = text.split("the final mle estimates are")[1]
    names = {
        "log-likelihood": r"log likelihood function\s*=",
        "constant": "beta 0",
        "capital": "beta 1",
        "labour": "beta 2",
        "sigma_v^2 + sigma_u^2": "sigma-squared",
        "sigma_u^2 / (sigma_v^2 + sigma_u^2)": "gamma",
        "LR test of no inefficiency": r"LR test of the one-sided error\s*=",
        "mean efficiency": r"mean efficiency\s*=",
    }
    values = {}
    for name, label in names.items():
        match = re.search(rf"{label}\s+{_NUMBER}(?:\s+{_NUMBER})?", final)
        if match is None:
            raise ValueError(f"The output has no value for {label!r}.")
        values[name] = float(match[1])
        if label.startswith("beta"):
            values[f"standard error, {name}"] = float(match[2])
    firms = re.findall(rf"^\s+\d+\s+{_NUMBER}\s*$", final, flags=re.MULTILINE)
    return values, np.array([float(value) for value in firms])


def battese_coelli(model: ParametricSFA, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Return ``E[exp(-u) | eps]`` of a half-normal production model."""
    variance = model.sigma_v_**2 + model.sigma_u_**2
    location = (model.predict(X) - y.to_numpy()) * model.sigma_u_**2 / variance
    scale = model.sigma_v_ * model.sigma_u_ / np.sqrt(variance)
    ratio = log_ndtr(location / scale - scale) - log_ndtr(location / scale)
    return np.asarray(np.exp(scale**2 / 2 - location + ratio))


def main() -> None:
    """Print the comparison as a table."""
    parser = argparse.ArgumentParser(description="Compare with FRONTIER 4.1.")
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = pd.read_csv(args.data, sep=r"\s+")
    X, y = data[["capital", "labour"]], np.log(data["output"])
    reference, efficiency = read_output(args.output.read_text(encoding="utf-8"))
    if len(efficiency) != len(data):
        raise ValueError("The two files have different numbers of firms.")

    model = ParametricSFA().fit(X, y)
    coefficients = model.coef_table()
    variance = model.sigma_v_**2 + model.sigma_u_**2
    same_formula = battese_coelli(model, X, y)
    ours = {
        "log-likelihood": model.log_likelihood(),
        "sigma_v^2 + sigma_u^2": variance,
        "sigma_u^2 / (sigma_v^2 + sigma_u^2)": model.sigma_u_**2 / variance,
        "LR test of no inefficiency": model.inefficiency_test().statistic,
        "mean efficiency": same_formula.mean(),
    }
    for name, row in zip(
        ("constant", "capital", "labour"), coefficients.itertuples(), strict=True
    ):
        ours[name] = row.estimate
        ours[f"standard error, {name}"] = row.std_error

    print("| Quantity | FRONTIER 4.1 | ML-SFA |\n|---|---|---|")
    for name, value in reference.items():
        print(f"| {name} | {value:.5f} | {ours[name]:.5f} |")
    jlms = model.efficiency(X, y)
    print(f"\nEfficiencies of the {len(data)} firms, largest difference")
    print(f"  same formula, E[exp(-u)]: {np.abs(same_formula - efficiency).max():.1e}")
    print(f"  exp(-E[u]) of ML-SFA:     {np.abs(jlms - efficiency).max():.3f}")
    print(f"  mean of exp(-E[u]):       {jlms.mean():.3f}")


if __name__ == "__main__":
    main()
