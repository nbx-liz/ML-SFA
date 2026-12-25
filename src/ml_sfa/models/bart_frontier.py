"""BART-based Stochastic Frontier Analysis estimator.

Implements ``BARTFrontierSFA``, which models the production frontier using
Bayesian Additive Regression Trees (BART) and simultaneously estimates the
scales of noise and inefficiency in PyMC. The inefficiency of each firm is
integrated out of the likelihood and drawn afterwards.

The Bayesian framework naturally provides posterior distributions for
technical efficiency, enabling credible interval estimation.

Requires ``pymc`` and ``pymc-bart`` (install via ``pip install ml-sfa[bart]``).
"""

from __future__ import annotations

import warnings
from typing import Any, Self

import numpy as np
import pymc as pm
import pymc_bart as pmb

from ml_sfa._types import FloatArray, InefficiencyType
from ml_sfa.models._bart_error import (
    composite_error_logp,
    draw_inefficiency,
    mean_inefficiency,
)
from ml_sfa.models._bart_rng import seeded_global_rngs
from ml_sfa.models.base import BaseSFAEstimator, SFASummary
from ml_sfa.models.parametric import _nll_exponential, _nll_half_normal
from ml_sfa.utils.distributions import (
    Exponential,
    HalfNormal,
    InefficiencyDistribution,
)

__all__ = ["BARTFrontierSFA"]

_FRONTIER_TYPE = "bart"
# By default PyMC-BART updates only 10% of the trees in a step. Updating all of
# them with fewer particles gives more independent draws in the same time.
_TREE_STEP = {"batch": (1.0, 1.0), "num_particles": 5}
_MAX_RHAT = 1.05


class _DiscardedTrees(list[object]):
    """Tree storage that stays empty, because the trees are never used."""

    def append(self, trees: object) -> None:
        """Ignore the trees of one draw."""


class BARTFrontierSFA(BaseSFAEstimator):
    """BART-based Stochastic Frontier Analysis estimator.

    Uses PyMC-BART for nonparametric frontier estimation with MCMC inference
    for simultaneous error decomposition. The trees model the mean of ``y``;
    the frontier is this mean plus (production) or minus (cost) the mean
    inefficiency.

    Parameters
    ----------
    inefficiency : InefficiencyType
        Inefficiency distribution: ``"half-normal"`` or ``"exponential"``.
        ``fit`` raises ``ValueError`` for ``"truncated-normal"``.
    cost : bool
        If ``True``, estimate a cost frontier.
    n_trees : int
        Number of BART trees.
    n_draws : int
        Number of posterior draws (after tuning).
    n_tune : int
        Number of tuning (burn-in) steps.
    n_chains : int
        Number of MCMC chains. Convergence can only be checked with at least 2.
    seed : int or None
        Random seed for reproducibility. Fits with the same seed, data and
        parameters give the same result in one environment, unless other
        threads use the NumPy global RNG during ``fit``. ``fit`` restores the
        NumPy global RNG state, but reseeds the numba RNG from OS entropy. If
        fits overlap in several threads, the NumPy state may stay changed.

    Attributes
    ----------
    max_rhat_ : float
        Largest R-hat over the two scales and the frontier values. It is close
        to 1 when all chains agree; 1.01 is the usual limit. ``fit`` warns above
        1.05. ``nan`` with a single chain.

    Notes
    -----
    ``log_likelihood`` is a plug-in value at the posterior means, not a marginal
    likelihood. The number of parameters of a sum of trees is not defined, so
    ``summary`` reports ``nan`` for AIC and BIC; its ``n_params`` only counts the
    trees and the two scales.
    """

    def __init__(
        self,
        inefficiency: InefficiencyType = "half-normal",
        *,
        cost: bool = False,
        n_trees: int = 50,
        n_draws: int = 1000,
        n_tune: int = 1000,
        n_chains: int = 4,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            frontier="cobb-douglas",  # placeholder
            inefficiency=inefficiency,
            cost=cost,
        )
        self.n_trees = n_trees
        self.n_draws = n_draws
        self.n_tune = n_tune
        self.n_chains = n_chains
        self.seed = seed

    # -- private helpers ----------------------------------------------------

    def _get_distribution(self) -> InefficiencyDistribution:
        """Return the distribution object for JLMS estimation."""
        if self.inefficiency == "half-normal":
            return HalfNormal()
        if self.inefficiency == "exponential":
            return Exponential()
        msg = (
            f"BARTFrontierSFA does not support inefficiency={self.inefficiency!r}. "
            "Use 'half-normal' or 'exponential'."
        )
        raise ValueError(msg)

    def _plug_in_log_likelihood(self, y: FloatArray, frontier: FloatArray) -> float:
        """Log-likelihood of the configured model at the posterior means."""
        nll = (
            _nll_exponential if self.inefficiency == "exponential" else _nll_half_normal
        )
        params = np.array([1.0, np.log(self.sigma_v_), np.log(self.sigma_u_)])
        return -nll(params, frontier[:, None], y, self.cost)

    def _check_convergence(self, draws: Any) -> float:
        """Return the largest R-hat, and warn if the draws are not reliable."""
        if draws.sizes["chain"] < 2:
            msg = (
                "The convergence of a single chain cannot be checked. Use n_chains=2 "
                "or more; the default is 4."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
            return float("nan")
        rhat = pm.rhat(draws)
        # Keep nan: a value that cannot be checked must not look converged.
        largest = float(
            np.max([rhat[name].max(skipna=False) for name in rhat.data_vars])
        )
        if not largest <= _MAX_RHAT:
            msg = (
                f"The chains have not converged: the largest R-hat is {largest:.2f}, "
                f"but it should be at most {_MAX_RHAT}. Raise n_tune and n_draws, for "
                "example to twice their values, before you rely on the estimates."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        return largest

    def _build_model(self, X: np.ndarray, y: np.ndarray) -> pm.Model:
        """Build the PyMC model with BART mean and SFA error structure.

        ``mu`` is the mean of ``y``. The data determine it well, whereas the
        level of the frontier depends on the mean inefficiency.

        Parameters
        ----------
        X : np.ndarray
            Input matrix of shape ``(n, p)``.
        y : np.ndarray
            Observed output of shape ``(n,)``.

        Returns
        -------
        pm.Model
            The PyMC model ready for sampling.
        """
        sign = 1.0 if self.cost else -1.0

        with pm.Model() as model:
            # Variance priors
            sigma_v = pm.HalfNormal("sigma_v", sigma=1.0)
            sigma_u = pm.HalfNormal("sigma_u", sigma=1.0)

            # BART mean
            mu = pmb.BART("mu", X=X, Y=y, m=self.n_trees)
            # By default the trees of every draw go to a list in a separate
            # process, which keeps them as long as the model exists.
            type(mu.owner.op).all_trees = _DiscardedTrees()

            def logp(value: Any, mean: Any, s_v: Any, s_u: Any) -> Any:
                level = mean_inefficiency(s_u, self.inefficiency)
                shortfall = sign * (value - mean) + level
                return composite_error_logp(shortfall, s_v, s_u, self.inefficiency)

            pm.CustomDist("y_obs", mu, sigma_v, sigma_u, logp=logp, observed=y)

        return model

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the BART-SFA model via MCMC.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        Self
            The fitted estimator.
        """
        self._get_distribution()  # raises if not supported
        X_val, y_val = self._validate_data(X, y)
        n_obs = X_val.shape[0]

        with seeded_global_rngs(self.seed), self._build_model(X_val, y_val):
            trace = pm.sample(
                draws=self.n_draws,
                tune=self.n_tune,
                chains=self.n_chains,
                cores=1,
                random_seed=self.seed,
                progressbar=False,
                pgbart=_TREE_STEP,
            )

        # Store results
        self._trace = trace
        self._X_train = X_val.copy()
        self._y_train = y_val.copy()

        # Extract posterior means
        posterior = trace.posterior
        self.sigma_v_ = float(posterior["sigma_v"].mean().values)
        self.sigma_u_ = float(posterior["sigma_u"].mean().values)

        # Frontier posterior: the mean of y, shifted by the mean inefficiency
        sign = 1.0 if self.cost else -1.0
        level = mean_inefficiency(posterior["sigma_u"], self.inefficiency)
        frontier = posterior["mu"] - sign * level
        self._mu_posterior_mean: FloatArray = frontier.mean(
            dim=("chain", "draw")
        ).values
        self.max_rhat_ = self._check_convergence(
            posterior[["sigma_v", "sigma_u"]].assign(frontier=frontier)
        )

        # u posterior for TE computation, shape (chains, draws, n)
        u_posterior = draw_inefficiency(
            sign * (y_val - frontier.transpose("chain", "draw", ...).values),
            posterior["sigma_v"].values,
            posterior["sigma_u"].values,
            self.inefficiency,
            np.random.default_rng(self.seed),
        )
        self._u_posterior = u_posterior.reshape(-1, n_obs)  # (total_draws, n)
        te_posterior = np.exp(-self._u_posterior)
        self._te_posterior = te_posterior

        self.log_likelihood_ = self._plug_in_log_likelihood(
            y_val, self._mu_posterior_mean
        )

        self.n_features_in_ = X_val.shape[1]
        self.is_fitted_ = True
        self._n_obs = n_obs

        # Precompute mean efficiency
        self._mean_efficiency = float(np.mean(te_posterior))

        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Predict frontier values (posterior mean).

        For in-sample data, returns the stored posterior mean.
        For out-of-sample, uses JLMS with posterior mean sigmas.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        FloatArray
            Predicted frontier values of shape ``(n_samples,)``.
        """
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)

        # Check if in-sample (same data as training)
        if X_arr.shape == self._X_train.shape and np.allclose(X_arr, self._X_train):
            return self._mu_posterior_mean.copy()

        # Out-of-sample prediction not yet supported for BART
        msg = (
            "Out-of-sample prediction is not yet supported for "
            "BARTFrontierSFA. Pass the training data."
        )
        raise NotImplementedError(msg)

    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate technical efficiency (posterior mean).

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Technical efficiency in ``(0, 1]`` of shape ``(n_samples,)``.
        """
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        # In-sample: use direct posterior mean of exp(-u)
        if (
            X_arr.shape == self._X_train.shape
            and np.allclose(X_arr, self._X_train)
            and np.allclose(y_arr, self._y_train)
        ):
            result: FloatArray = np.mean(self._te_posterior, axis=0)
            return result

        # Out-of-sample: JLMS with posterior mean sigmas
        u_hat = self.get_inefficiency(X_arr, y_arr)
        te: FloatArray = np.exp(-u_hat)
        return te

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate inefficiency u (posterior mean or JLMS).

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Non-negative inefficiency estimates of shape ``(n_samples,)``.
        """
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        # In-sample: posterior mean of u
        if (
            X_arr.shape == self._X_train.shape
            and np.allclose(X_arr, self._X_train)
            and np.allclose(y_arr, self._y_train)
        ):
            u_mean: FloatArray = np.mean(self._u_posterior, axis=0)
            return u_mean

        # Out-of-sample: JLMS
        pred = self.predict(X_arr)
        epsilon = y_arr - pred
        dist = self._get_distribution()
        if self.cost:
            return dist.conditional_mean(-epsilon, self.sigma_v_, self.sigma_u_)
        return dist.conditional_mean(epsilon, self.sigma_v_, self.sigma_u_)

    def get_noise(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate noise component v.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Observed output of shape ``(n_samples,)``.

        Returns
        -------
        FloatArray
            Estimated noise values of shape ``(n_samples,)``.
        """
        self._check_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        pred = self.predict(X_arr)
        epsilon = y_arr - pred
        u_hat = self.get_inefficiency(X_arr, y_arr)

        if self.cost:
            return epsilon - u_hat
        return epsilon + u_hat

    def log_likelihood(self) -> float:
        """Return the approximate log-likelihood.

        Returns
        -------
        float
            Log-likelihood computed from posterior mean estimates.
        """
        self._check_fitted()
        return self.log_likelihood_

    def summary(self) -> SFASummary:
        """Return a summary of the fitted model.

        Returns
        -------
        SFASummary
            Frozen dataclass with model diagnostics.
        """
        self._check_fitted()

        return SFASummary(
            n_obs=self._n_obs,
            n_params=self.n_trees + 2,
            log_likelihood=self.log_likelihood_,
            aic=float("nan"),
            bic=float("nan"),
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type=_FRONTIER_TYPE,
            inefficiency_dist=self.inefficiency,
        )

    # -- Bayesian-specific methods ------------------------------------------

    def credible_interval(
        self,
        X: FloatArray,
        y: FloatArray,
        *,
        alpha: float = 0.05,
    ) -> tuple[FloatArray, FloatArray]:
        """Compute credible intervals for technical efficiency.

        Raises ``NotImplementedError`` for data other than the training data,
        because the posterior draws exist only for those observations.

        Parameters
        ----------
        X : FloatArray
            Training inputs of shape ``(n_samples, n_features)``.
        y : FloatArray
            Training output of shape ``(n_samples,)``.
        alpha : float
            Significance level. Default 0.05 gives a 95% credible interval.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            ``(lower, upper)`` bounds of shape ``(n_samples,)``.
        """
        self._check_fitted()
        if not (0.0 < alpha < 1.0):
            msg = f"alpha must be in (0, 1), got {alpha!r}"
            raise ValueError(msg)

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        # In-sample: use posterior TE draws directly
        if (
            X_arr.shape == self._X_train.shape
            and np.allclose(X_arr, self._X_train)
            and np.allclose(y_arr, self._y_train)
        ):
            lower = np.quantile(self._te_posterior, alpha / 2, axis=0)
            upper = np.quantile(self._te_posterior, 1 - alpha / 2, axis=0)
            return np.maximum(lower, 0.0), np.minimum(upper, 1.0)

        msg = "Credible intervals are only available for the training data."
        raise NotImplementedError(msg)
