"""Neural Network Stochastic Frontier Analysis with joint estimation.

Implements ``NNFrontierSFA``, which simultaneously optimises an MLP frontier
and SFA error-decomposition parameters (σ_v, σ_u) by maximising the
composed-error log-likelihood via PyTorch autograd.

Two-phase optimisation:
1. **MSE pre-training** — warm-start the NN weights with Adam.
2. **SFA fine-tuning** — switch to the SFA NLL loss, plus a penalty on the
   weights, with L-BFGS.

Inputs are standardised internally.  Monotonicity (∂f/∂x_j ≥ 0) can be
enforced architecturally via ``MonotonicMLP`` (non-negative weights with
convex and concave units).

Requires ``torch`` (install via ``pip install ml-sfa[nn]``).
"""

from __future__ import annotations

import warnings
from typing import Self

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

from ml_sfa._types import FloatArray, InefficiencyType
from ml_sfa.models._sfa_loss import (
    sfa_nll_exponential,
    sfa_nll_half_normal,
    sfa_nll_truncated_normal,
)
from ml_sfa.models.base import BaseSFAEstimator, SFASummary
from ml_sfa.utils.constraints import MonotonicLinear, MonotonicMLP
from ml_sfa.utils.distributions import (
    MAX_LOG_SIGMA,
    MAX_MU_RATIO,
    Exponential,
    HalfNormal,
    InefficiencyDistribution,
    TruncatedNormal,
)

__all__ = ["NNFrontierSFA"]

# ---------------------------------------------------------------------------
# Internal NN module
# ---------------------------------------------------------------------------


# Spread of an input relative to its size, below which it counts as constant.
_MIN_RELATIVE_SPREAD = 1e-10


# Restarts of the scales: number of rounds, sigma_u relative to the spread of the
# residuals, and the smallest gain in log-likelihood that counts.
_MAX_RESTARTS = 5
_RESTART_RATIOS = (0.3, 1.0, 1.6)
_MIN_IMPROVEMENT = 0.01

# Default penalties on the squared weights during fine-tuning, chosen on simulated
# data that docs/benchmarks.md does not use.
_PENALTY_MONOTONIC = 0.3
_PENALTY_UNRESTRICTED = 1.0
# Fine-tuning epochs after which the starts are compared. Only the best one
# continues, which gives nearly the same result in a fraction of the time.
_SCREENING_EPOCHS = 20
# Below this sigma_v / sigma_u, the model has practically no noise.
_MIN_NOISE_RATIO = 0.01
_HIDDEN_DIMS = (64, 32)


def _tensor(values: FloatArray) -> torch.Tensor:
    """Copy an array; PyTorch cannot read reversed views such as ``X[::-1]``."""
    return torch.tensor(np.ascontiguousarray(values), dtype=torch.float64)


def _bounded(log_sigma: torch.Tensor) -> torch.Tensor:
    """Limit a log scale to the range used by ``ParametricSFA``."""
    return log_sigma.clamp(-MAX_LOG_SIGMA, MAX_LOG_SIGMA)


class _FrontierNet(nn.Module):
    """Internal MLP + learnable sigma parameters.

    Parameters
    ----------
    in_dim : int
        Number of input features.
    hidden_dims : list[int]
        Hidden layer widths.
    monotonic : bool
        If ``True`` use ``MonotonicMLP``; otherwise a standard MLP.
    estimate_mu : bool
        If ``True`` add the location of the truncated-normal distribution.
    """

    x_mean: torch.Tensor
    x_scale: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        monotonic: bool = True,
        estimate_mu: bool = False,
    ) -> None:
        super().__init__()

        if monotonic:
            self.net: nn.Module = MonotonicMLP(in_dim, hidden_dims)
        else:
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.Softplus())
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        self.log_sigma_v = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.log_sigma_u = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("x_mean", torch.zeros(in_dim, dtype=torch.float64))
        self.register_buffer("x_scale", torch.ones(in_dim, dtype=torch.float64))
        self.raw_mu: nn.Parameter | None = None
        if estimate_mu:
            self.raw_mu = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def standardise_with(self, X: torch.Tensor) -> None:
        """Use the mean and scale of *X* for all later inputs.

        Columns that are constant up to rounding errors keep the scale 1.
        """
        spread = X.amax(dim=0) - X.amin(dim=0)
        varies = spread > _MIN_RELATIVE_SPREAD * X.abs().amax(dim=0)
        scale = X.std(dim=0, correction=0)
        self.x_mean = X.mean(dim=0)
        self.x_scale = torch.where(varies, scale, torch.ones_like(scale))

    def intercept(self) -> nn.Parameter:
        """Bias of the output layer, which shifts the whole frontier."""
        layers = self.net.net if isinstance(self.net, MonotonicMLP) else self.net
        bias = list(layers.children())[-1].bias
        assert isinstance(bias, nn.Parameter)
        return bias

    def squared_weights(self) -> torch.Tensor:
        """Sum of the squared weights, without bias terms."""
        total = torch.zeros((), dtype=torch.float64)
        for layer in self.net.modules():
            if isinstance(layer, MonotonicLinear):
                total = total + layer.weight().square().sum()
            elif isinstance(layer, nn.Linear):
                total = total + layer.weight.square().sum()
        return total

    def mu(self) -> torch.Tensor:
        """Location before truncation, bounded relative to sigma_u."""
        if self.raw_mu is None:
            return torch.zeros((), dtype=torch.float64)
        ratio = MAX_MU_RATIO * torch.tanh(self.raw_mu / MAX_MU_RATIO)
        return ratio * torch.exp(_bounded(self.log_sigma_u))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict frontier values.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(n, p)``.

        Returns
        -------
        torch.Tensor
            Frontier predictions of shape ``(n,)``.
        """
        standardised = (x - self.x_mean) / self.x_scale
        result: torch.Tensor = self.net(standardised).squeeze(-1)
        return result


# ---------------------------------------------------------------------------
# NNFrontierSFA estimator
# ---------------------------------------------------------------------------


class NNFrontierSFA(BaseSFAEstimator):
    """Joint-estimation NN-SFA estimator.

    Simultaneously optimises a neural-network frontier and SFA error
    decomposition via maximum likelihood.

    Parameters
    ----------
    inefficiency : InefficiencyType
        Inefficiency distribution: ``"half-normal"``, ``"truncated-normal"``,
        or ``"exponential"``.
    cost : bool
        If ``True``, estimate a cost frontier.
    hidden_dims : list[int] or None
        Hidden layer widths for the frontier MLP. ``None`` means ``[64, 32]``.
    monotonic : bool
        If ``True``, enforce monotonicity via non-negative weight constraints.
    pretrain_epochs : int
        Number of MSE pre-training epochs (Phase 0).
    finetune_epochs : int
        Largest number of SFA NLL fine-tuning epochs (Phase 1). It stops earlier
        when the likelihood no longer improves. Starts are compared after 20
        epochs, and only the best one continues.
    pretrain_lr : float
        Adam learning rate for pre-training.
    weight_decay : float
        L2 regularisation for pre-training.
    finetune_penalty : float or None
        Penalty on the sum of the squared weights during fine-tuning. It keeps
        the frontier from following single observations, which would leave no
        noise. Its effect depends on the units of ``y``, which should be a
        logarithm. ``None`` means 0.3 for ``monotonic=True`` and 1.0 otherwise.
    n_inits : int
        Number of random initialisations. The best penalised log-likelihood wins.
    seed : int or None
        Random seed for reproducibility.

    Attributes (set after ``fit``)
    ----------
    sigma_v_, sigma_u_ : float
        Estimated scales of noise and inefficiency.
    mu_ : float
        Estimated location of the normal distribution before truncation. Set
        only for ``inefficiency="truncated-normal"``. ``mu_ / sigma_u_`` is
        limited to [-10, 10] because larger values are not identified.
    """

    # frontier param is fixed to "nn" for this class
    _FRONTIER_TYPE = "nn"

    def __init__(
        self,
        inefficiency: InefficiencyType = "half-normal",
        *,
        cost: bool = False,
        hidden_dims: list[int] | None = None,
        monotonic: bool = True,
        pretrain_epochs: int = 200,
        finetune_epochs: int = 100,
        pretrain_lr: float = 1e-3,
        weight_decay: float = 1e-4,
        finetune_penalty: float | None = None,
        n_inits: int = 5,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            frontier="cobb-douglas",  # placeholder; overridden in summary
            inefficiency=inefficiency,
            cost=cost,
        )
        self.hidden_dims = hidden_dims
        self.monotonic = monotonic
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.pretrain_lr = pretrain_lr
        self.weight_decay = weight_decay
        self.finetune_penalty = finetune_penalty
        self.n_inits = n_inits
        self.seed = seed

    # -- private helpers ----------------------------------------------------

    def _get_distribution(self) -> InefficiencyDistribution:
        """Return the distribution object for JLMS estimation."""
        if self.inefficiency == "half-normal":
            return HalfNormal()
        if self.inefficiency == "truncated-normal":
            return TruncatedNormal(mu=self.mu_)
        if self.inefficiency == "exponential":
            return Exponential()
        msg = f"Unsupported inefficiency distribution: {self.inefficiency!r}"
        raise ValueError(msg)

    def _compute_nll(
        self,
        epsilon: torch.Tensor,
        log_sigma_v: torch.Tensor,
        log_sigma_u: torch.Tensor,
        mu: torch.Tensor,
    ) -> torch.Tensor:
        """Compute NLL for the configured distribution."""
        log_sigma_v = _bounded(log_sigma_v)
        log_sigma_u = _bounded(log_sigma_u)
        if self.inefficiency == "half-normal":
            return sfa_nll_half_normal(
                epsilon, log_sigma_v, log_sigma_u, cost=self.cost
            )
        if self.inefficiency == "exponential":
            return sfa_nll_exponential(
                epsilon, log_sigma_v, log_sigma_u, cost=self.cost
            )
        if self.inefficiency == "truncated-normal":
            return sfa_nll_truncated_normal(
                epsilon, log_sigma_v, log_sigma_u, mu=mu, cost=self.cost
            )
        msg = f"Unsupported: {self.inefficiency!r}"  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    def _penalty(self, net: _FrontierNet) -> torch.Tensor | float:
        """Penalty that fine-tuning adds to the NLL."""
        factor = self.finetune_penalty
        if factor is None:
            factor = _PENALTY_MONOTONIC if self.monotonic else _PENALTY_UNRESTRICTED
        return factor * net.squared_weights() if factor > 0.0 else 0.0

    def _build_net(self, in_dim: int) -> _FrontierNet:
        """Build a new _FrontierNet with the configured architecture."""
        return _FrontierNet(
            in_dim=in_dim,
            hidden_dims=list(
                _HIDDEN_DIMS if self.hidden_dims is None else self.hidden_dims
            ),
            monotonic=self.monotonic,
            estimate_mu=self.inefficiency == "truncated-normal",
        ).double()

    def _init_sigmas(
        self, net: _FrontierNet, X_t: torch.Tensor, y_t: torch.Tensor
    ) -> None:
        """Initialise log_sigma_v/u from MSE residual variance."""
        with torch.no_grad():
            pred = net(X_t)
            residuals = y_t - pred
            var_e = max(float(residuals.var()), 1e-6)
            half_var = float(np.sqrt(var_e / 2.0))
            net.log_sigma_v.fill_(float(np.log(max(half_var, 1e-8))))
            net.log_sigma_u.fill_(float(np.log(max(half_var, 1e-8))))

    def _pretrain(
        self,
        net: _FrontierNet,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
    ) -> None:
        """Phase 0: MSE pre-training with Adam."""
        optimizer = torch.optim.Adam(
            net.parameters(),
            lr=self.pretrain_lr,
            weight_decay=self.weight_decay,
        )
        for _ in range(self.pretrain_epochs):
            optimizer.zero_grad()
            pred = net(X_t)
            loss = torch.nn.functional.mse_loss(pred, y_t)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()

    def _finetune(
        self,
        net: _FrontierNet,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
        epochs: int,
    ) -> float:
        """Phase 1: SFA NLL fine-tuning with L-BFGS.

        Returns
        -------
        float
            Final negative log-likelihood value, including the penalty.
        """
        optimizer = torch.optim.LBFGS(
            net.parameters(),
            lr=1.0,
            max_iter=20,
            line_search_fn="strong_wolfe",
        )

        previous_nll = float("inf")
        _REL_TOL = 1e-6

        for _ in range(epochs):

            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                pred = net(X_t)
                eps = y_t - pred
                nll = self._compute_nll(eps, net.log_sigma_v, net.log_sigma_u, net.mu())
                nll = nll + self._penalty(net)
                nll.backward()  # type: ignore[no-untyped-call]
                return nll

            # step() returns the loss before the update.
            loss = optimizer.step(closure)  # type: ignore[no-untyped-call]
            current_nll = float(loss.detach())
            change = abs(current_nll - previous_nll)
            if change / (abs(previous_nll) + 1e-10) < _REL_TOL:
                break
            previous_nll = current_nll

        with torch.no_grad():
            nll = self._compute_nll(
                y_t - net(X_t), net.log_sigma_v, net.log_sigma_u, net.mu()
            )
            nll = nll + self._penalty(net)
        return float(nll)

    def _restart_scales(
        self, net: _FrontierNet, X_t: torch.Tensor, y_t: torch.Tensor, nll: float
    ) -> float:
        """Leave solutions where the optimiser stopped too early.

        ``sigma_u = 0`` is a stationary point of the likelihood, so fine-tuning
        can end there although a positive value is better.  With the shape of the
        frontier fixed, only the intercept and the two scales remain, and
        trying several starting values is cheap.  Fine-tuning continues from the
        best one if it improves the likelihood.

        Returns
        -------
        float
            Final value, never higher than *nll*. Both include the penalty.
        """
        with torch.no_grad():
            residuals = y_t - net(X_t)
        spread = max(float(residuals.std()), 1e-8)
        side = -1.0 if self.cost else 1.0
        log_scales = (net.log_sigma_v, net.log_sigma_u)

        def profile(params: np.ndarray) -> float:
            with torch.no_grad():
                net.log_sigma_v.fill_(params[1])
                net.log_sigma_u.fill_(params[2])
                value = self._compute_nll(
                    residuals - params[0] * spread, *log_scales, net.mu()
                )
                value = value + self._penalty(net)
            return float(value)

        for _ in range(_MAX_RESTARTS):
            saved = {k: v.clone() for k, v in net.state_dict().items()}
            centre = float(residuals.mean())
            starts = [
                [
                    centre / spread + side * 0.8 * ratio,
                    np.log(spread * 0.7),
                    np.log(spread * ratio),
                ]
                for ratio in _RESTART_RATIOS
            ]
            best = min(
                (minimize(profile, s, method="Nelder-Mead") for s in starts),
                key=lambda result: float(result.fun),
            )
            if not best.fun < nll - _MIN_IMPROVEMENT:
                net.load_state_dict(saved)
                break
            profile(best.x)  # sets the scales
            with torch.no_grad():
                net.intercept().add_(best.x[0] * spread)
            candidate = self._finetune(net, X_t, y_t, self.finetune_epochs)
            if not candidate < nll:
                net.load_state_dict(saved)
                break
            nll = candidate
            with torch.no_grad():
                residuals = y_t - net(X_t)
        return nll

    def _fit_single(
        self,
        X_t: torch.Tensor,
        y_t: torch.Tensor,
        seed: int,
    ) -> tuple[_FrontierNet, float]:
        """Run a single initialisation: pretrain + finetune.

        Returns
        -------
        tuple[_FrontierNet, float]
            Fitted network and its final NLL, including the penalty.
        """
        torch.manual_seed(seed)
        net = self._build_net(X_t.shape[1])
        net.standardise_with(X_t)

        self._pretrain(net, X_t, y_t)
        self._init_sigmas(net, X_t, y_t)
        epochs = min(self.finetune_epochs, _SCREENING_EPOCHS)
        nll = self._finetune(net, X_t, y_t, epochs)

        return net, nll

    # -- public interface ---------------------------------------------------

    def fit(self, X: FloatArray, y: FloatArray) -> Self:
        """Fit the joint NN-SFA model.

        Runs ``n_inits`` random initialisations, each with MSE pre-training
        followed by SFA NLL fine-tuning.  The result with the highest
        penalised log-likelihood is retained.

        Warns
        -----
        UserWarning
            If the fit has practically no noise.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.
        y : FloatArray
            Logarithm of the output, or of the cost with ``cost=True``, of shape
            ``(n_samples,)``.

        Returns
        -------
        Self
            The fitted estimator.
        """
        X_val, y_val = self._validate_data(X, y)

        if self.n_inits < 1:
            msg = f"n_inits must be at least 1, got {self.n_inits}."
            raise ValueError(msg)

        penalty = self.finetune_penalty
        if penalty is not None and not 0.0 <= penalty < float("inf"):
            msg = f"finetune_penalty must be finite and at least 0, got {penalty}."
            raise ValueError(msg)
        X_t = _tensor(X_val)
        y_t = _tensor(y_val)

        if self.seed is not None:
            base_seed = self.seed
        else:
            import random

            base_seed = random.randint(0, 2**31)

        best_net: _FrontierNet | None = None
        best_nll = float("inf")

        for i in range(self.n_inits):
            net, nll = self._fit_single(X_t, y_t, seed=base_seed + i)
            if np.isfinite(nll) and nll < best_nll:
                best_nll = nll
                best_net = net

        if best_net is None:
            msg = (
                f"The log-likelihood is not finite for any of the {self.n_inits} "
                "initialisations. Check y for extreme values, or increase n_inits."
            )
            raise RuntimeError(msg)

        remaining = self.finetune_epochs - _SCREENING_EPOCHS
        if remaining > 0:
            best_nll = self._finetune(best_net, X_t, y_t, remaining)
        best_nll = self._restart_scales(best_net, X_t, y_t, best_nll)

        # Store fitted attributes
        self._net = best_net
        self.sigma_v_ = float(torch.exp(_bounded(best_net.log_sigma_v)).item())
        self.sigma_u_ = float(torch.exp(_bounded(best_net.log_sigma_u)).item())
        if self.inefficiency == "truncated-normal":
            self.mu_ = float(best_net.mu().item())
        elif hasattr(self, "mu_"):
            del self.mu_  # from an earlier fit with another distribution
        with torch.no_grad():
            self.log_likelihood_ = float(self._penalty(best_net)) - best_nll
        self.n_features_in_ = X_val.shape[1]
        self.is_fitted_ = True
        self._n_obs = X_val.shape[0]

        # Precompute mean efficiency
        te = np.exp(-self._inefficiency(X_val, y_val))
        self._mean_efficiency = float(np.mean(te))

        if self.sigma_v_ < _MIN_NOISE_RATIO * self.sigma_u_:
            msg = (
                "The fit has almost no noise (sigma_v_ is below 1% of sigma_u_), so "
                "every deviation from the frontier counts as inefficiency. A larger "
                "finetune_penalty may help."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        """Predict frontier values.

        Parameters
        ----------
        X : FloatArray
            Input matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        FloatArray
            Predicted frontier values of shape ``(n_samples,)``.
        """
        return self._predict(self._check_X(X))

    def _predict(self, X: FloatArray) -> FloatArray:
        """``predict`` for inputs that are already checked."""
        X_t = _tensor(X)
        with torch.no_grad():
            pred = self._net(X_t).numpy()
        return pred  # type: ignore[no-any-return]

    def efficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate technical efficiency via JLMS.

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
        u_hat = self.get_inefficiency(X, y)
        return np.exp(-u_hat)

    def get_inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Estimate inefficiency u via JLMS conditional mean.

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
        return self._inefficiency(*self._check_X_y(X, y))

    def _inefficiency(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """JLMS estimates of ``u`` for data that are already checked."""
        epsilon = y - self._predict(X)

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
        X_arr, y_arr = self._check_X_y(X, y)
        epsilon = y_arr - self._predict(X_arr)
        u_hat = self._inefficiency(X_arr, y_arr)

        if self.cost:
            return epsilon - u_hat
        return epsilon + u_hat

    def log_likelihood(self) -> float:
        """Return the maximised log-likelihood.

        Returns
        -------
        float
            Log-likelihood value.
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

        n_params = sum(p.numel() for p in self._net.parameters())
        n_obs = self._n_obs
        ll = self.log_likelihood_

        aic_val = -2.0 * ll + 2.0 * n_params
        bic_val = -2.0 * ll + n_params * float(np.log(n_obs))

        return SFASummary(
            n_obs=n_obs,
            n_params=n_params,
            log_likelihood=ll,
            aic=aic_val,
            bic=bic_val,
            sigma_v=self.sigma_v_,
            sigma_u=self.sigma_u_,
            mean_efficiency=self._mean_efficiency,
            frontier_type=self._FRONTIER_TYPE,
            inefficiency_dist=self.inefficiency,
        )
