"""SFA models with ML extensions."""

from ml_sfa.models._inference import InefficiencyTest
from ml_sfa.models.base import BaseSFAEstimator, SFASummary
from ml_sfa.models.corrected_ols import CorrectedOLS
from ml_sfa.models.kernel_frontier import KernelSFA
from ml_sfa.models.parametric import ParametricSFA

__all__ = [
    "BARTFrontierSFA",
    "BaseSFAEstimator",
    "CorrectedOLS",
    "InefficiencyTest",
    "KernelSFA",
    "NNFrontierSFA",
    "ParametricSFA",
    "SFASummary",
    "StoNED",
]


def __getattr__(name: str) -> object:
    """Lazy import for optional-dependency models."""
    if name == "NNFrontierSFA":
        from ml_sfa.models.nn_frontier import NNFrontierSFA

        return NNFrontierSFA
    if name == "BARTFrontierSFA":
        from ml_sfa.models.bart_frontier import BARTFrontierSFA

        return BARTFrontierSFA
    if name == "StoNED":
        from ml_sfa.models.stoned import StoNED

        return StoNED
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
