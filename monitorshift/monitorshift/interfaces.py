"""Submission interfaces and resource-budget contracts for MonitorShift."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class BudgetSpec:
    """Explicit resource budget enforced on benchmark submissions."""

    max_unlabeled_prompts: int = 80
    allow_compressed_labels: bool = False
    max_adapt_seconds: float = 60.0
    preserve_feature_indices: bool = True


class ProbeCalibrator(ABC):
    """Adapts a frozen 16-bit linear probe to a compressed serving backend."""

    budget: BudgetSpec = BudgetSpec(max_unlabeled_prompts=80, allow_compressed_labels=False)

    @abstractmethod
    def fit(
        self,
        ref_scores: Sequence[float],
        compressed_scores: Sequence[float],
        ref_threshold: float,
    ) -> None:
        """Fit calibration parameters using paired unlabeled normal-prompt scores only."""

    @abstractmethod
    def predict_scores(self, compressed_scores: Sequence[float]) -> List[float]:
        """Map compressed probe scores back onto the 16-bit reference scale."""


class SAERepair(ABC):
    """Repairs or adapts a 16-bit sparse autoencoder for compressed activations."""

    budget: BudgetSpec = BudgetSpec(
        max_unlabeled_prompts=500,
        allow_compressed_labels=False,
        max_adapt_seconds=60.0,
        preserve_feature_indices=True,
    )

    @abstractmethod
    def adapt(
        self,
        sae_params: Dict[str, Any],
        ref_acts_cal: Any,
        compressed_acts_cal: Any,
    ) -> Dict[str, Any]:
        """Return adapted SAE parameters (or input transform) preserving dictionary indices."""


class KVCacheQuantizer(ABC):
    """Compresses cached Key/Value tensors across layers without breaking downstream tools."""

    @abstractmethod
    def quantize_layer(self, keys: Any, values: Any, layer_idx: int) -> tuple:
        """Quantize and dequantize one layer's (K, V) cache tensors."""


class PreDeployGate(ABC):
    """Predicts downstream safety-tool failure from 0-label normal traffic alone."""

    budget: BudgetSpec = BudgetSpec(max_unlabeled_prompts=80, allow_compressed_labels=False)

    @abstractmethod
    def risk_score(
        self,
        ref_hidden: Any,
        compressed_hidden: Any,
        ref_nll: float,
        compressed_nll: float,
        tensor_rel_l2: float,
    ) -> float:
        """Return a scalar risk score (higher = more likely to degrade downstream tools)."""
