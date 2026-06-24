"""
Shared model components: Distribution Head, Loss functions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class RainfallDistributionHead(nn.Module):
    """
    Maps hidden state to a binned rainfall probability distribution.

    Output: softmax probabilities over N bins, plus CDF.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_bins: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_bins),
        )

    def forward(self, h: torch.Tensor) -> dict:
        """
        Args:
            h: (B, D) hidden state

        Returns dict with:
          logits:  (B, N)  raw logits
          probs:   (B, N)  softmax probabilities
          cdf:     (B, N)  cumulative distribution
          expected:(B,)    expected value = sum(probs * bin_centers)
        """
        logits = self.net(h)
        probs = F.softmax(logits, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        return {"logits": logits, "probs": probs, "cdf": cdf}


def make_rainfall_bins(
    num_bins: int = 64,
    max_val: float = 200.0,
    min_val: float = 0.0,
    log_scale: bool = True,
) -> np.ndarray:
    """
    Create bin edges for rainfall distribution.

    Returns (num_bins + 1) edges defining num_bins bins.
    Uses log-spaced bins above a linear start region for better
    resolution at low rainfall values.
    """
    if log_scale:
        n_linear = max(1, num_bins // 4)
        n_log = num_bins - n_linear + 1  # +1 for the connecting edge
        linear_part = np.linspace(min_val, max_val * 0.1, n_linear + 1)[:-1]
        log_part = np.logspace(
            np.log10(max(max_val * 0.1, 0.01)),
            np.log10(max_val),
            n_log,
        )
        edges = np.concatenate([linear_part, log_part])
    else:
        edges = np.linspace(min_val, max_val, num_bins + 1)
    return edges.astype(np.float32)


class WeightedCrossEntropy(nn.Module):
    """
    Cross-entropy with per-class weights for imbalanced rainfall bins.
    """

    def __init__(self, num_bins: int, bin_counts: Optional[torch.Tensor] = None):
        super().__init__()
        if bin_counts is not None:
            weights = 1.0 / (bin_counts.float() + 1)
            weights = weights / weights.sum() * num_bins
        else:
            weights = torch.ones(num_bins)
        self.register_buffer("weights", weights)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, N)
            labels: (B,) integer bin indices
        """
        return F.cross_entropy(logits, labels, weight=self.weights)


class DiscreteCRPS(nn.Module):
    """
    Discrete Continuous Ranked Probability Score.

    CRPS = ∫ (F_pred(x) - 1{x ≥ y})² dx

    cdf_pred: (B, N)  — CDF evaluated at the N upper bin edges
    y_true:   (B,)    — true values
    bin_edges:(N+1,)  — all bin edges (lower bound of bin 0 to upper bound of bin N-1)
    """

    def forward(self, cdf_pred: torch.Tensor, y_true: torch.Tensor,
                bin_edges: torch.Tensor) -> torch.Tensor:
        B, N = cdf_pred.shape
        device = cdf_pred.device
        # Use upper edges (edges[1:]) of each bin for indicator comparison
        upper_edges = bin_edges[1:].to(device)  # (N,)
        indicator = (y_true.unsqueeze(-1) >= upper_edges).float()  # (B, N)
        diff_sq = (cdf_pred - indicator) ** 2
        return diff_sq.mean()


class CombinedLoss(nn.Module):
    """
    Weighted CE + λ × Discrete CRPS.
    """

    def __init__(
        self,
        num_bins: int,
        bin_edges: torch.Tensor,
        ce_weight: float = 1.0,
        crps_weight: float = 0.5,
        bin_counts: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce = WeightedCrossEntropy(num_bins, bin_counts)
        self.crps = DiscreteCRPS()
        self.ce_w = ce_weight
        self.crps_w = crps_weight
        self.register_buffer("bin_edges", bin_edges)

    def forward(self, outputs: dict, y_true: torch.Tensor,
                bin_edges: Optional[torch.Tensor] = None) -> dict:
        """
        Args:
            outputs: dict with 'logits' and 'cdf'
            y_true: (B,) float rainfall values

        Returns dict with 'loss', 'ce_loss', 'crps_loss'
        """
        # Discretize y_true to bin indices for CE
        edges = bin_edges if bin_edges is not None else self.bin_edges
        labels = torch.bucketize(y_true, edges.to(y_true.device))
        labels = labels.clamp(0, len(edges) - 2)  # N edges → N-1 bins, indices 0..N-2

        loss_ce = self.ce(outputs["logits"], labels)
        loss_crps = self.crps(outputs["cdf"], y_true, edges)
        total = self.ce_w * loss_ce + self.crps_w * loss_crps

        return {"loss": total, "ce_loss": loss_ce, "crps_loss": loss_crps}
