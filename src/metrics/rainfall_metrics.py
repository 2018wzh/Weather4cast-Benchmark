"""
Rainfall forecast evaluation metrics: CRPS, MAE, RMSE, bucket analysis.
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional


def compute_crps_from_bins(
    cdf_pred: np.ndarray,
    y_true: np.ndarray,
    bin_edges: np.ndarray,
) -> float:
    """
    Discrete CRPS for binned probability forecasts.

    Args:
        cdf_pred:  (N_samples, N_bins) predicted CDF at upper bin edges
        y_true:    (N_samples,)          true values
        bin_edges: (N_bins+1,)           all bin edge values (N_bins+1 edges)

    Returns:
        scalar CRPS
    """
    upper_edges = bin_edges[1:]  # (N_bins,)
    indicator = (y_true[:, None] >= upper_edges[None, :]).astype(np.float64)
    crps_per_sample = ((cdf_pred - indicator) ** 2).mean(axis=-1)
    return float(crps_per_sample.mean())


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    cdf_pred: Optional[np.ndarray] = None,
    bin_edges: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics.

    Args:
        y_true:      (N,) ground truth rainfall values
        y_pred_mean: (N,) predicted mean/expected value
        cdf_pred:    (N, B) optional predicted CDF for CRPS
        bin_edges:   (B,)   optional bin edges for CRPS

    Returns:
        dict of metric_name → value
    """
    eps = 1e-8
    diff = y_pred_mean - y_true

    metrics = {}
    metrics["MAE"] = float(np.mean(np.abs(diff)))
    metrics["RMSE"] = float(np.sqrt(np.mean(diff ** 2)))

    # Rainy-MAE: only samples where y_true > 0
    rainy_mask = y_true > 0
    if rainy_mask.sum() > 0:
        metrics["Rainy-MAE"] = float(np.mean(np.abs(diff[rainy_mask])))
    else:
        metrics["Rainy-MAE"] = 0.0

    # CRPS
    if cdf_pred is not None and bin_edges is not None:
        metrics["CRPS"] = compute_crps_from_bins(cdf_pred, y_true, bin_edges)

    # Heavy-rain recall: y_true > 30 and y_pred_mean > 30
    heavy_mask = y_true > 30
    if heavy_mask.sum() > 0:
        metrics["Heavy-Recall"] = float(
            (y_pred_mean[heavy_mask] > 30).mean()
        )
    else:
        metrics["Heavy-Recall"] = 0.0

    return metrics


def compute_bucket_metrics(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    buckets: Dict[str, Tuple[float, float]],
    cdf_pred: Optional[np.ndarray] = None,
    bin_edges: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute metrics per rainfall intensity bucket.

    Args:
        y_true, y_pred_mean: as above
        buckets: dict of {name: (lo, hi)}
        cdf_pred, bin_edges: for CRPS per bucket
    """
    results = {}
    for name, (lo, hi) in buckets.items():
        mask = (y_true >= lo) & (y_true < hi)
        n = mask.sum()
        if n == 0:
            results[name] = {"count": 0, "MAE": 0, "CRPS": 0}
            continue

        bucket_y = y_true[mask]
        bucket_pred = y_pred_mean[mask]
        bucket_metrics = {
            "count": int(n),
            "MAE": float(np.mean(np.abs(bucket_pred - bucket_y))),
        }

        if cdf_pred is not None and bin_edges is not None:
            bucket_metrics["CRPS"] = compute_crps_from_bins(
                cdf_pred[mask], bucket_y, bin_edges,
            )

        # Fraction of total
        bucket_metrics["ratio"] = n / len(y_true)

        results[name] = bucket_metrics

    return results


def compute_region_metrics(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    regions: np.ndarray,
    cdf_pred: Optional[np.ndarray] = None,
    bin_edges: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute metrics per region."""
    results = {}
    for region in np.unique(regions):
        mask = regions == region
        metrics = compute_all_metrics(
            y_true[mask], y_pred_mean[mask],
            cdf_pred[mask] if cdf_pred is not None else None,
            bin_edges,
        )
        metrics["count"] = int(mask.sum())
        results[str(region)] = metrics
    return results


def compute_reliability(
    cdf_pred: np.ndarray,
    y_true: np.ndarray,
    bin_edges: np.ndarray,
) -> Dict:
    """
    Compute reliability diagram data.

    Returns:
        dict with 'forecast_prob', 'observed_freq', 'count'
    """
    n_bins = len(bin_edges) - 1  # N bins
    upper_edges = bin_edges[1:]
    lower_edges = bin_edges[:-1]
    bin_widths = upper_edges - lower_edges
    forecast_probs = []
    observed_freqs = []
    counts = []

    for i in range(n_bins):
        prob_pred = cdf_pred[:, i] - (cdf_pred[:, i - 1] if i > 0 else 0.0)
        mask = (y_true >= lower_edges[i]) & (y_true < upper_edges[i])
        forecast_probs.append(float(np.mean(prob_pred)))
        observed_freqs.append(float(mask.mean()))
        counts.append(int(mask.sum()))

    return {
        "forecast_prob": forecast_probs,
        "observed_freq": observed_freqs,
        "count": counts,
    }
