"""
Evaluation script for trained models.
Usage: python scripts/evaluate.py --checkpoint outputs/chronos2_echo/best.ckpt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data import RainfallDataset
from src.models import Chronos2Wrapper, Chronos2ECHOModel, AuroraWrapper
from src.models.components import make_rainfall_bins
from src.metrics import compute_all_metrics, compute_bucket_metrics, compute_region_metrics
from src.trainer import RainfallTrainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="chronos2_echo",
                   choices=["chronos2", "chronos2_echo", "aurora"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--output_csv", default=None)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Dataset
    ds = RainfallDataset(cfg, split=args.split, stride=4)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Bin edges
    bin_cfg = cfg.get("bins", {})
    bin_edges = make_rainfall_bins(
        bin_cfg.get("num", 64),
        max_val=bin_cfg.get("max_val", 10.0),
    )

    # Load model from checkpoint
    num_bins = cfg["bins"]["num"]
    if args.model == "chronos2":
        model = Chronos2Wrapper(cfg, num_bins=num_bins, freeze_backbone=True)
    elif args.model == "chronos2_echo":
        model = Chronos2ECHOModel(cfg, num_bins=num_bins)
    elif args.model == "aurora":
        model = AuroraWrapper(cfg, num_bins=num_bins)

    lightning_module = RainfallTrainer.load_from_checkpoint(
        args.checkpoint,
        model=model, cfg=cfg,
        bin_edges=torch.as_tensor(bin_edges),
        model_type=args.model,
    )
    lightning_module.eval()
    lightning_module.to("cuda" if torch.cuda.is_available() else "cpu")

    # Collect predictions
    all_cdf = []
    all_y = []
    all_regions = []

    for batch in loader:
        batch = {k: v.to(lightning_module.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        outputs = lightning_module.model(
            batch["x_ts"], batch["x_cov"],
            batch.get("x_img") if args.model != "chronos2" else None,
        ) if args.model == "chronos2_echo" else (
            lightning_module.model(batch["x_ts"], batch["x_cov"])
            if args.model == "chronos2"
            else lightning_module.model(batch["x_ts"], batch["x_cov"], batch.get("x_img"))
        )
        all_cdf.append(outputs["cdf"].cpu().numpy())
        all_y.append(batch["y"].cpu().numpy())
        all_regions.extend(batch.get("region", ["unknown"] * len(batch["y"])))

    cdf = np.concatenate(all_cdf)
    y = np.concatenate(all_y)
    regions = np.array(all_regions)

    # Expected value
    all_edges = bin_edges  # (N+1,)
    bin_centers = (all_edges[:-1] + all_edges[1:]) / 2  # (N,)
    probs = np.diff(cdf, axis=-1, prepend=0)  # (B, N)
    y_pred = (probs * bin_centers[None, :]).sum(axis=-1)

    # Metrics
    print("=" * 60)
    print(f"Evaluation Results — {args.model} on {args.split}")
    print("=" * 60)

    metrics = compute_all_metrics(y, y_pred, cdf, bin_edges)
    print("\n--- Overall Metrics ---")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")

    # Bucket metrics
    buckets = cfg.get("eval", {}).get("rainfall_categories", {})
    if buckets:
        print("\n--- Per-Bucket Metrics ---")
        bucket = compute_bucket_metrics(y, y_pred, buckets, cdf, bin_edges)
        print(f"  {'Bucket':<20s} {'Count':>8s} {'Ratio':>8s} {'MAE':>8s} {'CRPS':>8s}")
        for cat, m in bucket.items():
            crps_str = f"{m.get('CRPS', 0):.4f}" if m['count'] > 0 else "N/A"
            print(f"  {cat:<20s} {m['count']:>8d} {m['ratio']:>7.1%} "
                  f"{m['MAE']:>8.4f} {crps_str:>8s}")

    # Region-wise
    print("\n--- Region-wise Metrics ---")
    region_m = compute_region_metrics(y, y_pred, regions, cdf, bin_edges)
    print(f"  {'Region':<15s} {'Count':>8s} {'MAE':>8s} {'CRPS':>8s} {'Rainy-MAE':>10s}")
    for r, m in sorted(region_m.items()):
        print(f"  {r:<15s} {m['count']:>8d} {m['MAE']:>8.4f} "
              f"{m.get('CRPS', 0):>8.4f} {m.get('Rainy-MAE', 0):>10.4f}")

    # Optional CSV export
    if args.output_csv:
        import pandas as pd
        df = pd.DataFrame({"y_true": y, "y_pred": y_pred, "region": regions})
        df.to_csv(args.output_csv, index=False)
        print(f"\nPredictions saved to {args.output_csv}")

    print("\nDone!")


if __name__ == "__main__":
    main()
