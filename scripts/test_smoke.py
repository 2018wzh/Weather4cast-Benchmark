"""Quick smoke test for data pipeline and models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch
from src.data import RainfallDataset, H5Reader
from src.models import Chronos2Wrapper, Chronos2ECHOModel
from src.models.aurora_model import AuroraWrapper

def main():
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))

    # 1. Data pipeline
    print("=" * 50)
    print("1. Data Pipeline")
    ds = RainfallDataset(cfg, split="train", stride=2000)
    print(f"   Train samples: {len(ds)}")
    s = ds[0]
    for k, v in s.items():
        if isinstance(v, torch.Tensor):
            print(f"   {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"   {k}: {v}")
    print(f"   y = {s['y'].item():.4f}")
    print("   OK")

    # 2. Chronos-2 model
    print("\n2. Chronos-2 Model")
    m2 = Chronos2Wrapper(cfg, num_bins=64, freeze_backbone=True)
    m2.eval()
    with torch.no_grad():
        out2 = m2(s["x_ts"].unsqueeze(0), s["x_cov"].unsqueeze(0))
    print(f"   logits={out2['logits'].shape}, cdf={out2['cdf'].shape}")
    print(f"   probs sum: {out2['probs'].sum(-1).item():.4f}")
    print("   OK")

    # 3. Chronos-2-ECHO model
    print("\n3. Chronos-2-ECHO Model")
    mecho = Chronos2ECHOModel(cfg, num_bins=64)
    mecho.eval()
    with torch.no_grad():
        out_echo = mecho(s["x_ts"].unsqueeze(0), s["x_cov"].unsqueeze(0),
                         s["x_img"].unsqueeze(0))
    print(f"   logits={out_echo['logits'].shape}, cdf={out_echo['cdf'].shape}")
    print(f"   probs sum: {out_echo['probs'].sum(-1).item():.4f}")
    print("   OK")

    # 4. Aurora model
    print("\n4. Aurora Model")
    ma = AuroraWrapper(cfg, num_bins=64, freeze_backbone=True)
    ma.eval()
    with torch.no_grad():
        out_a = ma(s["x_ts"].unsqueeze(0), s["x_cov"].unsqueeze(0),
                   s["x_img"].unsqueeze(0))
    print(f"   logits={out_a['logits'].shape}, cdf={out_a['cdf'].shape}")
    print(f"   probs sum: {out_a['probs'].sum(-1).item():.4f}")
    print("   OK")

    # 5. Loss
    print("\n5. Loss Function")
    from src.models.components import CombinedLoss, make_rainfall_bins
    bin_edges = make_rainfall_bins(64, max_val=500.0)
    loss_fn = CombinedLoss(64, torch.as_tensor(bin_edges))
    losses = loss_fn(out_echo, s["y"].unsqueeze(0))
    for k, v in losses.items():
        print(f"   {k}: {v.item():.6f}")
    print("   OK")

    # 6. Metrics
    print("\n6. Metrics")
    from src.metrics import compute_all_metrics, compute_bucket_metrics
    import numpy as np
    cdf_np = out_echo["cdf"].numpy()
    y_np = np.array([s["y"].item()])
    probs_np = out_echo["probs"].numpy()
    all_edges = bin_edges  # (N+1,)
    centers = (all_edges[:-1] + all_edges[1:]) / 2
    y_pred = (probs_np * centers[None, :]).sum(axis=-1)
    m = compute_all_metrics(y_np, y_pred, cdf_np, all_edges)
    for k, v in m.items():
        print(f"   {k}: {v:.4f}")
    print("   OK")

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED!")


if __name__ == "__main__":
    main()
