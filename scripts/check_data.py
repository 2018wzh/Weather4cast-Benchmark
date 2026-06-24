"""
Data validation script: check H5 structure, sample counts, label distribution.
Usage: python scripts/check_data.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import numpy as np
from src.data import H5Reader, RainfallDataset


def main():
    # Load config
    cfg_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    reader = H5Reader(cfg["data"]["root"])

    print("=" * 60)
    print("Weather4Cast 2025 — Data Validation")
    print("=" * 60)

    # 1. File inventory
    print("\n--- File Inventory ---")
    for year in cfg["data"]["years"]:
        for split in ["train", "val"]:
            regions = reader.list_regions(year, split)
            print(f"  {year}/{split}: {len(regions)} regions — {regions}")

    # 2. Data shapes
    print("\n--- Data Shapes ---")
    for region in cfg["regions"]["train"]:
        for year in cfg["data"]["years"]:
            shape = reader.get_shape(region, year, "train")
            n = reader.num_windows(region, year, "train",
                                   cfg["data"]["input_steps"],
                                   cfg["data"]["target_steps"], stride=4)
            print(f"  {region} {year} train: shape={shape}, windows(stride=4)={n}")

    for region in cfg["regions"]["val"]:
        for year in cfg["data"]["years"]:
            shape = reader.get_shape(region, year, "val")
            n = reader.num_windows(region, year, "val",
                                   cfg["data"]["input_steps"],
                                   cfg["data"]["target_steps"], stride=4)
            print(f"  {region} {year} val:   shape={shape}, windows(stride=4)={n}")

    # 3. Sample distributions
    print("\n--- Sample Statistics ---")
    for split in ["train", "val"]:
        ds = RainfallDataset(cfg, split=split, stride=20)
        print(f"\n  {split} set: {len(ds)} samples (stride=20)")

        ys = []
        for i in range(min(500, len(ds))):
            sample = ds[i]
            ys.append(sample["y"].item())

        ys = np.array(ys)
        print(f"    y stats: min={ys.min():.2f}, max={ys.max():.2f}, "
              f"mean={ys.mean():.2f}, median={np.median(ys):.2f}")
        print(f"    y>0 ratio: {(ys > 0).mean():.1%}")
        print(f"    y>10 ratio: {(ys > 10).mean():.1%}")
        print(f"    y>30 ratio: {(ys > 30).mean():.1%}")

        # Show sample shapes
        s = ds[0]
        print(f"    x_ts shape:  {s['x_ts'].shape}")
        print(f"    x_img shape: {s['x_img'].shape}")
        print(f"    x_cov shape: {s['x_cov'].shape}")
        print(f"    y value:     {s['y'].item():.4f}")
        print(f"    region:      {s['region']}")

    print("\nDone!")


if __name__ == "__main__":
    main()
