"""
Training entry point for Weather4Cast benchmark.
Usage: python scripts/train.py --model chronos2_echo [--config configs/default.yaml]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import torch
import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor,
)
from lightning.pytorch.loggers import TensorBoardLogger

from src.data import RainfallDataset
from src.models import Chronos2Wrapper, Chronos2ECHOModel, AuroraWrapper
from src.models.components import make_rainfall_bins
from src.trainer import RainfallTrainer
from torch.utils.data import DataLoader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", default="chronos2_echo",
                   choices=["chronos2", "chronos2_echo", "aurora"])
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--output", default="outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="Quick test run with limited data")
    return p.parse_args()


def main():
    args = parse_args()

    # Config
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Overrides
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs:
        cfg["training"]["max_epochs"] = args.epochs
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr

    L.seed_everything(cfg["training"]["seed"])

    # Datasets
    train_ds = RainfallDataset(cfg, split="train", stride=2 if args.quick else 1)
    val_ds = RainfallDataset(cfg, split="val", stride=10 if args.quick else 4)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=min(4, cfg["training"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=min(2, cfg["training"]["num_workers"]),
        pin_memory=True,
    )

    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    # Bins
    bin_cfg = cfg.get("bins", {})
    bin_edges = make_rainfall_bins(
        bin_cfg.get("num", 64),
        max_val=bin_cfg.get("max_val", 10.0),
    )
    bin_edges_t = torch.as_tensor(bin_edges)

    # Model
    num_bins = cfg["bins"]["num"]
    if args.model == "chronos2":
        model = Chronos2Wrapper(cfg, num_bins=num_bins, freeze_backbone=True)
        model_type = "chronos2"
    elif args.model == "chronos2_echo":
        model = Chronos2ECHOModel(cfg, num_bins=num_bins)
        model_type = "echo"
    elif args.model == "aurora":
        model = AuroraWrapper(cfg, num_bins=num_bins, freeze_backbone=True)
        model_type = "aurora"

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Params: {n_params:,} total, {n_trainable:,} trainable")

    # Lightning module
    lightning_module = RainfallTrainer(
        model, cfg, bin_edges_t, model_type=model_type,
    )

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=f"{args.output}/{args.model}",
            monitor="val_metric/MAE",
            mode="min",
            save_top_k=3,
            filename="{epoch}-{val_metric/MAE:.3f}",
        ),
        EarlyStopping(
            monitor="val_metric/MAE",
            patience=cfg["training"]["early_stopping_patience"],
            mode="min",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Logger
    logger = TensorBoardLogger(args.output, name=args.model)

    # Trainer
    trainer = L.Trainer(
        max_epochs=cfg["training"]["max_epochs"] if not args.quick else 5,
        precision=cfg["training"]["precision"],
        gradient_clip_val=cfg["training"]["grad_clip"],
        accumulate_grad_batches=cfg["training"]["accumulate_grad_batches"],
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=20,
        val_check_interval=cfg["training"]["val_check_interval"],
        devices="auto",
        accelerator="auto",
        fast_dev_run=args.quick,
    )

    trainer.fit(lightning_module, train_loader, val_loader)


if __name__ == "__main__":
    main()
