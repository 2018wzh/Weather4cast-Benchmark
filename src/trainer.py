"""
Generic PyTorch Lightning training module for Weather4Cast benchmark.

Supports: Chronos-2, Chronos-2-ECHO, Aurora models.
"""
import torch
import torch.nn as nn
import lightning as L
from typing import Optional, Dict
import numpy as np

from src.models.components import CombinedLoss, make_rainfall_bins


class RainfallTrainer(L.LightningModule):
    """
    Lightning module wrapping any rainfall forecasting model.

    Handles: training loop, validation, metric logging, checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: dict,
        bin_edges: Optional[torch.Tensor] = None,
        model_type: str = "chronos2",  # chronos2 | echo | aurora
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model
        self.cfg = cfg
        self.model_type = model_type

        # Bins
        if bin_edges is None:
            bin_edges = make_rainfall_bins(
                cfg["bins"]["num"],
                max_val=500.0,
            )
        self.register_buffer("bin_edges", torch.as_tensor(bin_edges))

        # Loss
        loss_cfg = cfg["loss"]
        self.loss_fn = CombinedLoss(
            num_bins=cfg["bins"]["num"],
            bin_edges=self.bin_edges,
            ce_weight=loss_cfg["weighted_ce"],
            crps_weight=loss_cfg["discrete_crps"],
        )

        # Accumulate validation predictions
        self.val_preds = []
        self.val_targets = []
        self.val_regions = []

    # ------------------------------------------------------------------
    # Forward dispatch
    # ------------------------------------------------------------------
    def forward(self, batch: dict) -> dict:
        x_ts = batch["x_ts"]
        x_cov = batch["x_cov"]
        x_img = batch.get("x_img")

        if self.model_type == "chronos2":
            return self.model(x_ts, x_cov)
        elif self.model_type in ("echo", "chronos2_echo"):
            return self.model(x_ts, x_cov, x_img)
        elif self.model_type == "aurora":
            return self.model(x_ts, x_cov, x_img)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        outputs = self.forward(batch)
        y = batch["y"]
        losses = self.loss_fn(outputs, y)
        for k, v in losses.items():
            self.log(f"train/{k}", v, on_step=False, on_epoch=True, prog_bar=(k == "loss"))
        return losses["loss"]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validation_step(self, batch, batch_idx):
        outputs = self.forward(batch)
        y = batch["y"]
        losses = self.loss_fn(outputs, y)
        for k, v in losses.items():
            self.log(f"val/{k}", v, on_step=False, on_epoch=True)

        # Store for epoch-end metrics
        self.val_preds.append(outputs["cdf"].detach().cpu())
        self.val_targets.append(y.detach().cpu())
        self.val_regions.extend(batch.get("region", ["unknown"] * len(y)))

        return losses["loss"]

    def on_validation_epoch_end(self):
        from src.metrics import compute_all_metrics, compute_bucket_metrics

        if not self.val_preds:
            return

        cdf = torch.cat(self.val_preds).numpy()
        y = torch.cat(self.val_targets).numpy()

        # Expected value from CDF
        all_edges = self.bin_edges.cpu().numpy()  # (N+1,)
        bin_centers = (all_edges[:-1] + all_edges[1:]) / 2  # (N,)
        probs = np.diff(cdf, axis=-1, prepend=0)  # (B, N)
        y_pred = (probs * bin_centers[None, :]).sum(axis=-1)

        metrics = compute_all_metrics(y, y_pred, cdf, all_edges)
        for k, v in metrics.items():
            self.log(f"val_metric/{k}", v, on_epoch=True)

        # Bucket metrics
        buckets = self.cfg.get("eval", {}).get("rainfall_categories", {})
        if buckets:
            bucket = compute_bucket_metrics(y, y_pred, buckets, cdf, self.bin_edges.cpu().numpy())
            for cat, m in bucket.items():
                if m["count"] > 0:
                    self.log(f"val_bucket/{cat}_MAE", m["MAE"], on_epoch=True)

        self.val_preds.clear()
        self.val_targets.clear()
        self.val_regions.clear()

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    def configure_optimizers(self):
        train_cfg = self.cfg["training"]
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )

        # Cosine schedule with warmup
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=train_cfg["max_epochs"] - train_cfg.get("warmup_epochs", 3),
        )
        return [optimizer], [scheduler]
