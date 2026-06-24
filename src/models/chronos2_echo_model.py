"""
Chronos-2-ECHO: Multimodal model combining Chronos-2 + Image Encoder + ECHO Adapter.

Architecture:
  Chronos-2 branch:  ROI time series + covariates → H_ts
  Image branch:      Radar rain rate patch → Z_img
  ECHO Adapter:      Cross-attention fusion → H_fused
  Head:              Rainfall distribution
"""
import torch
import torch.nn as nn

from .chronos2_model import Chronos2Wrapper
from .image_encoder import RadarImageEncoder
from .echo_adapter import ECHOAdapter, ECHOAdapterNoGate
from .components import RainfallDistributionHead


class Chronos2ECHOModel(nn.Module):
    """
    Chronos-2-ECHO: multimodal probabilistic rainfall forecasting.
    """

    def __init__(self, cfg: dict, num_bins: int = 64):
        super().__init__()
        echo_cfg = cfg.get("chronos2_echo", {})
        hidden_dim = echo_cfg.get("hidden_dim", 768)

        # Chronos-2 branch (frozen by default)
        self.chronos = Chronos2Wrapper(
            cfg, num_bins=num_bins, freeze_backbone=True,
        )

        # Image encoder
        self.image_encoder = RadarImageEncoder(
            out_dim=hidden_dim,
            num_tokens=4,
            backbone=echo_cfg.get("image_encoder", "resnet18"),
        )

        # ECHO adapter
        echo_adapter_cfg = echo_cfg.get("echo", {})
        self.adapter = ECHOAdapter(
            hidden_dim=hidden_dim,
            num_heads=echo_adapter_cfg.get("cross_attention_heads", 8),
            num_layers=echo_adapter_cfg.get("cross_attention_layers", 2),
            gate_hidden=echo_adapter_cfg.get("gate_hidden", 128),
            dropout=echo_adapter_cfg.get("dropout", 0.1),
        )

        # Distribution head (shared or separate)
        self.head = RainfallDistributionHead(hidden_dim, num_bins)

    def forward(self, x_ts: torch.Tensor, x_cov: torch.Tensor,
                x_img: torch.Tensor) -> dict:
        """
        Args:
            x_ts:  (B, T, C_stat)   ROI time series
            x_cov: (B, D_cov)        covariates
            x_img: (B, T, 1, H, W)   radar image patch

        Returns:
            dict with 'logits', 'probs', 'cdf'
        """
        # Chronos-2 hidden states
        h_ts = self.chronos.forward_hidden(x_ts, x_cov)  # (B, D)

        # Image tokens
        z_img = self.image_encoder(x_img)                 # (B, N, D)

        # ECHO fusion
        h_fused = self.adapter(h_ts, z_img)               # (B, D)

        # Distribution
        return self.head(h_fused)


class Chronos2ECHOablated(nn.Module):
    """
    Ablation variants of Chronos-2-ECHO.

    Modes:
      - "full":      standard Chronos-2-ECHO
      - "no_image":  skip image encoder (Chronos-2 only)
      - "no_gate":   use ECHOAdapterNoGate (direct additive fusion)
      - "no_chronos":image-only with distribution head
    """

    def __init__(self, cfg: dict, num_bins: int = 64, mode: str = "full"):
        super().__init__()
        echo_cfg = cfg.get("chronos2_echo", {})
        hidden_dim = echo_cfg.get("hidden_dim", 768)
        self.mode = mode

        if mode != "no_chronos":
            self.chronos = Chronos2Wrapper(
                cfg, num_bins=num_bins, freeze_backbone=True,
            )
        else:
            self.chronos = None

        if mode != "no_image":
            self.image_encoder = RadarImageEncoder(
                out_dim=hidden_dim, num_tokens=4,
                backbone=echo_cfg.get("image_encoder", "resnet18"),
            )
        else:
            self.image_encoder = None

        if mode not in ("no_image", "no_chronos"):
            echo_adapter_cfg = echo_cfg.get("echo", {})
            adapter_cls = ECHOAdapterNoGate if mode == "no_gate" else ECHOAdapter
            self.adapter = adapter_cls(
                hidden_dim=hidden_dim,
                num_heads=echo_adapter_cfg.get("cross_attention_heads", 8),
                num_layers=echo_adapter_cfg.get("cross_attention_layers", 2),
                gate_hidden=echo_adapter_cfg.get("gate_hidden", 128),
                dropout=echo_adapter_cfg.get("dropout", 0.1),
            )

        self.head = RainfallDistributionHead(hidden_dim, num_bins)

        # For no_chronos mode: project image tokens to hidden
        if mode == "no_chronos":
            self.img_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_ts=None, x_cov=None, x_img=None):
        if self.mode == "no_image":
            h = self.chronos.forward_hidden(x_ts, x_cov)
        elif self.mode == "no_chronos":
            z_img = self.image_encoder(x_img)
            h = self.img_proj(z_img.mean(dim=1))
        else:
            h_ts = self.chronos.forward_hidden(x_ts, x_cov)
            z_img = self.image_encoder(x_img)
            h = self.adapter(h_ts, z_img)
        return self.head(h)
