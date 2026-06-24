"""
Chronos-2 model wrapper for ROI-level rainfall forecasting.
"""
import torch
import torch.nn as nn
from typing import Optional

from chronos import Chronos2Pipeline
from .components import RainfallDistributionHead


class Chronos2Wrapper(nn.Module):
    """
    Chronos-2 pretrained T5 encoder + rainfall distribution head.

    Input:  ROI time series (B, T_in, C_stat) + covariates (B, D_cov)
    Output: rainfall bin distribution dict
    """

    def __init__(
        self,
        cfg: dict,
        num_bins: int = 64,
        freeze_backbone: bool = True,
        model_id: Optional[str] = None,
    ):
        super().__init__()
        chronos_cfg = cfg.get("chronos2", {})
        hidden_dim = chronos_cfg.get("hidden_dim", 768)
        self.hidden_dim = hidden_dim
        self.freeze_backbone = freeze_backbone
        self.model_id = model_id or chronos_cfg.get("model_id", "amazon/chronos-2")

        ts_dim = cfg["data"]["input_steps"] * 8
        cov_dim = 5
        self.input_proj = nn.Linear(ts_dim + cov_dim, hidden_dim)

        self._init_chronos2()
        self.head = RainfallDistributionHead(hidden_dim, num_bins)

    def _init_chronos2(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pt_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        pipeline = Chronos2Pipeline.from_pretrained(
            self.model_id, device_map=device, torch_dtype=pt_dtype,
        )
        model = pipeline.model
        if hasattr(model, "model") and hasattr(model.model, "encoder"):
            self.encoder = model.model.encoder
        elif hasattr(model, "encoder"):
            self.encoder = model.encoder
        else:
            self.encoder = model

        actual_dim = getattr(self.encoder.config, "d_model", self.hidden_dim)
        if actual_dim != self.hidden_dim:
            self.hidden_dim = actual_dim
            self.input_proj = nn.Linear(self.input_proj.in_features, actual_dim)

        if self.freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x_ts: torch.Tensor, x_cov: torch.Tensor) -> dict:
        B = x_ts.shape[0]
        flat = torch.cat([x_ts.view(B, -1), x_cov], dim=-1)
        h = self.input_proj(flat).unsqueeze(1)
        h = self.encoder(inputs_embeds=h).last_hidden_state
        h_pooled = h.mean(dim=1)
        out = self.head(h_pooled)
        out["hidden"] = h_pooled
        return out

    def forward_hidden(self, x_ts: torch.Tensor, x_cov: torch.Tensor) -> torch.Tensor:
        B = x_ts.shape[0]
        flat = torch.cat([x_ts.view(B, -1), x_cov], dim=-1)
        h = self.input_proj(flat).unsqueeze(1)
        h = self.encoder(inputs_embeds=h).last_hidden_state
        return h.mean(dim=1)



class Chronos2WrapperSimple(nn.Module):
    """
    Lightweight Chronos-2 alternative: MLP + Transformer for quick experiments.
    """

    def __init__(self, cfg: dict, num_bins: int = 64):
        super().__init__()
        hidden_dim = cfg.get("chronos2", {}).get("hidden_dim", 768)
        ts_dim = cfg["data"]["input_steps"] * 8
        cov_dim = 5

        self.input_proj = nn.Sequential(
            nn.Linear(ts_dim + cov_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=8, batch_first=True, dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.head = RainfallDistributionHead(hidden_dim, num_bins)

    def forward(self, x_ts, x_cov):
        B = x_ts.shape[0]
        flat = torch.cat([x_ts.view(B, -1), x_cov], dim=-1)
        h = self.input_proj(flat).unsqueeze(1)
        h = self.encoder(h)
        h_pooled = h.mean(dim=1)
        out = self.head(h_pooled)
        out["hidden"] = h_pooled
        return out
