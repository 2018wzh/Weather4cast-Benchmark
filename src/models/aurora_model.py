"""
Aurora model wrapper for ROI-level rainfall forecasting.

Aurora is a multimodal time series foundation model using:
  - Modality-Guided Multi-head Self-Attention
  - Prototype-Guided Flow Matching
"""
import torch
import torch.nn as nn
from typing import Optional

from aurora import load_model
from aurora.modeling_aurora import AuroraForPrediction
from .components import RainfallDistributionHead


class AuroraWrapper(nn.Module):
    """
    Wrapper around Aurora for rainfall forecasting.

    Aurora input:  time series + optional vision/text modalities.
    Our mapping:   time series = ROI stats, vision = radar image.
    """

    def __init__(
        self,
        cfg: dict,
        num_bins: int = 64,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.cfg = cfg

        self.model: AuroraForPrediction = load_model()
        self.hidden_dim = getattr(self.model.config, "hidden_size", 512)

        if freeze_backbone:
            for p in self.model.parameters():
                p.requires_grad = False

        ts_dim = cfg["data"]["input_steps"] * 8
        cov_dim = 5
        self.ts_proj = nn.Linear(ts_dim + cov_dim, self.hidden_dim)
        self.head = RainfallDistributionHead(self.hidden_dim, num_bins)

    def forward(
        self,
        x_ts: torch.Tensor,
        x_cov: torch.Tensor,
        x_img: Optional[torch.Tensor] = None,
    ) -> dict:
        B = x_ts.shape[0]
        flat = torch.cat([x_ts.view(B, -1), x_cov], dim=-1)

        with torch.set_grad_enabled(not self.freeze_backbone):
            outputs = self.model(input_ids=flat, max_output_length=1)
            if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                h = outputs.hidden_states[-1]
            else:
                h = self.model.model.embed_layer(flat)[0].unsqueeze(1)

        h_pooled = h.mean(dim=1) if h.dim() == 3 else h
        return self.head(h_pooled)

    @torch.no_grad()
    def generate_zero_shot(
        self,
        x_ts: torch.Tensor,
        x_cov: torch.Tensor,
        num_samples: int = 100,
    ) -> torch.Tensor:
        """
        Zero-shot forecast using Aurora.generate().

        Returns:
            samples: (B, num_samples)
        """
        B = x_ts.shape[0]
        flat = torch.cat([x_ts.view(B, -1), x_cov], dim=-1)

        output = self.model.generate(
            inputs=flat,
            max_output_length=1,
            num_samples=num_samples,
            inference_token_len=1,
        )
        return output.squeeze(-1)

