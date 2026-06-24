"""
Lightweight image encoders for radar rain rate patches.

Takes (B, T, 1, H, W) sequences and produces (B, N_tokens, D) image tokens.
"""
import torch
import torch.nn as nn
from torchvision import models
from einops import rearrange


class FrameCNN(nn.Module):
    """
    Per-frame 2D CNN encoder (ResNet18 backbone).

    Input:  (B, T, 1, H, W)  rain rate frames
    Output: (B, T, D)         per-frame embeddings
    """

    def __init__(self, out_dim: int = 512, backbone: str = "resnet18"):
        super().__init__()
        if backbone == "resnet18":
            base = models.resnet18(weights=None)
            self.encoder = nn.Sequential(
                # Replace first conv for 1-channel input
                nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
                base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
                base.avgpool,
            )
            in_features = 512
        elif backbone == "resnet34":
            base = models.resnet34(weights=None)
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
                base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
                base.avgpool,
            )
            in_features = 512
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.proj = nn.Linear(in_features, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 1, H, W)
        Returns:
            (B, T, D)
        """
        B, T = x.shape[:2]
        x = rearrange(x, "b t c h w -> (b t) c h w")
        feats = self.encoder(x).flatten(1)  # (B*T, 512)
        feats = self.proj(feats)             # (B*T, D)
        return feats.view(B, T, -1)


class TemporalAggregator(nn.Module):
    """
    Lightweight temporal aggregation over T frames.

    Input:  (B, T, D) per-frame features
    Output: (B, N_tokens, D) temporal tokens via learned pooling
    """

    def __init__(self, dim: int, num_tokens: int = 4, num_heads: int = 4):
        super().__init__()
        self.num_tokens = num_tokens
        # Learned query tokens for temporal pooling
        self.queries = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            dim, num_heads, batch_first=True, dropout=0.1,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
        Returns:
            (B, N_tokens, D)
        """
        B = x.shape[0]
        queries = self.queries.expand(B, -1, -1)   # (B, N, D)
        out, _ = self.cross_attn(queries, x, x)
        return self.norm(out + queries)


class RadarImageEncoder(nn.Module):
    """
    Full radar image encoder: CNN per-frame + temporal aggregation.

    Input:  (B, T, 1, H, W)
    Output: (B, N_tokens, D)
    """

    def __init__(
        self,
        out_dim: int = 512,
        num_tokens: int = 4,
        backbone: str = "resnet18",
    ):
        super().__init__()
        self.cnn = FrameCNN(out_dim=out_dim, backbone=backbone)
        self.temporal = TemporalAggregator(out_dim, num_tokens=num_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)           # (B, T, D)
        tokens = self.temporal(feats)  # (B, N, D)
        return tokens


def build_image_encoder(cfg: dict) -> RadarImageEncoder:
    """Build image encoder from config."""
    echo_cfg = cfg.get("chronos2_echo", {})
    return RadarImageEncoder(
        out_dim=echo_cfg.get("hidden_dim", 512),
        num_tokens=4,
        backbone=echo_cfg.get("image_encoder", "resnet18"),
    )
