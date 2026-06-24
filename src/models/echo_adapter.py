"""
ECHO Adapter: Cross-Attention + Event Gate fusion.

H_ts   = Chronos2(roi_series, covariates)
Z_img  = ImageEncoder(radar_patch)

H_echo = CrossAttention(Q=H_ts, K=Z_img, V=Z_img)
gate   = sigmoid(MLP([H_ts, H_echo]))
H_out  = H_ts + gate * H_echo
"""
import torch
import torch.nn as nn


class ECHOAdapter(nn.Module):
    """
    Event-guided Cross-attention Heterogeneous mOdality adapter.

    Fuses image tokens into Chronos-2 hidden states via
    cross-attention with a learned event gate.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 2,
        gate_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Cross-attention layers: Q from Chronos, K/V from image
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(
                hidden_dim, num_heads, batch_first=True, dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.attn_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        # Event gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, hidden_dim),
            nn.Sigmoid(),
        )

        # Final projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h_ts: torch.Tensor,
        z_img: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_ts:  (B, D) or (B, L_ts, D)  – Chronos-2 hidden states
            z_img: (B, N_img, D)           – image tokens

        Returns:
            h_out: same shape as h_ts
        """
        # Ensure h_ts is 3D: (B, 1, D) if needed
        squeeze_out = False
        if h_ts.dim() == 2:
            h_ts = h_ts.unsqueeze(1)          # (B, 1, D)
            squeeze_out = True

        # Cross-attention: Chronos queries image
        h_echo = h_ts
        for attn, norm in zip(self.cross_attn_layers, self.attn_norms):
            attended, _ = attn(h_echo, z_img, z_img)
            h_echo = norm(h_echo + attended)

        # Event gate
        gate_input = torch.cat([h_ts, h_echo], dim=-1)  # (B, L, 2D)
        gate = self.gate(gate_input)                      # (B, L, D)

        # Residual fusion
        h_fused = h_ts + gate * h_echo
        h_out = self.out_proj(h_fused)

        if squeeze_out:
            h_out = h_out.squeeze(1)  # (B, D)

        return h_out


class ECHOAdapterNoGate(ECHOAdapter):
    """Ablation variant: no event gate, direct additive fusion."""

    def forward(self, h_ts: torch.Tensor, z_img: torch.Tensor) -> torch.Tensor:
        squeeze_out = False
        if h_ts.dim() == 2:
            h_ts = h_ts.unsqueeze(1)
            squeeze_out = True

        h_echo = h_ts
        for attn, norm in zip(self.cross_attn_layers, self.attn_norms):
            attended, _ = attn(h_echo, z_img, z_img)
            h_echo = norm(h_echo + attended)

        # Direct additive fusion (no gate)
        h_fused = h_ts + h_echo
        h_out = self.out_proj(h_fused)

        if squeeze_out:
            h_out = h_out.squeeze(1)
        return h_out
