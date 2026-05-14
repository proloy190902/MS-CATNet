"""
Shared building blocks for MS-CATNet and baseline models.
Includes: CBAM, SEBlock, PatchEmbed, ViTBlock
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial attention).
    
    Eq. (5)-(8) in the paper.
    """
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        mx  = torch.amax(x, dim=(2, 3), keepdim=True)
        out = self.channel_att(avg + mx) * x
        # Spatial attention
        ap     = torch.mean(out, dim=1, keepdim=True)
        mp, _  = torch.max(out, dim=1, keepdim=True)
        return self.spatial_att(torch.cat([ap, mp], dim=1)) * out


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x).view(x.size(0), -1, 1, 1)


class PatchEmbed(nn.Module):
    """Convolutional patch embedding: (B, C, H, W) → (B, N, embed_dim)."""
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ViTBlock(nn.Module):
    """Single Vision Transformer block: MHSA + FFN with Pre-LayerNorm.
    
    Eq. (13)-(14) in the paper.
    """
    def __init__(
        self,
        embed_dim: int = 512,
        nhead: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn  = nn.MultiheadAttention(
            embed_dim, nhead, dropout=dropout, batch_first=True
        )
        self.ff    = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x, _ = self.attn(x, x, x)
        x = self.norm1(x + res)
        return self.norm2(self.ff(x) + x)
