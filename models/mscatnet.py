"""
MS-CATNet: Multi-Scale Cross-Attention Transformer Network
for Brain Tumor Classification from MRI.

Architecture stages (Table 2 in paper):
  I   — ResNet-50 backbone (F2, F3, F4)
  II  — CBAM attention per scale
  III — Scale projection + Adaptive Scale Gating → F_fused (B×512×7×7)
  IV  — Patch embed + ViT self-attention block
  V   — Bidirectional Cross-Attention Bridge
  VI  — Concat → Linear → AvgPool → z (B×512)
  VII — MC Dropout uncertainty head → (ŷ, H(x))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .blocks import CBAM, PatchEmbed, ViTBlock


# ---------------------------------------------------------------------------
# Stage III helpers
# ---------------------------------------------------------------------------

class AdaptiveScaleGating(nn.Module):
    """Learnable softmax gates over 3 pyramid levels.
    
    Eq. (10)-(11) in the paper.
    Initialised uniformly (1/3 each) so training starts at equal fusion.
    """
    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.ones(3) / 3.0)

    def forward(self, feats: list) -> torch.Tensor:
        w = torch.softmax(self.gates, dim=0)
        return sum(wi * f for wi, f in zip(w, feats))


class MultiScaleFeaturePyramid(nn.Module):
    """CBAM-refined multi-scale pyramid with adaptive scale gating.
    
    Inputs : F2 (B×512×28×28), F3 (B×1024×14×14), F4 (B×2048×7×7)
    Output : F_fused (B×d_model×7×7)
    """
    def __init__(self, d_model: int = 512):
        super().__init__()
        # Per-scale CBAM (Eq. 5-8)
        self.cbam_l2 = CBAM(512)
        self.cbam_l3 = CBAM(1024)
        self.cbam_l4 = CBAM(2048)

        # 1×1 projection to common d_model (Eq. 9)
        self.proj_l2 = nn.Sequential(
            nn.Conv2d(512,  d_model, 1, bias=False),
            nn.BatchNorm2d(d_model), nn.ReLU()
        )
        self.proj_l3 = nn.Sequential(
            nn.Conv2d(1024, d_model, 1, bias=False),
            nn.BatchNorm2d(d_model), nn.ReLU()
        )
        self.proj_l4 = nn.Sequential(
            nn.Conv2d(2048, d_model, 1, bias=False),
            nn.BatchNorm2d(d_model), nn.ReLU()
        )
        self.gating = AdaptiveScaleGating()

    def forward(
        self,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
    ) -> torch.Tensor:
        f2 = self.proj_l2(self.cbam_l2(f2))
        f3 = self.proj_l3(self.cbam_l3(f3))
        f4 = self.proj_l4(self.cbam_l4(f4))
        # Align all to 7×7 spatial size
        f2 = F.adaptive_avg_pool2d(f2, (7, 7))
        f3 = F.adaptive_avg_pool2d(f3, (7, 7))
        return self.gating([f2, f3, f4])


# ---------------------------------------------------------------------------
# Stage V
# ---------------------------------------------------------------------------

class CrossAttentionBridge(nn.Module):
    """Bidirectional Cross-Attention Bridge (CAB).
    
    Two independent attention heads:
      CNN→ViT : CNN tokens query ViT global tokens  (Eq. 15-16)
      ViT→CNN : ViT tokens query CNN spatial tokens (Eq. 17-18)
    """
    def __init__(
        self,
        embed_dim: int = 512,
        nhead: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cnn2vit  = nn.MultiheadAttention(
            embed_dim, nhead, dropout=dropout, batch_first=True
        )
        self.vit2cnn  = nn.MultiheadAttention(
            embed_dim, nhead, dropout=dropout, batch_first=True
        )
        self.norm_cnn = nn.LayerNorm(embed_dim)
        self.norm_vit = nn.LayerNorm(embed_dim)

    def forward(
        self,
        cnn_tok: torch.Tensor,
        vit_tok: torch.Tensor,
    ):
        # CNN tokens attend to ViT global context
        co, _ = self.cnn2vit(cnn_tok, vit_tok, vit_tok)
        cr     = self.norm_cnn(cnn_tok + co)
        # ViT tokens re-anchor to CNN spatial detail
        vo, _ = self.vit2cnn(vit_tok, cnn_tok, cnn_tok)
        vr     = self.norm_vit(vit_tok + vo)
        return cr, vr


# ---------------------------------------------------------------------------
# Stage VII
# ---------------------------------------------------------------------------

class UncertaintyHead(nn.Module):
    """MC Dropout-based classification head.
    
    Training  : single deterministic forward pass.
    Inference : K stochastic passes → mean prediction + Shannon entropy (Eq. 21-22).
    """
    def __init__(
        self,
        embed_dim: int = 512,
        num_classes: int = 3,
        dropout_p: float = 0.3,
        mc_samples: int = 10,
    ):
        super().__init__()
        self.mc_samples = mc_samples
        self.dropout    = nn.Dropout(p=dropout_p)
        self.fc         = nn.Linear(embed_dim, num_classes)

    def forward(self, z: torch.Tensor):
        if self.training:
            return self.fc(self.dropout(z)), None

        # MC Dropout inference
        self.dropout.train()
        preds = torch.stack(
            [
                torch.softmax(self.fc(self.dropout(z)), dim=-1)
                for _ in range(self.mc_samples)
            ],
            dim=0,
        )
        mean_pred = preds.mean(0)
        # Shannon entropy H(x) = -Σ p_c log(p_c)  (Eq. 22)
        entropy   = -(mean_pred * (mean_pred + 1e-8).log()).sum(-1)
        self.dropout.eval()
        return mean_pred, entropy


# ---------------------------------------------------------------------------
# Full MS-CATNet
# ---------------------------------------------------------------------------

class MSCATNet(nn.Module):
    """MS-CATNet: Multi-Scale Cross-Attention Transformer Network.

    Args:
        num_classes  : number of tumour classes (3 or 4 depending on dataset).
        embed_dim    : common feature dimensionality d = 512.
        patch_size   : patch embedding kernel / stride (p = 2 → 9 tokens).
        nhead        : number of attention heads (h = 8).
        ff_dim       : FFN hidden dimension in ViT block (d_ff = 1024).
        dropout_p    : MC Dropout rate (p_drop = 0.3).
        mc_samples   : stochastic forward passes at inference (K = 10).
    """

    def __init__(
        self,
        num_classes: int = 3,
        embed_dim: int = 512,
        patch_size: int = 2,
        nhead: int = 8,
        ff_dim: int = 1024,
        dropout_p: float = 0.3,
        mc_samples: int = 10,
    ):
        super().__init__()

        # Stage I — ResNet-50 backbone (ImageNet pretrained)
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.stem   = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # → F1 (B×256×56×56)  [not used in MSFP]
        self.layer2 = base.layer2   # → F2 (B×512×28×28)
        self.layer3 = base.layer3   # → F3 (B×1024×14×14)
        self.layer4 = base.layer4   # → F4 (B×2048×7×7)

        # Stages II-III — Multi-Scale Feature Pyramid + ASG
        self.msfp = MultiScaleFeaturePyramid(embed_dim)

        # Stage IV — Patch embedding + ViT self-attention
        self.patch_embed = PatchEmbed(embed_dim, embed_dim, patch_size)
        self.vit         = ViTBlock(embed_dim, nhead, ff_dim)

        # Stage V — Bidirectional Cross-Attention Bridge
        self.cross_attn = CrossAttentionBridge(embed_dim, nhead)

        # Stage VI — Fusion projection + global pooling
        self.fusion_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.pool        = nn.AdaptiveAvgPool1d(1)

        # Stage VII — Uncertainty-aware head
        self.uncertainty_head = UncertaintyHead(
            embed_dim, num_classes, dropout_p, mc_samples
        )

    def forward(self, x: torch.Tensor):
        # Stage I: hierarchical backbone features
        x  = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        # Stages II-III: multi-scale pyramid → fused (B×512×7×7)
        fused      = self.msfp(f2, f3, f4)

        # Stage IV: tokenise → ViT self-attention
        cnn_tokens = self.patch_embed(fused)         # (B, 9, 512)
        vit_tokens = self.vit(cnn_tokens)            # (B, 9, 512)

        # Stage V: bidirectional cross-attention
        cr, vr     = self.cross_attn(cnn_tokens, vit_tokens)

        # Stage VI: concat → linear → avg-pool → z
        combined   = self.fusion_proj(torch.cat([cr, vr], dim=-1))  # (B,9,512)
        z          = self.pool(combined.transpose(1, 2)).squeeze(-1) # (B,512)

        # Stage VII: class prediction + predictive entropy
        return self.uncertainty_head(z)
