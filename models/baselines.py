"""
Baseline / comparison models used in the MS-CATNet paper:
  1. ConvBiFuseNet   — dual ResNet-50 with BiFusion blocks
  2. TripleCNNEnsemble — ResNet-50 + EfficientNet-B3 + DenseNet-121
  3. ViTCrossAttn    — single-scale ViT + unidirectional cross-attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .blocks import CBAM, SEBlock, PatchEmbed, ViTBlock


# ---------------------------------------------------------------------------
# 1. ConvBiFuseNet
# ---------------------------------------------------------------------------

class BiFusionBlock(nn.Module):
    """Bidirectional SE-weighted fusion of two feature maps."""
    def __init__(self, channels: int):
        super().__init__()
        self.se_ab = SEBlock(channels * 2)
        self.se_ba = SEBlock(channels * 2)
        self.proj  = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU()
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ab = self.se_ab(torch.cat([a, b], dim=1))
        ba = self.se_ba(torch.cat([b, a], dim=1))
        return self.proj(ab + ba)


class ConvBiFuseNet(nn.Module):
    """Two-branch ResNet-50 fusion model.
    
    Branch-1 uses ImageNet pretrained weights; Branch-2 is randomly
    initialised to provide complementary feature diversity.
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        b1 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        b2 = models.resnet50(weights=None)

        self.b1_stem   = nn.Sequential(b1.conv1, b1.bn1, b1.relu, b1.maxpool)
        self.b1_layer1 = b1.layer1
        self.b1_layer2 = b1.layer2
        self.b1_layer3 = b1.layer3
        self.b1_layer4 = b1.layer4

        self.b2_stem   = nn.Sequential(b2.conv1, b2.bn1, b2.relu, b2.maxpool)
        self.b2_layer1 = b2.layer1
        self.b2_layer2 = b2.layer2
        self.b2_layer3 = b2.layer3
        self.b2_layer4 = b2.layer4

        self.fuse4    = BiFusionBlock(2048)
        self.cbam_out = CBAM(2048)
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.head     = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(2048, num_classes)
        )

    def _branch(self, stem, l1, l2, l3, l4, x):
        x  = stem(x)
        x  = l1(x); x = l2(x)
        r3 = l3(x); r4 = l4(r3)
        return r3, r4

    def forward(self, x: torch.Tensor):
        _, l4a = self._branch(
            self.b1_stem, self.b1_layer1, self.b1_layer2,
            self.b1_layer3, self.b1_layer4, x
        )
        _, l4b = self._branch(
            self.b2_stem, self.b2_layer1, self.b2_layer2,
            self.b2_layer3, self.b2_layer4, x
        )
        f4 = self.fuse4(l4a, l4b)
        f4 = self.cbam_out(f4)
        z  = self.pool(f4).flatten(1)
        return self.head(z), None


# ---------------------------------------------------------------------------
# 2. Triple-CNN Ensemble
# ---------------------------------------------------------------------------

class TripleCNNEnsemble(nn.Module):
    """Soft-voting ensemble of ResNet-50, EfficientNet-B3, DenseNet-121."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        # --- ResNet-50 branch ---
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.rn_stem   = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.rn_layer1 = rn.layer1
        self.rn_layer2 = rn.layer2
        self.rn_layer3 = rn.layer3
        self.rn_layer4 = rn.layer4
        self.rn_pool   = nn.AdaptiveAvgPool2d(1)
        self.rn_head   = nn.Linear(2048, num_classes)

        # --- EfficientNet-B3 branch ---
        en = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        self.en_features = en.features
        self.en_pool     = nn.AdaptiveAvgPool2d(1)
        self.en_head     = nn.Linear(1536, num_classes)

        # --- DenseNet-121 branch ---
        dn = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        self.dn_features = dn.features
        self.dn_pool     = nn.AdaptiveAvgPool2d(1)
        self.dn_head     = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor):
        # ResNet branch
        r  = self.rn_stem(x)
        r  = self.rn_layer1(r); r = self.rn_layer2(r)
        r  = self.rn_layer3(r); r = self.rn_layer4(r)
        l1 = torch.softmax(self.rn_head(self.rn_pool(r).flatten(1)), dim=-1)

        # EfficientNet branch
        e  = self.en_features(x)
        l2 = torch.softmax(self.en_head(self.en_pool(e).flatten(1)), dim=-1)

        # DenseNet branch
        d  = F.relu(self.dn_features(x))
        l3 = torch.softmax(self.dn_head(self.dn_pool(d).flatten(1)), dim=-1)

        return (l1 + l2 + l3) / 3.0, None


# ---------------------------------------------------------------------------
# 3. ViT + Cross-Attention (single-scale / unidirectional ablation)
# ---------------------------------------------------------------------------

class ViTCrossAttn(nn.Module):
    """Single-scale ResNet-50 + unidirectional cross-attention baseline.
    
    Corresponds to ablation variant M5 in the paper.
    """
    def __init__(
        self,
        num_classes: int = 3,
        embed_dim: int = 512,
        nhead: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.stem   = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.proj = nn.Sequential(
            nn.Conv2d(2048, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim), nn.ReLU()
        )
        self.patch_embed = PatchEmbed(embed_dim, embed_dim, patch_size=2)
        self.vit         = ViTBlock(embed_dim, nhead, ff_dim, dropout)
        self.cross       = nn.MultiheadAttention(
            embed_dim, nhead, dropout=dropout, batch_first=True
        )
        self.norm        = nn.LayerNorm(embed_dim)
        self.pool        = nn.AdaptiveAvgPool1d(1)
        self.head        = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x: torch.Tensor):
        x  = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        fp     = self.proj(f4)
        ct     = self.patch_embed(fp)
        vt     = self.vit(ct)
        fused, _ = self.cross(ct, vt, vt)      # CNN queries ViT (unidirectional)
        fused  = self.norm(ct + fused)
        z      = self.pool(fused.transpose(1, 2)).squeeze(-1)
        return self.head(z), None
