"""
Pure Colorless Structural-Contour Re-ID Branch (ShapeContourReIDNet).

By feeding only per-image normalized luminance + multi-scale Sobel edge contours
(zero RGB hue/chroma channels), garment color shortcuts are eliminated by
construction while preserving head outline, hair, proportions, posture, and shoes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InstanceNormalizedContourStem(nn.Module):
    """Maps [-1, 1] RGB (B, 3, 160, 60) -> zero-hue 3-channel structural tensor [NormLuma, EdgeX, EdgeY]."""

    def __init__(self):
        super().__init__()
        luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("luma_w", luma_w)
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, x_neg1_pos1: torch.Tensor) -> torch.Tensor:
        rgb_01 = x_neg1_pos1 * 0.5 + 0.5
        luma = (rgb_01 * self.luma_w).sum(dim=1, keepdim=True)  # (B, 1, 160, 60)
        # Per-image brightness/contrast normalization makes low-light & exposure uniform
        mean_l = luma.mean(dim=(2, 3), keepdim=True)
        std_l = luma.std(dim=(2, 3), keepdim=True).clamp(min=0.05)
        norm_luma = ((luma - mean_l) / std_l).clamp(-3.0, 3.0)

        gx = torch.abs(F.conv2d(norm_luma, self.sobel_x, padding=1))
        gy = torch.abs(F.conv2d(norm_luma, self.sobel_y, padding=1))
        return torch.cat([norm_luma, gx * 1.5 - 0.5, gy * 1.5 - 0.5], dim=1)


class ShapeContourReIDNet(nn.Module):
    """
    Lightweight structural MobileNetV3-Small Re-ID branch outputting global + 5-strip
    colorless identity embeddings and a calibrated structural pairwise metric head.
    """

    def __init__(self, pretrained: bool = True, num_classes: int = 0, dropout_p: float = 0.25):
        super().__init__()
        import torchvision

        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.stem = InstanceNormalizedContourStem()
        self.features = torchvision.models.mobilenet_v3_small(weights=weights).features

        self.global_proj = nn.Sequential(
            nn.Linear(576, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.Hardswish(),
        )
        self.part_conv = nn.Sequential(
            nn.Conv1d(576, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.Hardswish(),
        )
        self.bn_neck = nn.BatchNorm1d(576)
        self.id_classifier = nn.Linear(576, num_classes, bias=False) if num_classes > 0 else None

        self.pair_head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(576 + 6, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 2),
        )

    def encode_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_in = self.stem(x)
        f = self.features(s_in)
        g_vec = self.global_proj(f.mean(dim=(2, 3)))
        p_vec = self.part_conv(f.mean(dim=3))
        raw_emb = torch.cat([g_vec, p_vec.flatten(1)], dim=1)
        neck_emb = self.bn_neck(raw_emb)
        return (
            raw_emb,
            F.normalize(neck_emb, p=2, dim=1),
            F.normalize(g_vec, p=2, dim=1),
            F.normalize(p_vec, p=2, dim=1),
        )

    def compare_embeddings(self, e1, e2, g1, g2, p1, p2) -> torch.Tensor:
        sq_diff = (e1 - e2).pow(2)
        cos_global = (g1 * g2).sum(dim=1, keepdim=True)
        cos_parts = (p1 * p2).sum(dim=1)
        return self.pair_head(torch.cat([sq_diff, cos_global, cos_parts], dim=1))

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        _, e1, g1, p1 = self.encode_features(img1)
        _, e2, g2, p2 = self.encode_features(img2)
        return self.compare_embeddings(e1, e2, g1, g2, p1, p2)
