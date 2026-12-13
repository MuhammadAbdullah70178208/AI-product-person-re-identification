"""
Experimental Clothing-Invariant Person Re-Identification Model: CI_MobileNetV3Net.

Design principles:
1. Preserves (B, 3, 160, 60) [-1, 1] input compatibility for future browser ONNX deployment.
2. Augments RGB features with a differentiable ONNX-clean Luminance + Sobel Edge Contour branch
   so head outline, posture, and silhouette cues persist across garment color changes.
3. Decomposes MobileNetV3-Small maps into Global (256-d) + 5 Horizontal Strips (64-d each)
   with learned strip confidence attention to downweight cloth-ambiguous torso bands.
4. Uses a Gradient Reversal Layer + Clothing-Adversarial Classifier (CAL-inspired) during
   training only so `e_id` strips out outfit identity shortcuts while retaining biometric identity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Reverses gradients by `-alpha` during backpropagation to enforce domain/cloth invariance."""

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return _GradientReversalFn.apply(x, alpha)


class DualCueContourStem(nn.Module):
    """
    Combines ImageNet-normalized RGB with ONNX-compatible Sobel edge & luminance structural maps.
    Pure standard Conv2d/elementwise ops ensure Opset-17 ONNX Runtime Web compatibility.
    """

    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)

        luma_w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("luma_w", luma_w)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        # Learnable projection from structural maps [Luma, EdgeX_abs, EdgeY_abs] -> residual 3-ch offset
        self.contour_proj = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(),
            nn.Conv2d(16, 3, kernel_size=1, bias=False),
        )
        self.mix_logit = nn.Parameter(torch.tensor(-1.1))  # sigmoid(-1.1) ~= 0.25 residual weight initially

    def forward(self, x_neg1_pos1: torch.Tensor) -> torch.Tensor:
        rgb_01 = x_neg1_pos1 * 0.5 + 0.5
        rgb_norm = (rgb_01 - self.img_mean) / self.img_std

        luma = (rgb_01 * self.luma_w).sum(dim=1, keepdim=True)
        gx = torch.abs(F.conv2d(luma, self.sobel_x, padding=1))
        gy = torch.abs(F.conv2d(luma, self.sobel_y, padding=1))
        struct_3 = torch.cat([luma - 0.5, gx, gy], dim=1)
        struct_res = self.contour_proj(struct_3)

        alpha = torch.sigmoid(self.mix_logit)
        return rgb_norm + alpha * struct_res


class CI_MobileNetV3Net(nn.Module):
    """
    Experimental Clothing-Invariant Part-Aware Siamese Re-ID network.
    """

    def __init__(
        self,
        pretrained: bool = True,
        num_ids: int = 0,
        num_clothes: int = 0,
        dropout_p: float = 0.25,
    ):
        super().__init__()
        import torchvision

        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.stem = DualCueContourStem()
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
        # Predict per-strip confidence [0..1] (Head/Upper/Mid/Thighs/Shoes) to suppress cloth-noisy strips
        self.part_conf_head = nn.Sequential(
            nn.Conv1d(64, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.bn_neck = nn.BatchNorm1d(576)

        # Training-only supervised + adversarial heads (excluded during inference/ONNX export)
        self.id_classifier = nn.Linear(576, num_ids, bias=False) if num_ids > 0 else None
        self.grl = GradientReversalLayer()
        self.cloth_classifier = (
            nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(576, 128),
                nn.ReLU(),
                nn.Linear(128, num_clothes),
            )
            if num_clothes > 0
            else None
        )

        # PairHead receives sq_diff(576) + cos_global(1) + cos_parts(5) + weighted_part_cos(1) + mean_conf(1) = 584
        self.pair_head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(576 + 8, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 2),
        )

    def encode_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_fused = self.stem(x)
        f = self.features(x_fused)  # (B, 576, 5, 2)
        g_vec = self.global_proj(f.mean(dim=(2, 3)))  # (B, 256)
        p_vec = self.part_conv(f.mean(dim=3))  # (B, 64, 5)
        p_conf = self.part_conf_head(p_vec).squeeze(1)  # (B, 5)

        raw_emb = torch.cat([g_vec, p_vec.flatten(1)], dim=1)  # (B, 576)
        neck_emb = self.bn_neck(raw_emb)
        e_norm = F.normalize(neck_emb, p=2, dim=1)
        g_norm = F.normalize(g_vec, p=2, dim=1)
        p_norm = F.normalize(p_vec, p=2, dim=1)
        return raw_emb, e_norm, g_norm, p_norm, p_conf

    def forward_cloth_adversary(self, e_norm: torch.Tensor, grl_alpha: float = 1.0) -> torch.Tensor:
        if self.cloth_classifier is None:
            raise RuntimeError("cloth_classifier not initialized (num_clothes=0)")
        return self.cloth_classifier(self.grl(e_norm, grl_alpha))

    def compare_embeddings(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        c1: torch.Tensor,
        c2: torch.Tensor,
    ) -> torch.Tensor:
        sq_diff = (e1 - e2).pow(2)
        cos_global = (g1 * g2).sum(dim=1, keepdim=True)
        cos_parts = (p1 * p2).sum(dim=1)  # (B, 5)
        joint_conf = (c1 * c2).clamp(min=1e-4)
        w_sum = joint_conf.sum(dim=1, keepdim=True)
        cos_weighted = ((cos_parts * joint_conf).sum(dim=1, keepdim=True)) / w_sum
        mean_conf = joint_conf.mean(dim=1, keepdim=True)
        pair_feats = torch.cat([sq_diff, cos_global, cos_parts, cos_weighted, mean_conf], dim=1)
        return self.pair_head(pair_feats)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        _, e1, g1, p1, c1 = self.encode_features(img1)
        _, e2, g2, p2, c2 = self.encode_features(img2)
        return self.compare_embeddings(e1, e2, g1, g2, p1, p2, c1, c2)
