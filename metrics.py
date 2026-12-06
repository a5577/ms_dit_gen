"""Quantitative evaluation metrics for multi-source image generation on STL-10.

Metrics:
  - PSNR (dB) ↑
  - SSIM ↑
  - Edge Consistency (Pearson correlation of Sobel gradient maps) ↑
  - Color Layout MAE (L1 error on 8x8 low-frequency color layout) ↓
  - Fréchet Feature Distance (FFD) ↓ & Classification Accuracy Score (CAS %) ↑
    evaluated via an independent STL-10 CNN feature extractor.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """pred, target in [-1, 1], shape (N, 3, H, W)."""
    p = (pred.clamp(-1, 1) + 1.0) * 0.5
    t = (target.clamp(-1, 1) + 1.0) * 0.5
    mse = F.mse_loss(p, t, reduction="none").mean(dim=(1, 2, 3)).clamp(min=1e-10)
    psnr = -10.0 * torch.log10(mse)
    return float(psnr.mean().item())


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> float:
    """Compute mean SSIM on (N, 3, H, W) tensors in [-1, 1]."""
    p = (pred.clamp(-1, 1) + 1.0) * 0.5
    t = (target.clamp(-1, 1) + 1.0) * 0.5
    device, dtype = p.device, p.dtype

    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size).repeat(3, 1, 1, 1)

    pad = window_size // 2
    mu_p = F.conv2d(p, window, padding=pad, groups=3)
    mu_t = F.conv2d(t, window, padding=pad, groups=3)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

    sigma_p2 = F.conv2d(p * p, window, padding=pad, groups=3) - mu_p2
    sigma_t2 = F.conv2d(t * t, window, padding=pad, groups=3) - mu_t2
    sigma_pt = F.conv2d(p * t, window, padding=pad, groups=3) - mu_pt

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / (
        (mu_p2 + mu_t2 + c1) * (sigma_p2 + sigma_t2 + c2) + 1e-8
    )
    return float(ssim_map.mean().item())


def compute_edge_and_color_metrics(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    """Compute Edge Consistency (Pearson r ↑) and Color Layout MAE (↓)."""
    p = (pred.clamp(-1, 1) + 1.0) * 0.5
    t = (target.clamp(-1, 1) + 1.0) * 0.5
    device, dtype = p.device, p.dtype

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)

    def sobel_mag(x: torch.Tensor) -> torch.Tensor:
        g = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        g = F.pad(g, (1, 1, 1, 1), mode="reflect")
        gx, gy = F.conv2d(g, kx), F.conv2d(g, ky)
        return torch.sqrt(gx * gx + gy * gy + 1e-6).flatten(1)

    ep = sobel_mag(p)
    et = sobel_mag(t)
    ep_c = ep - ep.mean(dim=1, keepdim=True)
    et_c = et - et.mean(dim=1, keepdim=True)
    corr = (ep_c * et_c).sum(dim=1) / (
        torch.sqrt((ep_c ** 2).sum(dim=1) * (et_c ** 2).sum(dim=1)) + 1e-8
    )
    edge_corr = float(corr.mean().item())

    # Low-frequency 8x8 color layout L1 error on [0, 1] scale
    cp = F.adaptive_avg_pool2d(p, (8, 8))
    ct = F.adaptive_avg_pool2d(t, (8, 8))
    color_mae = float(F.l1_loss(cp, ct).item())
    return edge_corr, color_mae


class EvalFeatureNet(nn.Module):
    """Independent 64x64 STL-10 CNN trained strictly on real data for FFD & CAS evaluation."""

    def __init__(self, num_classes: int = 10, feat_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, feat_dim, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        return self.head(feat), feat


def frechet_distance(feat_real: np.ndarray, feat_gen: np.ndarray) -> float:
    mu1, mu2 = np.mean(feat_real, axis=0), np.mean(feat_gen, axis=0)
    sigma1 = np.cov(feat_real, rowvar=False) + np.eye(feat_real.shape[1]) * 1e-5
    sigma2 = np.cov(feat_gen, rowvar=False) + np.eye(feat_gen.shape[1]) * 1e-5
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(fid, 0.0)
