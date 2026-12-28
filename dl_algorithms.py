"""Deep Learning Reference-Based Color Transfer & Neural 3D LUT Engines (PyTorch + Apple MPS).

Implements 4 real neural color-matching engines powered by pretrained torchvision
models (VGG19, DeepLabV3-MobileNetV3) and PyTorch GPU/MPS optimization:

  1. dl_nilut          : Neural Implicit 3D LUT (inspired by mv-lab/nilut) trained live
                         on-device with VGG19 perceptual style + 3-zone tonal loss.
  2. dl_neural_ct      : VGG19 Semantic Correspondence Color Transfer (inspired by
                         hmmlillian/Neural-Color-Transfer) + edge-preserving Guided Filter.
  3. dl_semantic_canon : DeepLabV3 Semantic Segmentation + Canonical Neutral Normalization
                         (inspired by CanonCGT + semantic foreground/background grading).
  4. dl_zone_neural    : Differentiable Lift/Gamma/Gain + Color Matrix Neural Grading
                         optimized against VGG19 style & multi-zone Oklab moments.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lut_engine import MatchConfig, create_identity_lut

_MODEL_LOCK = threading.Lock()
_VGG19_EXTRACTOR: nn.Module | None = None
_DEEPLAB_MODEL: nn.Module | None = None


def get_torch_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_label() -> str:
    dev = get_torch_device()
    if dev.type == "mps":
        return "Apple MPS GPU"
    if dev.type == "cuda":
        return "NVIDIA CUDA GPU"
    return "CPU"


# ---------------------------------------------------------------------------
# Lazy-loaded Pretrained Models (VGG19 + DeepLabV3)
# ---------------------------------------------------------------------------

def _bundled_model_path(filename: str) -> Path | None:
    """Locate offline bundled pretrained weights when packaged with PyInstaller or local models/."""
    roots = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        roots.append(Path(sys._MEIPASS) / "models")
    roots.append(Path(__file__).resolve().parent / "models")
    for r in roots:
        cand = r / filename
        if cand.exists():
            return cand
    return None


class _VGG19MultiScale(nn.Module):
    """Extract multi-scale perceptual & semantic features from pretrained ResNet18 (fast, 44MB)."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        local_w = _bundled_model_path("resnet18-f37072fd.pth")
        if local_w is not None:
            net = resnet18(weights=None)
            net.load_state_dict(torch.load(local_w, map_location="cpu", weights_only=True))
        else:
            net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layer1 = net.layer1  # 1/4 res, low-level color/texture
        self.layer2 = net.layer2  # 1/8 res, mid-level tone/structure
        self.layer3 = net.layer3  # 1/16 res, high-level semantics
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        xn = (x - self.mean) / self.std
        f1 = self.stem(xn)
        f2 = self.layer1(self.pool(f1))
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)
        return f1, f2, f3, f4


def _get_vgg19(device: torch.device) -> nn.Module:
    global _VGG19_EXTRACTOR
    with _MODEL_LOCK:
        if _VGG19_EXTRACTOR is None:
            _VGG19_EXTRACTOR = _VGG19MultiScale().eval().to(device)
    return _VGG19_EXTRACTOR


def _get_deeplab(device: torch.device) -> nn.Module:
    global _DEEPLAB_MODEL
    with _MODEL_LOCK:
        if _DEEPLAB_MODEL is None:
            from torchvision.models.segmentation import (
                DeepLabV3_MobileNet_V3_Large_Weights,
                deeplabv3_mobilenet_v3_large,
            )

            local_w = _bundled_model_path("deeplabv3_mobilenet_v3_large-fc3c493d.pth")
            if local_w is not None:
                model = deeplabv3_mobilenet_v3_large(
                    weights=None, weights_backbone=None, aux_loss=True
                )
                model.load_state_dict(
                    torch.load(local_w, map_location="cpu", weights_only=True),
                    strict=False,
                )
                _DEEPLAB_MODEL = model.eval().to(device)
            else:
                _DEEPLAB_MODEL = (
                    deeplabv3_mobilenet_v3_large(
                        weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
                    )
                    .eval()
                    .to(device)
                )
    return _DEEPLAB_MODEL


# ---------------------------------------------------------------------------
# Helpers: Tensor Conversion, Guided Filter & Differentiable Losses
# ---------------------------------------------------------------------------

def _np_to_tensor(img: np.ndarray, device: torch.device, max_side: int | None = None) -> torch.Tensor:
    arr = img
    if max_side is not None and max(img.shape[:2]) > max_side:
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        arr = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).to(device=device, dtype=torch.float32)
    return t.clamp(0.0, 1.0).contiguous()


def _guided_filter_color(guide: np.ndarray, src: np.ndarray, radius: int = 12, eps: float = 1e-3) -> np.ndarray:
    """Fast per-channel edge-preserving guided filter using OpenCV boxFilter."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    mean_g = cv2.boxFilter(g, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    corr_g = cv2.boxFilter(g * g, -1, ksize)
    corr_gp = cv2.boxFilter(g * p, -1, ksize)
    var_g = corr_g - mean_g * mean_g
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return np.clip(mean_a * g + mean_b, 0.0, 1.0).astype(np.float32)


def _rgb_to_oklab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable sRGB [0,1] (B,3,H,W) -> Oklab (B,3,H,W)."""
    x = rgb.clamp(1e-5, 1.0)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(1e-6)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(1e-6)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(1e-6)
    l_ = l.pow(1.0 / 3.0)
    m_ = m.pow(1.0 / 3.0)
    s_ = s.pow(1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, a, b_], dim=1)


def _vgg_style_loss(
    feats_out: tuple[torch.Tensor, ...],
    ref_stats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Multi-scale VGG19 channel mean/std + normalized Gram style loss."""
    weights = (1.2, 1.0, 0.8, 0.4)
    loss = torch.zeros((), device=feats_out[0].device)
    for w, fo, (rm, rs, rg) in zip(weights, feats_out, ref_stats):
        b, c, h, ww = fo.shape
        flat = fo.contiguous().reshape(b, c, -1)
        om = flat.mean(dim=-1)
        os = flat.std(dim=-1) + 1e-5
        gram = (flat @ flat.transpose(1, 2)) / (c * h * ww)
        loss = loss + w * (
            F.l1_loss(om, rm)
            + F.l1_loss(os, rs)
            + 0.4 * F.mse_loss(gram, rg)
        )
    return loss


def _zone_moment_loss(out_lab: torch.Tensor, ref_lab: torch.Tensor) -> torch.Tensor:
    """Align shadows, midtones, and highlights independently in Oklab (Lift/Gamma/Gain)."""
    out_flat = out_lab.contiguous().reshape(3, -1)  # (3, N)
    ref_flat = ref_lab.contiguous().reshape(3, -1)
    lo, lr = out_flat[0], ref_flat[0]

    # Soft zone weights: shadows (<0.4), midtones (~0.55), highlights (>0.7)
    zones = [
        (torch.sigmoid((0.40 - lo) * 10.0), torch.sigmoid((0.40 - lr) * 10.0)),
        (torch.exp(-((lo - 0.55) / 0.20) ** 2), torch.exp(-((lr - 0.55) / 0.20) ** 2)),
        (torch.sigmoid((lo - 0.68) * 10.0), torch.sigmoid((lr - 0.68) * 10.0)),
    ]
    loss = torch.zeros((), device=out_lab.device)
    for wo, wr in zones:
        wo_n = wo / (wo.sum() + 1e-5)
        wr_n = wr / (wr.sum() + 1e-5)
        mu_o = (out_flat * wo_n.unsqueeze(0)).sum(dim=1)
        mu_r = (ref_flat * wr_n.unsqueeze(0)).sum(dim=1)
        var_o = ((out_flat - mu_o.unsqueeze(1)) ** 2 * wo_n.unsqueeze(0)).sum(dim=1)
        var_r = ((ref_flat - mu_r.unsqueeze(1)) ** 2 * wr_n.unsqueeze(0)).sum(dim=1)
        loss = loss + F.l1_loss(mu_o, mu_r) + 0.6 * F.l1_loss(
            torch.sqrt(var_o + 1e-5), torch.sqrt(var_r + 1e-5)
        )

    # Also align sorted quantile curves per Oklab channel (use sort for full MPS compatibility)
    n_o = out_flat.shape[1]
    n_r = ref_flat.shape[1]
    idx_o = torch.linspace(int(0.02 * (n_o - 1)), int(0.98 * (n_o - 1)), 32, device=out_lab.device).long()
    idx_r = torch.linspace(int(0.02 * (n_r - 1)), int(0.98 * (n_r - 1)), 32, device=out_lab.device).long()
    for ch in range(3):
        so, _ = torch.sort(out_flat[ch].contiguous())
        sr, _ = torch.sort(ref_flat[ch].contiguous())
        loss = loss + 0.8 * F.l1_loss(so[idx_o], sr[idx_r])
    return loss


# ---------------------------------------------------------------------------
# 1. Neural Implicit 3D LUT (mv-lab/nilut + VGG19 Perceptual Loss)
# ---------------------------------------------------------------------------

class _NILUTNet(nn.Module):
    """Lightweight residual MLP representing a continuous 3D color LUT."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        # Initialize final layer near zero so initial mapping is identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # rgb: (..., 3) in [0, 1]
        return (rgb + 0.35 * torch.tanh(self.net(rgb * 2.0 - 1.0))).clamp(0.0, 1.0)


def fit_nilut_3d(
    src_fit: np.ndarray,
    ref_fit: np.ndarray,
    cfg: MatchConfig,
) -> np.ndarray:
    """Train a Neural Implicit 3D LUT live on MPS/CPU with VGG19 style + 3-zone Oklab loss."""
    device = get_torch_device()
    vgg = _get_vgg19(device)

    src_t = _np_to_tensor(src_fit, device, max_side=224)
    ref_t = _np_to_tensor(ref_fit, device, max_side=224)
    _, _, h, w = src_t.shape

    with torch.no_grad():
        ref_feats = vgg(ref_t)
        ref_stats = []
        for fr in ref_feats:
            b, c, fh, fw = fr.shape
            flat = fr.contiguous().reshape(b, c, -1)
            rm = flat.mean(dim=-1)
            rs = flat.std(dim=-1) + 1e-5
            rg = (flat @ flat.transpose(1, 2)) / (c * fh * fw)
            ref_stats.append((rm, rs, rg))
        ref_lab = _rgb_to_oklab_torch(ref_t)

    torch.manual_seed(cfg.seed)
    model = _NILUTNet(hidden=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=8e-3)

    src_pixels = src_t.permute(0, 2, 3, 1).contiguous().reshape(-1, 3)  # (H*W, 3)

    # 11^3 lattice for strict monotonicity & 3D smoothness regularization (prevents solarization)
    reg_grid = torch.from_numpy(create_identity_lut(11)).to(device)  # (11,11,11,3)

    steps = max(40, min(75, cfg.iterations * 2))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out_pixels = model(src_pixels)
        out_t = out_pixels.reshape(1, h, w, 3).permute(0, 3, 1, 2).contiguous()

        out_feats = vgg(out_t)
        l_style = _vgg_style_loss(out_feats, ref_stats)

        out_lab = _rgb_to_oklab_torch(out_t)
        l_zone = _zone_moment_loss(out_lab, ref_lab)

        # 3D LUT monotonicity & smoothness regularization on 11^3 grid
        lut_reg = model(reg_grid.reshape(-1, 3)).reshape(11, 11, 11, 3)
        dr = lut_reg[1:] - lut_reg[:-1]
        dg = lut_reg[:, 1:] - lut_reg[:, :-1]
        db = lut_reg[:, :, 1:] - lut_reg[:, :, :-1]

        # Enforce strictly non-decreasing primary channels & luma (eliminates highlight inversion)
        l_mono = (
            F.relu(-dr[..., 0]).pow(2).mean()
            + F.relu(-dg[..., 1]).pow(2).mean()
            + F.relu(-db[..., 2]).pow(2).mean()
            + F.relu(-(0.299 * dr[..., 0] + 0.587 * dr[..., 1] + 0.114 * dr[..., 2])).pow(2).mean()
            + F.relu(-(0.299 * dg[..., 0] + 0.587 * dg[..., 1] + 0.114 * dg[..., 2])).pow(2).mean()
            + F.relu(-(0.299 * db[..., 0] + 0.587 * db[..., 1] + 0.114 * db[..., 2])).pow(2).mean()
        )

        # Second-order smoothness (curvature penalty) on delta from identity
        delta_reg = lut_reg - reg_grid
        l_smooth = (
            (delta_reg[1:] - delta_reg[:-1]).pow(2).mean()
            + (delta_reg[:, 1:] - delta_reg[:, :-1]).pow(2).mean()
            + (delta_reg[:, :, 1:] - delta_reg[:, :, :-1]).pow(2).mean()
        )

        loss = 0.15 * l_style + 1.8 * l_zone + 120.0 * l_mono + 2.5 * l_smooth
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        id_lut = create_identity_lut(cfg.lut_size)
        grid_t = torch.from_numpy(id_lut.reshape(-1, 3)).to(device)
        lut_out = model(grid_t).reshape(cfg.lut_size, cfg.lut_size, cfg.lut_size, 3)
        return lut_out.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 2. VGG19 Semantic Correspondence Color Transfer (Neural-Color-Transfer)
# ---------------------------------------------------------------------------

def run_vgg19_semantic_transfer(
    src_img: np.ndarray,
    ref_fit: np.ndarray,
) -> np.ndarray:
    """Match regions semantically using VGG19 deep features, then transfer local Oklab color
    and refine to full resolution with an edge-preserving guided filter.
    """
    device = get_torch_device()
    vgg = _get_vgg19(device)

    src_t = _np_to_tensor(src_img, device, max_side=256)
    ref_t = _np_to_tensor(ref_fit, device, max_side=256)

    with torch.no_grad():
        s1, s2, s3, s4 = vgg(src_t)
        r1, r2, r3, r4 = vgg(ref_t)

        # Pool features to a compact semantic grid (~32x32) for fast exact correspondence
        gh, gw = max(16, s3.shape[2] // 2), max(16, s3.shape[3] // 2)
        rh, rw = max(16, r3.shape[2] // 2), max(16, r3.shape[3] // 2)

        def _pack_feats(f2: torch.Tensor, f3: torch.Tensor, f4: torch.Tensor, th: int, tw: int) -> torch.Tensor:
            p2 = F.normalize(F.interpolate(f2, size=(th, tw), mode="bilinear", align_corners=False), dim=1)
            p3 = F.normalize(F.interpolate(f3, size=(th, tw), mode="bilinear", align_corners=False), dim=1)
            p4 = F.normalize(F.interpolate(f4, size=(th, tw), mode="bilinear", align_corners=False), dim=1)
            cat = torch.cat([0.5 * p2, 1.0 * p3, 1.2 * p4], dim=1)  # (1, C, th, tw)
            return F.normalize(cat, dim=1).squeeze(0).permute(1, 2, 0).contiguous().reshape(-1, cat.shape[1])

        sf = _pack_feats(s2, s3, s4, gh, gw)  # (Ns, C)
        rf = _pack_feats(r2, r3, r4, rh, rw)  # (Nr, C)

        # Compute semantic cosine similarity & soft top-k attention weights
        sim = sf @ rf.T  # (Ns, Nr)
        k = min(24, sim.shape[1])
        topk_vals, topk_idx = torch.topk(sim, k=k, dim=1)
        attn = F.softmax(topk_vals * 14.0, dim=1)  # sharp semantic matching

        # Compute Oklab local mean & std on the same grids (interpolate works for all sizes on MPS)
        src_lab_t = _rgb_to_oklab_torch(src_t)
        ref_lab_t = _rgb_to_oklab_torch(ref_t)
        src_lab_grid = F.interpolate(src_lab_t, size=(gh, gw), mode="bilinear", align_corners=False)
        ref_lab_grid = F.interpolate(ref_lab_t, size=(rh, rw), mode="bilinear", align_corners=False)
        src_lab_sq = F.interpolate(src_lab_t.pow(2), size=(gh, gw), mode="bilinear", align_corners=False)
        ref_lab_sq = F.interpolate(ref_lab_t.pow(2), size=(rh, rw), mode="bilinear", align_corners=False)

        s_mu = src_lab_grid.squeeze(0).permute(1, 2, 0).contiguous().reshape(-1, 3)
        r_mu = ref_lab_grid.squeeze(0).permute(1, 2, 0).contiguous().reshape(-1, 3)
        s_std = torch.sqrt((src_lab_sq.squeeze(0).permute(1, 2, 0).contiguous().reshape(-1, 3) - s_mu.pow(2)).clamp(1e-5))
        r_std = torch.sqrt((ref_lab_sq.squeeze(0).permute(1, 2, 0).contiguous().reshape(-1, 3) - r_mu.pow(2)).clamp(1e-5))

        # Gather matched reference mean & std for each source semantic patch
        r_mu_k = r_mu[topk_idx]    # (Ns, k, 3)
        r_std_k = r_std[topk_idx]  # (Ns, k, 3)
        target_mu = (attn.unsqueeze(-1) * r_mu_k).sum(dim=1)    # (Ns, 3)
        target_std = (attn.unsqueeze(-1) * r_std_k).sum(dim=1)  # (Ns, 3)

        # Smooth affine parameters (scale & shift in Oklab) on the semantic grid
        scale_map = (target_std / (s_std + 0.04)).clamp(0.45, 2.2)
        shift_map = target_mu - scale_map * s_mu

        scale_img = scale_map.reshape(1, gh, gw, 3).permute(0, 3, 1, 2).contiguous()
        shift_img = shift_map.reshape(1, gh, gw, 3).permute(0, 3, 1, 2).contiguous()

        # Upsample affine maps to source resolution
        full_h, full_w = src_img.shape[:2]
        scale_up = F.interpolate(scale_img, size=(full_h, full_w), mode="bilinear", align_corners=False)
        shift_up = F.interpolate(shift_img, size=(full_h, full_w), mode="bilinear", align_corners=False)

        scale_np = scale_up.squeeze(0).permute(1, 2, 0).cpu().numpy()
        shift_np = shift_up.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Apply spatially adaptive Oklab transform and refine with edge-preserving guided filter
    from color_space import oklab_to_srgb, srgb_to_oklab

    src_lab_full = srgb_to_oklab(src_img)
    raw_out_lab = src_lab_full * scale_np + shift_np
    raw_out_lab[..., 0] = np.clip(raw_out_lab[..., 0], 0.0, 1.0)
    raw_out_srgb = oklab_to_srgb(raw_out_lab, soft_gamut_clip=True)

    # Edge-preserving guided filter keeps edges crisp and prevents semantic boundary halos
    radius = max(8, min(24, min(src_img.shape[:2]) // 32))
    return _guided_filter_color(src_img, raw_out_srgb, radius=radius, eps=2e-3)


# ---------------------------------------------------------------------------
# 3. DeepLabV3 Semantic Segmentation + Canonical Neutral Grading (CanonCGT-inspired)
# ---------------------------------------------------------------------------

def _canonical_neutralize(img_srgb: np.ndarray) -> np.ndarray:
    """Normalize source photo toward a neutral canonical white-balance & exposure domain."""
    from color_space import oklab_to_srgb, srgb_to_oklab

    lab = srgb_to_oklab(img_srgb)
    # Soft white-balance neutralization (remove strong color cast by 55%)
    med_a = float(np.median(lab[..., 1]))
    med_b = float(np.median(lab[..., 2]))
    lab[..., 1] -= 0.55 * med_a
    lab[..., 2] -= 0.55 * med_b

    # Soft exposure & contrast normalization (stretch 2%-98% lightness gently toward [0.06, 0.94])
    p_lo, p_hi = np.percentile(lab[..., 0], [2.0, 98.0])
    if p_hi - p_lo > 0.08:
        norm_L = (lab[..., 0] - p_lo) / (p_hi - p_lo) * 0.88 + 0.06
        lab[..., 0] = 0.5 * lab[..., 0] + 0.5 * np.clip(norm_L, 0.0, 1.0)

    return oklab_to_srgb(lab, soft_gamut_clip=True)


def _segment_foreground_mask(img_srgb: np.ndarray, device: torch.device) -> tuple[np.ndarray, set[int]]:
    """Run pretrained DeepLabV3-MobileNetV3 to get foreground probability mask and detected classes."""
    model = _get_deeplab(device)
    t = _np_to_tensor(img_srgb, device, max_side=384)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)

    with torch.no_grad():
        logits = model((t - mean) / std)["out"]  # (1, 21, H, W)
        probs = F.softmax(logits, dim=1)
        # Foreground = 1 - background(class 0)
        fg_prob = (1.0 - probs[:, 0:1]).clamp(0.0, 1.0)
        cls_map = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        fg_up = F.interpolate(fg_prob, size=img_srgb.shape[:2], mode="bilinear", align_corners=False)
        fg_np = fg_up.squeeze().cpu().numpy().astype(np.float32)

    detected = set(int(c) for c in np.unique(cls_map) if c != 0)
    return fg_np, detected


def _match_region_oklab(
    src_lab: np.ndarray,
    ref_lab: np.ndarray,
    src_mask: np.ndarray,
    ref_mask: np.ndarray,
) -> np.ndarray:
    """Match Oklab mean/std + quantile lightness for a masked region."""
    s_pts = src_lab[src_mask > 0.35]
    r_pts = ref_lab[ref_mask > 0.35]
    if len(s_pts) < 64:
        s_pts = src_lab.reshape(-1, 3)
    if len(r_pts) < 64:
        r_pts = ref_lab.reshape(-1, 3)

    s_mu, s_std = s_pts.mean(axis=0), s_pts.std(axis=0) + 1e-4
    r_mu, r_std = r_pts.mean(axis=0), r_pts.std(axis=0) + 1e-4
    ratio = np.clip(r_std / s_std, 0.45, 2.1)

    out = (src_lab - s_mu) * ratio + r_mu
    out[..., 0] = np.clip(out[..., 0], 0.0, 1.0)
    return out


def run_semantic_canonical_transfer(
    src_img: np.ndarray,
    ref_fit: np.ndarray,
) -> np.ndarray:
    """Canonical neutralize source -> DeepLabV3 segment FG/BG -> match independently -> guided blend."""
    from color_space import oklab_to_srgb, srgb_to_oklab

    device = get_torch_device()
    src_canon = _canonical_neutralize(src_img)

    src_fg, src_cls = _segment_foreground_mask(src_img, device)
    ref_fg, ref_cls = _segment_foreground_mask(ref_fit, device)

    src_lab = srgb_to_oklab(src_canon)
    ref_lab = srgb_to_oklab(ref_fit)

    # Background matching
    bg_matched_lab = _match_region_oklab(src_lab, ref_lab, 1.0 - src_fg, 1.0 - ref_fg)

    # Foreground matching: if reference also has foreground (e.g. person/subject), match FG->FG;
    # otherwise blend gentle global tone onto foreground so portraits stay natural.
    if len(ref_cls) > 0 and (ref_fg > 0.35).mean() > 0.04:
        fg_matched_lab = _match_region_oklab(src_lab, ref_lab, src_fg, ref_fg)
    else:
        global_lab = _match_region_oklab(
            src_lab, ref_lab, np.ones_like(src_fg), np.ones_like(ref_fg)
        )
        # Keep 35% of canonical foreground neutrality so subjects don't pick up extreme sky/bg cast
        fg_matched_lab = 0.65 * global_lab + 0.35 * src_lab

    # Feather foreground mask with guided filter aligned to source edges
    fg_refined = _guided_filter_color(
        src_img.mean(axis=-1), src_fg, radius=14, eps=1e-3
    )[..., None]

    blended_lab = fg_matched_lab * fg_refined + bg_matched_lab * (1.0 - fg_refined)
    blended_lab[..., 0] = np.clip(blended_lab[..., 0], 0.0, 1.0)
    return oklab_to_srgb(blended_lab, soft_gamut_clip=True)


# ---------------------------------------------------------------------------
# 4. Differentiable Lift/Gamma/Gain + Color Matrix Neural Grading
# ---------------------------------------------------------------------------

class _FilmGradingNet(nn.Module):
    """Differentiable cinema color-grading pipeline: 3x3 color matrix + Lift/Gamma/Gain + S-curve."""

    def __init__(self) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.eye(3))
        self.lift = nn.Parameter(torch.zeros(3))   # shadow tint
        self.gamma = nn.Parameter(torch.zeros(3))  # midtone power
        self.gain = nn.Parameter(torch.ones(3))    # highlight gain
        self.contrast = nn.Parameter(torch.tensor(0.0))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # rgb: (..., 3) in [0, 1]
        x = rgb @ self.matrix.T
        x = x * self.gain.clamp(0.4, 2.0) + self.lift.clamp(-0.35, 0.35)
        x = x.clamp(1e-4, 1.0)
        g = torch.exp(self.gamma.clamp(-0.8, 0.8))
        x = x.pow(g)
        # Subtle S-curve contrast
        c = self.contrast.clamp(-0.6, 0.6)
        x = x + c * x * (1.0 - x) * (x - 0.5)
        return x.clamp(0.0, 1.0)


def fit_zone_neural_lut(
    src_fit: np.ndarray,
    ref_fit: np.ndarray,
    cfg: MatchConfig,
) -> np.ndarray:
    """Optimize a differentiable cinema Lift/Gamma/Gain + 3x3 matrix against VGG19 + 3-zone Oklab loss."""
    device = get_torch_device()
    vgg = _get_vgg19(device)

    src_t = _np_to_tensor(src_fit, device, max_side=224)
    ref_t = _np_to_tensor(ref_fit, device, max_side=224)
    _, _, h, w = src_t.shape

    with torch.no_grad():
        ref_feats = vgg(ref_t)
        ref_stats = []
        for fr in ref_feats:
            b, c, fh, fw = fr.shape
            flat = fr.contiguous().reshape(b, c, -1)
            rm = flat.mean(dim=-1)
            rs = flat.std(dim=-1) + 1e-5
            rg = (flat @ flat.transpose(1, 2)) / (c * fh * fw)
            ref_stats.append((rm, rs, rg))
        ref_lab = _rgb_to_oklab_torch(ref_t)

    torch.manual_seed(cfg.seed)
    model = _FilmGradingNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3.5e-2)
    src_pixels = src_t.permute(0, 2, 3, 1).contiguous().reshape(-1, 3)

    steps = max(35, min(65, cfg.iterations * 2))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out_t = model(src_pixels).reshape(1, h, w, 3).permute(0, 3, 1, 2).contiguous()
        l_style = _vgg_style_loss(vgg(out_t), ref_stats)
        l_zone = _zone_moment_loss(_rgb_to_oklab_torch(out_t), ref_lab)
        l_reg = 0.05 * (model.matrix - torch.eye(3, device=device)).pow(2).sum()
        loss = 0.4 * l_style + 2.0 * l_zone + l_reg
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        id_lut = create_identity_lut(cfg.lut_size)
        grid_t = torch.from_numpy(id_lut.reshape(-1, 3)).to(device)
        lut_out = model(grid_t).reshape(cfg.lut_size, cfg.lut_size, cfg.lut_size, 3)
        return lut_out.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Face/Skin vs Background Dual-Zone Segmentation & Independent Color Grading
# ---------------------------------------------------------------------------

_FACE_CASCADE_DL: cv2.CascadeClassifier | None = None
_MP_SEGMENTER: Any = None
_MP_INIT_TRIED: bool = False


def _get_mediapipe_segmenter() -> Any:
    """Lazy-load MediaPipe Multiclass Selfie Segmenter (offline models/selfie_multiclass_256x256.tflite)."""
    global _MP_SEGMENTER, _MP_INIT_TRIED
    with _MODEL_LOCK:
        if _MP_INIT_TRIED:
            return _MP_SEGMENTER
        _MP_INIT_TRIED = True
        try:
            model_path = _bundled_model_path("selfie_multiclass_256x256.tflite")
            if model_path is None:
                return None
            import mediapipe as mp
            if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
                from mediapipe.tasks.python.core import mediapipe_c_bindings

                _mp_c_dir = Path(sys._MEIPASS) / "mediapipe" / "tasks" / "c"
                if _mp_c_dir.exists():
                    mediapipe_c_bindings._resolve_library_path = (
                        lambda lib_filename, _d=_mp_c_dir: str(_d / lib_filename)
                    )
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_options = mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes())
            options = vision.ImageSegmenterOptions(
                base_options=base_options,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            _MP_SEGMENTER = vision.ImageSegmenter.create_from_options(options)
        except Exception as exc:
            print(f"[MediaPipe] fallback to DeepLabV3: {exc}", flush=True)
            _MP_SEGMENTER = None
        return _MP_SEGMENTER


def _get_face_cascade_dl() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE_DL
    if _FACE_CASCADE_DL is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(cascade_path)
        _FACE_CASCADE_DL = clf if not clf.empty() else None
    return _FACE_CASCADE_DL


def _segment_person_mask(img_srgb: np.ndarray, device: torch.device) -> tuple[np.ndarray, bool]:
    """Use pretrained DeepLabV3-MobileNetV3 to extract the person (class 15) probability mask."""
    model = _get_deeplab(device)
    t = _np_to_tensor(img_srgb, device, max_side=384)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)

    with torch.no_grad():
        logits = model((t - mean) / std)["out"]  # (1, 21, H, W), class 15 = person
        probs = F.softmax(logits, dim=1)
        person_prob = probs[:, 15:16].clamp(0.0, 1.0)
        p_up = F.interpolate(person_prob, size=img_srgb.shape[:2], mode="bilinear", align_corners=False)
        p_np = p_up.squeeze().cpu().numpy().astype(np.float32)

    has_person = bool((p_np > 0.35).mean() > 0.01)
    return p_np, has_person


def extract_face_skin_mask(
    img_srgb: np.ndarray,
    mask_mode: str = "face_skin",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a high-accuracy edge-aligned [0, 1] portrait mask.

    Args:
        img_srgb: float32 RGB image in [0, 1].
        mask_mode:
            - "face_skin": Face skin + neck/arm body skin (MediaPipe classes 2 & 3)
            - "person"   : Full person subject (hair + face + skin + clothes, 1 - class 0)

    Uses Google MediaPipe Multiclass Selfie Segmenter (16MB offline TFLite) as primary engine
    with edge-preserving guided filter refinement; falls back to DeepLabV3 + YCrCb/Oklch if unavailable.
    """
    h, w = img_srgb.shape[:2]
    rgb_u8 = np.clip(np.round(img_srgb * 255.0), 0, 255).astype(np.uint8)

    # 1. Primary Engine: MediaPipe Multiclass Selfie Segmenter (pixel-accurate, lighting-invariant)
    seg = _get_mediapipe_segmenter()
    if seg is not None:
        try:
            import mediapipe as mp

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
            result = seg.segment(mp_img)
            masks = result.confidence_masks
            if masks and len(masks) >= 5:
                bg_p = np.squeeze(masks[0].numpy_view()).astype(np.float32)
                body_skin_p = np.squeeze(masks[2].numpy_view()).astype(np.float32)
                face_skin_p = np.squeeze(masks[3].numpy_view()).astype(np.float32)

                person_p = np.clip(1.0 - bg_p, 0.0, 1.0)
                has_person = bool((person_p > 0.35).mean() > 0.008)

                if mask_mode == "person":
                    raw_mask = person_p
                else:
                    # Combine face-skin + body-skin (neck/arms), boost clean confidence
                    raw_mask = np.clip((face_skin_p + body_skin_p) * 1.15, 0.0, 1.0)

                if raw_mask.shape[:2] != (h, w):
                    raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)

                # Edge-preserving guided filter snaps mask tightly to hair/jawline/collar edges
                radius = max(5, min(14, min(h, w) // 64))
                refined = _guided_filter_color(img_srgb.mean(axis=-1), raw_mask, radius=radius, eps=1.5e-3)
                refined = np.clip(refined, 0.0, 1.0).astype(np.float32)

                return refined, {
                    "engine": "MediaPipe",
                    "mode": mask_mode,
                    "has_person": has_person,
                    "face_count": 1 if (face_skin_p > 0.4).mean() > 0.002 else 0,
                    "coverage": round(float((refined > 0.25).mean()), 4),
                }
        except Exception:
            pass

    # 2. Fallback Engine: DeepLabV3 + YCrCb/Oklch
    from color_space import estimate_skin_mask_oklab, srgb_to_oklab

    device = get_torch_device()
    person_mask, has_person = _segment_person_mask(img_srgb, device)
    if mask_mode == "person" and has_person:
        radius = max(6, min(18, min(h, w) // 48))
        refined = _guided_filter_color(img_srgb.mean(axis=-1), person_mask, radius=radius, eps=2e-3)
        refined = np.clip(refined, 0.0, 1.0).astype(np.float32)
        return refined, {
            "engine": "DeepLabV3",
            "mode": mask_mode,
            "has_person": True,
            "face_count": 0,
            "coverage": round(float((refined > 0.25).mean()), 4),
        }

    lab = srgb_to_oklab(img_srgb)
    skin_prob = estimate_skin_mask_oklab(lab)
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y_ch, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    # Soft Gaussian windows for Cr (~145, handles pale skin down to 132) and Cb (~116)
    w_cr = np.exp(-0.5 * ((cr - 144.0) / 14.0) ** 2)
    w_cb = np.exp(-0.5 * ((cb - 115.0) / 13.0) ** 2)
    w_y = np.clip((y_ch - 35.0) / 45.0, 0.0, 1.0)
    # Exclude pure white/gray clothes (Cr very close to 128 AND Cb very close to 128)
    skin_chroma = np.sqrt((cr - 128.0) ** 2 + (cb - 128.0) ** 2)
    w_not_gray = np.clip((skin_chroma - 4.0) / 6.0, 0.0, 1.0)
    ycrcb_skin = (w_cr * w_cb * w_y * w_not_gray).astype(np.float32)

    combined_skin = np.clip(np.maximum(skin_prob * 1.4, ycrcb_skin * 1.35), 0.0, 1.0)

    # OpenCV face box detection (try frontal + slight rotation tolerance via alt2 cascade)
    face_box_mask = np.zeros((h, w), dtype=np.float32)
    face_count = 0
    clf = _get_face_cascade_dl()
    if clf is not None:
        scale = min(1.0, 512.0 / max(h, w))
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        if scale < 1.0:
            gray = cv2.resize(
                gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
            )
        faces = clf.detectMultiScale(gray, scaleFactor=1.10, minNeighbors=3, minSize=(24, 24))
        face_count = len(faces)
        if face_count > 0:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for fx, fy, fw, fh in faces:
                cx = (fx + fw * 0.5) / scale
                cy = (fy + fh * 0.5) / scale
                rx = max(1.0, (fw * 0.58) / scale)
                ry = max(1.0, (fh * 0.68) / scale)
                dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
                ell = np.exp(-0.5 * np.maximum(0.0, dist2 - 0.30) * 3.5)
                face_box_mask = np.maximum(face_box_mask, ell.astype(np.float32))

    # Constrain skin mask strictly to detected person region so background walls/wood are untouched
    if has_person:
        k = max(5, int(min(h, w) * 0.015) | 1)
        person_soft = cv2.dilate(person_mask, np.ones((k, k), np.uint8))
        person_soft = cv2.GaussianBlur(person_soft, (k * 2 + 1, k * 2 + 1), 0)
        raw_mask = np.maximum(face_box_mask * 0.95, combined_skin * person_soft)
        # Boost strong skin pixels smoothly toward 1.0 for clean full-range control
        raw_mask = np.clip(raw_mask * 1.35, 0.0, 1.0)
    elif face_count > 0:
        raw_mask = np.maximum(face_box_mask * 0.95, combined_skin * 0.55)
    else:
        raw_mask = combined_skin * 0.65

    raw_mask = np.clip(raw_mask, 0.0, 1.0).astype(np.float32)
    radius = max(6, min(18, min(h, w) // 48))
    refined = _guided_filter_color(img_srgb.mean(axis=-1), raw_mask, radius=radius, eps=2e-3)
    refined = np.clip(refined, 0.0, 1.0).astype(np.float32)

    meta = {
        "has_person": has_person,
        "face_count": face_count,
        "coverage": round(float((refined > 0.25).mean()), 4),
    }
    return refined, meta


def _idt_oklab_points(
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
    query_img_lab: np.ndarray,
    iterations: int = 18,
    seed: int = 42,
) -> np.ndarray:
    """Run Oklab Sliced Optimal Transport (IDT) learned on (src_pts -> ref_pts) and apply to query_img_lab."""
    from lut_engine import _match_1d_quantile, _random_orthogonal_matrix

    rng = np.random.default_rng(seed)
    max_n = 12000
    S = src_pts[rng.choice(len(src_pts), max_n, replace=False)] if len(src_pts) > max_n else src_pts.copy()
    T = ref_pts[rng.choice(len(ref_pts), max_n, replace=False)] if len(ref_pts) > max_n else ref_pts.copy()

    # Build a 17^3 Oklab LUT for fast, smooth application to full image
    id_srgb = create_identity_lut(17)
    from color_space import srgb_to_oklab

    G0 = srgb_to_oklab(id_srgb).reshape(-1, 3)
    G = G0.copy()
    relax = 0.65

    for it in range(iterations):
        rot = np.eye(3, dtype=np.float32) if it == 0 else _random_orthogonal_matrix(rng)
        S_r = S @ rot
        T_r = T @ rot
        G_r = G @ rot
        for d in range(3):
            sm = _match_1d_quantile(S_r[:, d], T_r[:, d], S_r[:, d], 192)
            gm = _match_1d_quantile(S_r[:, d], T_r[:, d], G_r[:, d], 192)
            S_r[:, d] += relax * (sm - S_r[:, d])
            G_r[:, d] += relax * (gm - G_r[:, d])
        S = S_r @ rot.T
        G = G_r @ rot.T

    from color_space import oklab_to_srgb
    from lut_engine import _smooth_lut_3d, apply_lut_trilinear

    delta_3d = _smooth_lut_3d((G - G0).reshape(17, 17, 17, 3), passes=1)
    G_final = G0.reshape(17, 17, 17, 3) + delta_3d
    G_final[..., 0] = np.clip(G_final[..., 0], 0.0, 1.0)
    lut_srgb = np.clip(oklab_to_srgb(G_final, soft_gamut_clip=True), 0.0, 1.0)

    src_srgb = oklab_to_srgb(query_img_lab, soft_gamut_clip=False)
    return apply_lut_trilinear(src_srgb, lut_srgb, strength=1.0)


def run_face_bg_split_transfer(
    src_img: np.ndarray,
    ref_fit: np.ndarray,
    src_face_mask: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dual-zone independent color grading: Face->Face and Background->Background.

    Returns:
        (blended_srgb, face_branch_srgb, bg_branch_srgb)
    """
    from color_space import oklab_to_srgb, srgb_to_oklab

    if src_face_mask is None:
        src_face_mask, _ = extract_face_skin_mask(src_img)
    ref_face_mask, ref_meta = extract_face_skin_mask(ref_fit)

    src_lab = srgb_to_oklab(src_img)
    ref_lab = srgb_to_oklab(ref_fit)

    # 1. Background branch: learn strictly from valid non-extreme background pixels
    from color_space import valid_non_extreme_mask

    src_valid = valid_non_extreme_mask(src_img)
    ref_valid = valid_non_extreme_mask(ref_fit)
    src_bg_pts = src_lab[(src_face_mask < 0.25) & src_valid]
    ref_bg_pts = ref_lab[(ref_face_mask < 0.25) & ref_valid]
    if len(src_bg_pts) < 128:
        src_bg_pts = src_lab[src_valid] if src_valid.sum() >= 128 else src_lab.reshape(-1, 3)
    if len(ref_bg_pts) < 128:
        ref_bg_pts = ref_lab[ref_valid] if ref_valid.sum() >= 128 else ref_lab.reshape(-1, 3)

    bg_branch = _idt_oklab_points(src_bg_pts, ref_bg_pts, src_lab, iterations=18, seed=seed)

    # 2. Face/Skin branch: if reference has a person/face, match source face -> reference face;
    #    otherwise gently harmonize skin lightness & warm ambient tint without color cast.
    src_face_pts = src_lab[src_face_mask > 0.30]
    ref_face_pts = ref_lab[ref_face_mask > 0.30]
    if len(src_face_pts) >= 64 and len(ref_face_pts) >= 64 and (ref_meta["has_person"] or ref_meta["face_count"] > 0):
        # Smooth affine Oklab matching on face/skin keeps skin texture clean & natural
        s_mu = src_face_pts.mean(axis=0)
        s_std = src_face_pts.std(axis=0) + 1e-4
        r_mu = ref_face_pts.mean(axis=0)
        r_std = ref_face_pts.std(axis=0) + 1e-4
        ratio = np.clip(r_std / s_std, 0.55, 1.65)
        # Keep skin chroma shifts gentle so faces never look artificial
        face_lab = src_lab.copy()
        face_lab[..., 0] = np.clip((src_lab[..., 0] - s_mu[0]) * ratio[0] + r_mu[0], 0.0, 1.0)
        face_lab[..., 1] = (src_lab[..., 1] - s_mu[1]) * (0.65 * ratio[1] + 0.35) + (0.75 * r_mu[1] + 0.25 * s_mu[1])
        face_lab[..., 2] = (src_lab[..., 2] - s_mu[2]) * (0.65 * ratio[2] + 0.35) + (0.75 * r_mu[2] + 0.25 * s_mu[2])
        face_branch = oklab_to_srgb(face_lab, soft_gamut_clip=True)
    else:
        # Reference has no person: preserve natural skin with gentle 25% ambient color harmony
        face_branch = np.clip(src_img * 0.75 + bg_branch * 0.25, 0.0, 1.0).astype(np.float32)

    m = src_face_mask[..., None]
    blended = np.clip(face_branch * m + bg_branch * (1.0 - m), 0.0, 1.0).astype(np.float32)
    return blended, face_branch, bg_branch

