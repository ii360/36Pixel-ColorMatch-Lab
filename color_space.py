"""Perceptually uniform color space conversions (sRGB <-> Linear RGB <-> Oklab)
and soft skin-tone mask estimation.
"""

from __future__ import annotations
import numpy as np


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear RGB."""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB values to sRGB in [0, 1]."""
    x = np.clip(linear, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def linear_to_oklab(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB (..., 3) to Oklab (..., 3)."""
    r = linear[..., 0]
    g = linear[..., 1]
    b = linear[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_

    return np.stack([L, a, b_], axis=-1).astype(np.float32)


def oklab_to_linear(oklab: np.ndarray) -> np.ndarray:
    """Convert Oklab (..., 3) to linear RGB (..., 3)."""
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return np.stack([r, g, b_], axis=-1).astype(np.float32)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] directly to Oklab."""
    return linear_to_oklab(srgb_to_linear(srgb))


def oklab_to_srgb(oklab: np.ndarray, soft_gamut_clip: bool = True) -> np.ndarray:
    """Convert Oklab to sRGB in [0, 1].

    When `soft_gamut_clip` is True, out-of-gamut colors are gently pulled back
    toward the neutral gray axis at the same lightness before final clamping,
    preventing harsh hue shifts in bright highlights.
    """
    lin = oklab_to_linear(oklab)
    if soft_gamut_clip:
        out_of_gamut = (lin < 0.0).any(axis=-1) | (lin > 1.0).any(axis=-1)
        if np.any(out_of_gamut):
            lab_adj = oklab.copy()
            # Binary-like 4-step chroma pullback for out-of-gamut pixels only
            mask = out_of_gamut
            scale = np.ones(oklab.shape[:-1], dtype=np.float32)
            for factor in (0.75, 0.55, 0.35, 0.15):
                if not np.any(mask):
                    break
                scale[mask] = factor
                lab_adj[..., 1] = oklab[..., 1] * scale
                lab_adj[..., 2] = oklab[..., 2] * scale
                lin_try = oklab_to_linear(lab_adj)
                still_out = (lin_try < 0.0).any(axis=-1) | (lin_try > 1.0).any(axis=-1)
                lin = np.where(mask[..., None], lin_try, lin)
                mask = mask & still_out
    return linear_to_srgb(lin)


def estimate_skin_mask_oklab(oklab: np.ndarray) -> np.ndarray:
    """Return a smooth [0, 1] skin-tone probability weight from Oklab pixels.

    Human skin tones cluster tightly in Oklab cylindrical coordinates (Oklch):
    - Lightness L in [0.32, 0.90]
    - Chroma C in [0.025, 0.16]
    - Hue angle around 48 deg (warm peach/amber, roughly 20 deg to 75 deg)
    """
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    chroma = np.sqrt(a * a + b * b)
    hue_deg = np.degrees(np.arctan2(b, a))

    # Circular distance from center skin hue (~48 deg)
    hue_diff = ((hue_deg - 48.0 + 180.0) % 360.0) - 180.0
    w_hue = np.exp(-0.5 * (hue_diff / 18.0) ** 2)

    # Smooth chroma window
    w_chroma = np.exp(-0.5 * ((chroma - 0.085) / 0.055) ** 2)
    w_chroma = np.where(chroma < 0.015, 0.0, w_chroma)

    # Smooth lightness window
    w_light = np.exp(-0.5 * ((L - 0.62) / 0.24) ** 2)

    return np.clip(w_hue * w_chroma * w_light, 0.0, 1.0).astype(np.float32)


def crop_solid_borders(
    img_srgb: np.ndarray,
    black_thr: float = 0.035,
    white_thr: float = 0.965,
    max_crop_frac: float = 0.30,
) -> np.ndarray:
    """Detect and crop pure black/white letterbox or photo-frame borders before color fitting.

    Returns a view/sub-array of the inner valid content so black/white borders never pollute
    color distribution statistics. Falls back to the original image if crop would be too aggressive.
    """
    h, w = img_srgb.shape[:2]
    if h < 16 or w < 16:
        return img_srgb

    is_black = img_srgb.max(axis=-1) <= black_thr
    is_white = img_srgb.min(axis=-1) >= white_thr
    is_extreme = is_black | is_white

    row_extreme_ratio = is_extreme.mean(axis=1)
    col_extreme_ratio = is_extreme.mean(axis=0)

    max_h_crop = int(h * max_crop_frac)
    max_w_crop = int(w * max_crop_frac)

    top = 0
    while top < max_h_crop and row_extreme_ratio[top] >= 0.92:
        top += 1
    bottom = h
    while (h - bottom) < max_h_crop and bottom > top + 16 and row_extreme_ratio[bottom - 1] >= 0.92:
        bottom -= 1

    left = 0
    while left < max_w_crop and col_extreme_ratio[left] >= 0.92:
        left += 1
    right = w
    while (w - right) < max_w_crop and right > left + 16 and col_extreme_ratio[right - 1] >= 0.92:
        right -= 1

    if top > 0 or bottom < h or left > 0 or right < w:
        cropped = img_srgb[top:bottom, left:right]
        if cropped.shape[0] >= 16 and cropped.shape[1] >= 16:
            return cropped
    return img_srgb


def valid_non_extreme_mask(
    img_srgb: np.ndarray,
    black_thr: float = 0.025,
    white_thr: float = 0.975,
) -> np.ndarray:
    """Boolean mask of pixels that are neither crushed dead-black nor clipped dead-white."""
    return (img_srgb.max(axis=-1) > black_thr) & (img_srgb.min(axis=-1) < white_thr)


def preserve_black_white_extremes(
    src_srgb: np.ndarray,
    graded_srgb: np.ndarray,
    black_thr: float = 0.03,
    white_thr: float = 0.97,
) -> np.ndarray:
    """Smoothly preserve dead-black and dead-white regions (such as black/white borders) from src."""
    max_c = src_srgb.max(axis=-1)
    min_c = src_srgb.min(axis=-1)

    # Smoothstep weights: 1.0 at pure 0.0 / 1.0, smoothly falling to 0.0 at threshold
    t_b = np.clip((black_thr - max_c) / max(black_thr, 1e-5), 0.0, 1.0)
    w_black = t_b * t_b * (3.0 - 2.0 * t_b)

    t_w = np.clip((min_c - white_thr) / max(1.0 - white_thr, 1e-5), 0.0, 1.0)
    w_white = t_w * t_w * (3.0 - 2.0 * t_w)

    w = np.maximum(w_black, w_white)[..., None].astype(np.float32)
    return np.clip(src_srgb * w + graded_srgb * (1.0 - w), 0.0, 1.0).astype(np.float32)
