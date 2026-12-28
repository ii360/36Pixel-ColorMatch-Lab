"""Core 3D LUT Color Matching Engine.

Uses Iterative Distribution Transfer (Sliced Optimal Transport) in Oklab space
to learn a smooth, globally consistent 33x33x33 3D LUT from a source image and
a reference image, then renders full-resolution photos via trilinear interpolation.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from color_space import (
    crop_solid_borders,
    estimate_skin_mask_oklab,
    oklab_to_srgb,
    srgb_to_oklab,
    valid_non_extreme_mask,
)


@dataclass
class MatchConfig:
    """Parameters controlling 3D LUT generation and application."""

    lut_size: int = 33
    iterations: int = 25
    relaxation: float = 0.65
    num_quantiles: int = 256
    sample_pixels: int = 16384
    luma_strength: float = 0.85
    chroma_strength: float = 1.0
    skin_protect: float = 0.0
    smooth_passes: int = 1
    seed: int = 42


def create_identity_lut(size: int = 33) -> np.ndarray:
    """Create an identity 3D LUT of shape (size, size, size, 3) indexed [r, g, b]."""
    lin = np.linspace(0.0, 1.0, size, dtype=np.float32)
    r, g, b = np.meshgrid(lin, lin, lin, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def _random_orthogonal_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a random 3x3 orthogonal rotation matrix."""
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    # Ensure consistent sign so Q is uniformly distributed on O(3)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return (q * diag_sign).astype(np.float32)


def _match_1d_quantile(
    src_1d: np.ndarray,
    ref_1d: np.ndarray,
    query_1d: np.ndarray,
    num_quantiles: int = 256,
) -> np.ndarray:
    """Smooth 1D quantile transfer with slope-1 boundary extrapolation."""
    probs = np.linspace(0.0, 1.0, num_quantiles, dtype=np.float32)
    qs = np.quantile(src_1d, probs)
    qt = np.quantile(ref_1d, probs)

    if qs[-1] - qs[0] < 1e-6:
        shift = float(np.median(ref_1d) - np.median(src_1d))
        return query_1d + shift

    mapped = np.interp(query_1d, qs, qt).astype(np.float32)

    below = query_1d < qs[0]
    if np.any(below):
        mapped[below] = query_1d[below] + (qt[0] - qs[0])

    above = query_1d > qs[-1]
    if np.any(above):
        mapped[above] = query_1d[above] + (qt[-1] - qs[-1])

    return mapped


def _smooth_lut_3d(delta: np.ndarray, passes: int = 1) -> np.ndarray:
    """Separable [0.25, 0.5, 0.25] 3D smoothing on LUT deltas to eliminate banding."""
    out = delta.copy()
    for _ in range(passes):
        for axis in (0, 1, 2):
            pad_width = [(0, 0)] * out.ndim
            pad_width[axis] = (1, 1)
            padded = np.pad(out, pad_width, mode="edge")
            sl_prev = [slice(None)] * out.ndim
            sl_curr = [slice(None)] * out.ndim
            sl_next = [slice(None)] * out.ndim
            sl_prev[axis] = slice(0, -2)
            sl_curr[axis] = slice(1, -1)
            sl_next[axis] = slice(2, None)
            out = (
                0.25 * padded[tuple(sl_prev)]
                + 0.50 * padded[tuple(sl_curr)]
                + 0.25 * padded[tuple(sl_next)]
            )
    return out


def _subsample_pixels(
    img_srgb: np.ndarray,
    max_pixels: int,
    rng: np.random.Generator,
    skip_extremes: bool = True,
) -> np.ndarray:
    """Flatten an image (H, W, 3) to (N, 3), optionally skipping dead-black/dead-white borders, and subsample."""
    if skip_extremes:
        cropped = crop_solid_borders(img_srgb)
        mask = valid_non_extreme_mask(cropped)
        valid_pts = cropped[mask]
        flat = valid_pts if valid_pts.shape[0] >= 128 else cropped.reshape(-1, 3)
    else:
        flat = img_srgb.reshape(-1, 3)
    if flat.shape[0] <= max_pixels:
        return flat
    idx = rng.choice(flat.shape[0], size=max_pixels, replace=False)
    return flat[idx]


def generate_color_match_lut(
    source_srgb: np.ndarray,
    reference_srgb: np.ndarray,
    config: MatchConfig | None = None,
) -> np.ndarray:
    """Estimate a 3D LUT (size, size, size, 3) in sRGB [0, 1] matching source to reference.

    Args:
        source_srgb: Source image float32 array in [0, 1], shape (H, W, 3).
        reference_srgb: Reference image float32 array in [0, 1], shape (H, W, 3).
        config: Optional MatchConfig.

    Returns:
        3D LUT float32 array in [0, 1], shape (lut_size, lut_size, lut_size, 3),
        indexed as lut[r, g, b].
    """
    cfg = config or MatchConfig()
    rng = np.random.default_rng(cfg.seed)

    # 1. Subsample source & reference pixels and move to Oklab
    src_sample = _subsample_pixels(source_srgb, cfg.sample_pixels, rng)
    ref_sample = _subsample_pixels(reference_srgb, cfg.sample_pixels, rng)

    S = srgb_to_oklab(src_sample)
    T = srgb_to_oklab(ref_sample)

    # 2. Build 3D identity LUT and convert to Oklab
    id_lut_srgb = create_identity_lut(cfg.lut_size)
    G0 = srgb_to_oklab(id_lut_srgb).reshape(-1, 3)
    G = G0.copy()

    # 3. Iterative Distribution Transfer (Sliced Optimal Transport)
    # First iteration uses the canonical Oklab axes (L, a, b) directly for fast alignment.
    for it in range(cfg.iterations):
        rot = np.eye(3, dtype=np.float32) if it == 0 else _random_orthogonal_matrix(rng)
        S_rot = S @ rot
        T_rot = T @ rot
        G_rot = G @ rot

        for d in range(3):
            s_mapped = _match_1d_quantile(
                S_rot[:, d], T_rot[:, d], S_rot[:, d], cfg.num_quantiles
            )
            g_mapped = _match_1d_quantile(
                S_rot[:, d], T_rot[:, d], G_rot[:, d], cfg.num_quantiles
            )
            S_rot[:, d] = S_rot[:, d] + cfg.relaxation * (s_mapped - S_rot[:, d])
            G_rot[:, d] = G_rot[:, d] + cfg.relaxation * (g_mapped - G_rot[:, d])

        S = S_rot @ rot.T
        G = G_rot @ rot.T

    # 4. Decouple Luminance & Chroma strength in Oklab
    delta = G - G0
    delta[:, 0] *= cfg.luma_strength
    delta[:, 1] *= cfg.chroma_strength
    delta[:, 2] *= cfg.chroma_strength

    # 5. Optional skin-tone protection directly inside the 3D LUT
    if cfg.skin_protect > 0.0:
        skin_w = estimate_skin_mask_oklab(G0) * np.clip(cfg.skin_protect, 0.0, 1.0)
        # Preserve original skin chroma more strongly than lightness
        delta[:, 1] *= 1.0 - 0.85 * skin_w
        delta[:, 2] *= 1.0 - 0.85 * skin_w
        delta[:, 0] *= 1.0 - 0.35 * skin_w

    # 6. Smooth 3D LUT delta lattice to guarantee artifact-free gradients
    delta_3d = delta.reshape(cfg.lut_size, cfg.lut_size, cfg.lut_size, 3)
    if cfg.smooth_passes > 0:
        delta_3d = _smooth_lut_3d(delta_3d, passes=cfg.smooth_passes)

    G_final = G0.reshape(cfg.lut_size, cfg.lut_size, cfg.lut_size, 3) + delta_3d
    G_final[..., 0] = np.clip(G_final[..., 0], 0.0, 1.0)

    # 7. Convert back to sRGB with soft gamut clipping
    lut_srgb = oklab_to_srgb(G_final, soft_gamut_clip=True)
    return np.clip(lut_srgb, 0.0, 1.0).astype(np.float32)


def apply_lut_trilinear(
    img_srgb: np.ndarray,
    lut: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply a 3D LUT (N, N, N, 3) to an sRGB image (H, W, 3) in [0, 1]."""
    size = lut.shape[0]
    scale = size - 1

    coords = np.clip(img_srgb, 0.0, 1.0).astype(np.float32, copy=False) * scale
    idx0 = np.floor(coords).astype(np.int32)
    idx0 = np.minimum(idx0, scale - 1)
    idx1 = idx0 + 1
    frac = coords - idx0

    r0, g0, b0 = idx0[..., 0], idx0[..., 1], idx0[..., 2]
    r1, g1, b1 = idx1[..., 0], idx1[..., 1], idx1[..., 2]
    fr, fg, fb = frac[..., 0:1], frac[..., 1:2], frac[..., 2:3]

    c000 = lut[r0, g0, b0]
    c100 = lut[r1, g0, b0]
    c010 = lut[r0, g1, b0]
    c110 = lut[r1, g1, b0]
    c001 = lut[r0, g0, b1]
    c101 = lut[r1, g0, b1]
    c011 = lut[r0, g1, b1]
    c111 = lut[r1, g1, b1]

    c00 = c000 * (1.0 - fr) + c100 * fr
    c10 = c010 * (1.0 - fr) + c110 * fr
    c01 = c001 * (1.0 - fr) + c101 * fr
    c11 = c011 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg

    graded = c0 * (1.0 - fb) + c1 * fb

    if strength < 1.0:
        s = float(np.clip(strength, 0.0, 1.0))
        graded = img_srgb * (1.0 - s) + graded * s

    return np.clip(graded, 0.0, 1.0).astype(np.float32)


def save_cube_lut(lut: np.ndarray, path: str | Path, title: str = "ColorMatch_3DLUT") -> None:
    """Export a 3D LUT (size, size, size, 3) to standard Adobe .cube format.

    Adobe .cube ordering: Red varies fastest, then Green, then Blue.
    """
    size = lut.shape[0]
    # lut is [r, g, b, 3] -> transpose to [b, g, r, 3] so flatten varies r fastest
    ordered = lut.transpose(2, 1, 0, 3).reshape(-1, 3)

    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in ordered)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_cube_lut(path: str | Path) -> np.ndarray:
    """Load a standard Adobe .cube 3D LUT back into shape (size, size, size, 3)."""
    size = None
    values: list[list[float]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if line[0].isalpha():
            continue
        parts = line.split()
        if len(parts) == 3:
            values.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE in {path}")
    arr = np.asarray(values, dtype=np.float32).reshape(size, size, size, 3)
    # Stored as [b, g, r, 3] -> transpose back to [r, g, b, 3]
    return arr.transpose(2, 1, 0, 3).copy()
