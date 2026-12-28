"""Unified multi-algorithm reference-based color transfer registry.

Integrates real open-source libraries and classic literature algorithms:
  1. Built-in: Oklab Sliced OT (IDT)
  2. hahnec/color-matcher: MKL, MVGD, Reinhard, HM, HM-MKL-HM, HM-MVGD-HM
  3. PythonOT/POT: EMDTransport, SinkhornTransport, LinearTransport
  4. hpotechius/ColorTransferLib classics: Xiao & Xiao 2006, Pitie 2007 (RGB IDT)

All algorithms share unified Oklab luma/chroma decoupling, enhanced face + Oklch
skin-tone protection, and standard Adobe .cube 3D LUT export.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from color_matcher import ColorMatcher
import ot
import ot.da
from scipy.spatial import cKDTree

from color_space import (
    crop_solid_borders,
    estimate_skin_mask_oklab,
    oklab_to_srgb,
    preserve_black_white_extremes,
    srgb_to_oklab,
    valid_non_extreme_mask,
)
from lut_engine import (
    MatchConfig,
    _match_1d_quantile,
    _random_orthogonal_matrix,
    _smooth_lut_3d,
    _subsample_pixels,
    apply_lut_trilinear,
    create_identity_lut,
    generate_color_match_lut,
)

try:
    from dl_algorithms import (
        extract_face_skin_mask,
        fit_nilut_3d,
        fit_zone_neural_lut,
        get_device_label,
        run_face_bg_split_transfer,
        run_semantic_canonical_transfer,
        run_vgg19_semantic_transfer,
    )
    HAS_TORCH_DL = True
except Exception:
    HAS_TORCH_DL = False

    def get_device_label() -> str:
        return "CPU (No PyTorch)"

    def extract_face_skin_mask(img_srgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        return compute_face_skin_mask(img_srgb), {"has_person": False, "face_count": 0, "coverage": 0.0}


@dataclass(frozen=True)
class AlgorithmInfo:
    id: str
    name: str
    group: str
    source_repo: str
    source_url: str
    description: str
    native_lut: bool = False
    is_dl: bool = False


ALGORITHMS: list[AlgorithmInfo] = [
    AlgorithmInfo(
        id="dl_nilut",
        name="NILUT 神经隐式 3D LUT (推荐)",
        group="深度学习 / 神经 LUT (PyTorch MPS)",
        source_repo="mv-lab/nilut 路线",
        source_url="https://github.com/mv-lab/nilut",
        description="在 GPU/MPS 上实时训练微型神经隐式 LUT，联合优化深度感知风格损失与高光/中灰/阴影三区分布，原生导出无伪影 .cube。",
        native_lut=True,
        is_dl=True,
    ),
    AlgorithmInfo(
        id="dl_face_bg_split",
        name="人脸/背景双区独立仿色 (人像推荐)",
        group="深度学习 / 神经 LUT (PyTorch MPS)",
        source_repo="Face + BG Dual-Zone",
        source_url="https://github.com/rodrigorcz/skin-color-correction",
        description="自动识别人脸/肤色与背景区域：原图人脸单独学习参考图肤色，原图背景单独学习参考图环境色调，脸部与背景互不串色。",
        is_dl=True,
    ),
    AlgorithmInfo(
        id="dl_neural_ct",
        name="深度语义对应局部仿色",
        group="深度学习 / 神经 LUT (PyTorch MPS)",
        source_repo="Neural-Color-Transfer 路线",
        source_url="https://github.com/hmmlillian/Neural-Color-Transfer",
        description="提取预训练深度网络多尺度语义特征，自动实现天空对天空、植被对植被、主体对主体的局部色彩匹配，并用引导滤波保持照片锐度。",
        is_dl=True,
    ),
    AlgorithmInfo(
        id="dl_semantic_canon",
        name="DeepLabV3 语义分割 + 中性域仿色",
        group="深度学习 / 神经 LUT (PyTorch MPS)",
        source_repo="CanonCGT + DeepLabV3",
        source_url="https://github.com/Jinwon-Ko/CanonCGT",
        description="先将原图归一化至中性白平衡底片（消除自带滤镜），再用 DeepLabV3 分割前景主体与背景环境分别独立仿色，人像更自然。",
        is_dl=True,
    ),
    AlgorithmInfo(
        id="dl_zone_neural",
        name="神经三区影调 (Lift/Gamma/Gain)",
        group="深度学习 / 神经 LUT (PyTorch MPS)",
        source_repo="Neural Film Grading",
        source_url="https://github.com/HuiZeng/Image-Adaptive-3DLUT",
        description="可微分电影级三色轮（阴影/中灰/高光）+ 3×3 色彩矩阵 + S 曲线，结合感知风格损失联合优化，风格还原度强且极其干净。",
        native_lut=True,
        is_dl=True,
    ),
    AlgorithmInfo(
        id="oklab_idt",
        name="Oklab Sliced OT (IDT)",
        group="内置原型",
        source_repo="Built-in Prototype",
        source_url="",
        description="在感知均匀的 Oklab 空间执行切片最优传输，原生生成平滑 3D LUT。",
        native_lut=True,
    ),
    AlgorithmInfo(
        id="cm_mkl",
        name="MKL (Monge-Kantorovich)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="线性最优传输（Monge-Kantorovich Linearization），速度极快、色彩自然。",
    ),
    AlgorithmInfo(
        id="cm_mvgd",
        name="MVGD (多元高斯分布)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="基于多元高斯分布对齐 RGB 均值与协方差，适合电影感影调。",
    ),
    AlgorithmInfo(
        id="cm_reinhard",
        name="Reinhard (Lab 统计)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="经典 Reinhard 2001 均值/标准差迁移，过渡柔和、不易产生色带。",
    ),
    AlgorithmInfo(
        id="cm_hm",
        name="HM (直方图匹配)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="逐通道累积分布函数（CDF）精确匹配，风格还原度最强。",
    ),
    AlgorithmInfo(
        id="cm_hm_mkl_hm",
        name="HM-MKL-HM (复合最优传输)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="直方图 + MKL + 直方图三段复合迁移，兼顾色调准确性与分布对齐。",
    ),
    AlgorithmInfo(
        id="cm_hm_mvgd_hm",
        name="HM-MVGD-HM (复合高斯)",
        group="hahnec/color-matcher",
        source_repo="hahnec/color-matcher",
        source_url="https://github.com/hahnec/color-matcher",
        description="直方图 + MVGD + 直方图三段复合迁移，适合高对比度参考图。",
    ),
    AlgorithmInfo(
        id="pot_emd",
        name="POT EMD (精确最优传输)",
        group="PythonOT/POT",
        source_repo="PythonOT/POT",
        source_url="https://github.com/PythonOT/POT",
        description="使用 POT 的 EMDTransport 在采样色点云上求解精确最优传输，过渡细腻。",
        native_lut=True,
    ),
    AlgorithmInfo(
        id="pot_sinkhorn",
        name="POT Sinkhorn (熵正则 OT)",
        group="PythonOT/POT",
        source_repo="PythonOT/POT",
        source_url="https://github.com/PythonOT/POT",
        description="使用 POT 的 SinkhornTransport 熵正则最优传输，比精确 EMD 更平滑抗噪。",
        native_lut=True,
    ),
    AlgorithmInfo(
        id="pot_linear",
        name="POT LinearOT (高斯线性 OT)",
        group="PythonOT/POT",
        source_repo="PythonOT/POT",
        source_url="https://github.com/PythonOT/POT",
        description="使用 POT 的 LinearTransport 闭式高斯最优传输，全局一致、极速无噪点。",
        native_lut=True,
    ),
]

ALGORITHM_MAP: dict[str, AlgorithmInfo] = {a.id: a for a in ALGORITHMS}


def list_algorithms_metadata() -> list[dict[str, Any]]:
    return [
        {
            "id": a.id,
            "name": a.name,
            "group": a.group,
            "source_repo": a.source_repo,
            "source_url": a.source_url,
            "description": a.description,
            "native_lut": a.native_lut,
            "is_dl": a.is_dl,
        }
        for a in ALGORITHMS
        if (not a.is_dl) or HAS_TORCH_DL
    ]


# Lazy-loaded OpenCV Haar cascade for optional face-aware skin protection
_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(cascade_path)
        _FACE_CASCADE = clf if not clf.empty() else None
    return _FACE_CASCADE


def compute_face_skin_mask(img_srgb: np.ndarray) -> np.ndarray:
    """Combine Oklch skin probability with OpenCV face detection for robust portrait protection."""
    lab = srgb_to_oklab(img_srgb)
    skin_w = estimate_skin_mask_oklab(lab)

    clf = _get_face_cascade()
    if clf is None:
        return skin_w

    h, w = img_srgb.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small_gray = cv2.cvtColor(
        np.clip(np.round(img_srgb * 255.0), 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
    if scale < 1.0:
        small_gray = cv2.resize(
            small_gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )

    faces = clf.detectMultiScale(small_gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
    if len(faces) == 0:
        return skin_w

    face_boost = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for fx, fy, fw, fh in faces:
        cx = (fx + fw * 0.5) / scale
        cy = (fy + fh * 0.5) / scale
        rx = max(1.0, (fw * 0.62) / scale)
        ry = max(1.0, (fh * 0.72) / scale)
        dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        ell = np.exp(-0.5 * np.maximum(0.0, dist2 - 0.35) * 3.0)
        face_boost = np.maximum(face_boost, ell.astype(np.float32))

    # Boost skin protection inside detected faces while keeping soft feathering
    return np.clip(np.maximum(skin_w, skin_w * 0.4 + face_boost * 0.85), 0.0, 1.0)


def _apply_oklab_post_controls(
    src_srgb: np.ndarray,
    transferred_srgb: np.ndarray,
    luma_strength: float,
    chroma_strength: float,
    skin_protect: float,
    strength: float,
) -> np.ndarray:
    """Apply unified Oklab luma/chroma decoupling, skin protection, and strength blend."""
    src_lab = srgb_to_oklab(src_srgb)
    out_lab = srgb_to_oklab(transferred_srgb)
    delta = out_lab - src_lab

    delta[..., 0] *= float(np.clip(luma_strength, 0.0, 1.0))
    delta[..., 1] *= float(np.clip(chroma_strength, 0.0, 1.0))
    delta[..., 2] *= float(np.clip(chroma_strength, 0.0, 1.0))

    if skin_protect > 0.0:
        sp = float(np.clip(skin_protect, 0.0, 1.0))
        mask = compute_face_skin_mask(src_srgb) * sp
        delta[..., 1] *= 1.0 - 0.85 * mask
        delta[..., 2] *= 1.0 - 0.85 * mask
        delta[..., 0] *= 1.0 - 0.35 * mask

    final_lab = src_lab + delta
    final_lab[..., 0] = np.clip(final_lab[..., 0], 0.0, 1.0)
    graded = oklab_to_srgb(final_lab, soft_gamut_clip=True)

    s = float(np.clip(strength, 0.0, 1.0))
    if s < 1.0:
        graded = src_srgb * (1.0 - s) + graded * s
    return np.clip(graded, 0.0, 1.0).astype(np.float32)


def _postprocess_lut_oklab(
    lut_srgb: np.ndarray,
    luma_strength: float,
    chroma_strength: float,
    skin_protect: float,
    smooth_passes: int,
) -> np.ndarray:
    """Apply Oklab luma/chroma/skin-protect & 3D smoothing directly onto a 3D LUT."""
    size = lut_srgb.shape[0]
    id_lut = create_identity_lut(size)
    g0 = srgb_to_oklab(id_lut).reshape(-1, 3)
    g1 = srgb_to_oklab(lut_srgb).reshape(-1, 3)
    delta = g1 - g0

    delta[:, 0] *= float(np.clip(luma_strength, 0.0, 1.0))
    delta[:, 1] *= float(np.clip(chroma_strength, 0.0, 1.0))
    delta[:, 2] *= float(np.clip(chroma_strength, 0.0, 1.0))

    if skin_protect > 0.0:
        skin_w = estimate_skin_mask_oklab(g0) * float(np.clip(skin_protect, 0.0, 1.0))
        delta[:, 1] *= 1.0 - 0.85 * skin_w
        delta[:, 2] *= 1.0 - 0.85 * skin_w
        delta[:, 0] *= 1.0 - 0.35 * skin_w

    delta_3d = delta.reshape(size, size, size, 3)
    if smooth_passes > 0:
        delta_3d = _smooth_lut_3d(delta_3d, passes=smooth_passes)

    g_final = g0.reshape(size, size, size, 3) + delta_3d
    g_final[..., 0] = np.clip(g_final[..., 0], 0.0, 1.0)
    return np.clip(oklab_to_srgb(g_final, soft_gamut_clip=True), 0.0, 1.0).astype(np.float32)


def distill_lut_from_pair(
    src_fit: np.ndarray,
    graded_fit: np.ndarray,
    lut_size: int = 33,
    smooth_passes: int = 1,
    seed: int = 42,
) -> np.ndarray:
    """Distill a smooth 3D LUT from any image-to-image color transfer pair via k-NN delta regression."""
    rng = np.random.default_rng(seed)
    src_flat = src_fit.reshape(-1, 3)
    dst_flat = graded_fit.reshape(-1, 3)
    max_pts = 8000
    if src_flat.shape[0] > max_pts:
        idx = rng.choice(src_flat.shape[0], size=max_pts, replace=False)
        src_pts = src_flat[idx]
        dst_pts = dst_flat[idx]
    else:
        src_pts = src_flat
        dst_pts = dst_flat

    deltas = dst_pts - src_pts
    id_lut = create_identity_lut(lut_size)
    grid_pts = id_lut.reshape(-1, 3)

    tree = cKDTree(src_pts)
    k = min(12, len(src_pts))
    dists, nn_idx = tree.query(grid_pts, k=k)
    if k == 1:
        dists = dists[:, None]
        nn_idx = nn_idx[:, None]

    # Inverse-distance Gaussian kernel weights
    sigma = 0.08
    weights = np.exp(-0.5 * (dists / sigma) ** 2) + 1e-6
    weights /= weights.sum(axis=1, keepdims=True)

    grid_delta = np.einsum("nk,nkc->nc", weights, deltas[nn_idx]).astype(np.float32)
    delta_3d = grid_delta.reshape(lut_size, lut_size, lut_size, 3)
    if smooth_passes > 0:
        delta_3d = _smooth_lut_3d(delta_3d, passes=max(1, smooth_passes))

    return np.clip(id_lut + delta_3d, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Individual Algorithm Implementations
# ---------------------------------------------------------------------------

def _run_color_matcher(src: np.ndarray, ref: np.ndarray, method: str) -> np.ndarray:
    cm = ColorMatcher()
    out = cm.transfer(src=src.astype(np.float32), ref=ref.astype(np.float32), method=method)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _fit_pot_lut(
    src_fit: np.ndarray,
    ref_fit: np.ndarray,
    variant: str,
    lut_size: int,
    seed: int = 42,
) -> np.ndarray:
    """Fit a POT Optimal Transport domain-adaptation model and evaluate on the 3D LUT grid."""
    rng = np.random.default_rng(seed)
    n_samples = 450 if variant in ("emd", "sinkhorn") else 4000
    xs = _subsample_pixels(src_fit, n_samples, rng).astype(np.float64)
    xt = _subsample_pixels(ref_fit, n_samples, rng).astype(np.float64)

    if variant == "emd":
        model = ot.da.EMDTransport()
    elif variant == "sinkhorn":
        model = ot.da.SinkhornTransport(reg_e=0.04, max_iter=300)
    elif variant == "linear":
        model = ot.da.LinearTransport(reg=1e-4)
    else:
        raise ValueError(f"Unknown POT variant: {variant}")

    model.fit(Xs=xs, Xt=xt)
    id_lut = create_identity_lut(lut_size)
    grid = id_lut.reshape(-1, 3).astype(np.float64)
    mapped = model.transform(Xs=grid)
    return np.clip(mapped, 0.0, 1.0).reshape(lut_size, lut_size, lut_size, 3).astype(np.float32)


def _fit_xiao06_lut(src_fit: np.ndarray, ref_fit: np.ndarray, lut_size: int) -> np.ndarray:
    """Xiao & Xiao 2006 correlated color transfer via covariance SVD in RGB space."""
    sm = valid_non_extreme_mask(src_fit)
    rm = valid_non_extreme_mask(ref_fit)
    xs = (src_fit[sm] if sm.sum() >= 128 else src_fit.reshape(-1, 3)).astype(np.float64)
    xt = (ref_fit[rm] if rm.sum() >= 128 else ref_fit.reshape(-1, 3)).astype(np.float64)

    mu_s = xs.mean(axis=0)
    mu_t = xt.mean(axis=0)
    cov_s = np.cov(xs, rowvar=False) + np.eye(3) * 1e-6
    cov_t = np.cov(xt, rowvar=False) + np.eye(3) * 1e-6

    u_s, s_s, _ = np.linalg.svd(cov_s)
    u_t, s_t, _ = np.linalg.svd(cov_t)

    # Align principal axes and scale eigenvalues
    inv_sqrt_s = np.diag(1.0 / np.sqrt(np.maximum(s_s, 1e-6)))
    sqrt_t = np.diag(np.sqrt(np.maximum(s_t, 1e-6)))
    # Ensure consistent sign alignment with identity to avoid axis flips
    sign_fix = np.diag(np.sign(np.diag(u_t.T @ u_s)))
    sign_fix[sign_fix == 0] = 1.0
    transform = u_t @ sqrt_t @ sign_fix @ inv_sqrt_s @ u_s.T

    id_lut = create_identity_lut(lut_size)
    grid = id_lut.reshape(-1, 3).astype(np.float64)
    mapped = (grid - mu_s) @ transform.T + mu_t
    return np.clip(mapped, 0.0, 1.0).reshape(lut_size, lut_size, lut_size, 3).astype(np.float32)


def _fit_pitie07_rgb_lut(
    src_fit: np.ndarray,
    ref_fit: np.ndarray,
    lut_size: int,
    iterations: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Pitie et al. 2007 Iterative Distribution Transfer (IDT) directly in RGB space."""
    rng = np.random.default_rng(seed)
    S = _subsample_pixels(src_fit, 12000, rng).copy()
    T = _subsample_pixels(ref_fit, 12000, rng).copy()
    G = create_identity_lut(lut_size).reshape(-1, 3).copy()

    relaxation = 0.65
    for it in range(iterations):
        rot = np.eye(3, dtype=np.float32) if it == 0 else _random_orthogonal_matrix(rng)
        S_rot = S @ rot
        T_rot = T @ rot
        G_rot = G @ rot
        for d in range(3):
            s_m = _match_1d_quantile(S_rot[:, d], T_rot[:, d], S_rot[:, d], 256)
            g_m = _match_1d_quantile(S_rot[:, d], T_rot[:, d], G_rot[:, d], 256)
            S_rot[:, d] += relaxation * (s_m - S_rot[:, d])
            G_rot[:, d] += relaxation * (g_m - G_rot[:, d])
        S = S_rot @ rot.T
        G = G_rot @ rot.T

    return np.clip(G, 0.0, 1.0).reshape(lut_size, lut_size, lut_size, 3).astype(np.float32)


# ---------------------------------------------------------------------------
# Unified Execution Entry Point
# ---------------------------------------------------------------------------

def run_algorithm_fit_lut(
    algo_id: str,
    src_fit: np.ndarray,
    ref_fit: np.ndarray,
    cfg: MatchConfig,
    skip_extremes: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit a 3D LUT for the chosen algorithm.

    When `skip_extremes` is True, solid black/white letterbox or photo borders are cropped
    out before fitting so they never bias color statistics.
    """
    if algo_id not in ALGORITHM_MAP:
        raise ValueError(f"Unknown algorithm: {algo_id}")

    if skip_extremes:
        src_fit = crop_solid_borders(src_fit)
        ref_fit = crop_solid_borders(ref_fit)

    if algo_id == "oklab_idt":
        lut = generate_color_match_lut(src_fit, ref_fit, cfg)
        return lut, None

    if algo_id == "dl_nilut":
        raw_lut = fit_nilut_3d(src_fit, ref_fit, cfg)
        lut = _postprocess_lut_oklab(
            raw_lut,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            smooth_passes=cfg.smooth_passes,
        )
        return lut, None

    if algo_id == "dl_zone_neural":
        raw_lut = fit_zone_neural_lut(src_fit, ref_fit, cfg)
        lut = _postprocess_lut_oklab(
            raw_lut,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            smooth_passes=cfg.smooth_passes,
        )
        return lut, None

    if algo_id in ("dl_neural_ct", "dl_semantic_canon", "dl_face_bg_split"):
        if algo_id == "dl_neural_ct":
            raw_fit = run_vgg19_semantic_transfer(src_fit, ref_fit)
        elif algo_id == "dl_semantic_canon":
            raw_fit = run_semantic_canonical_transfer(src_fit, ref_fit)
        else:
            raw_fit, _, _ = run_face_bg_split_transfer(src_fit, ref_fit, seed=cfg.seed)
        graded_fit = _apply_oklab_post_controls(
            src_fit,
            raw_fit,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            strength=1.0,
        )
        lut = distill_lut_from_pair(
            src_fit,
            graded_fit,
            lut_size=cfg.lut_size,
            smooth_passes=cfg.smooth_passes,
            seed=cfg.seed,
        )
        return lut, graded_fit

    if algo_id.startswith("cm_"):
        method_map = {
            "cm_mkl": "mkl",
            "cm_mvgd": "mvgd",
            "cm_reinhard": "reinhard",
            "cm_hm": "hm",
            "cm_hm_mkl_hm": "hm-mkl-hm",
            "cm_hm_mvgd_hm": "hm-mvgd-hm",
        }
        raw_fit = _run_color_matcher(src_fit, ref_fit, method_map[algo_id])
        graded_fit = _apply_oklab_post_controls(
            src_fit,
            raw_fit,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            strength=1.0,
        )
        lut = distill_lut_from_pair(
            src_fit,
            graded_fit,
            lut_size=cfg.lut_size,
            smooth_passes=cfg.smooth_passes,
            seed=cfg.seed,
        )
        return lut, graded_fit

    if algo_id.startswith("pot_"):
        variant = algo_id.split("_", 1)[1]
        raw_lut = _fit_pot_lut(src_fit, ref_fit, variant, cfg.lut_size, seed=cfg.seed)
        lut = _postprocess_lut_oklab(
            raw_lut,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            smooth_passes=cfg.smooth_passes,
        )
        return lut, None

    raise ValueError(f"Unhandled algorithm: {algo_id}")


def apply_face_bg_split_controls(
    src_img: np.ndarray,
    graded_img: np.ndarray,
    face_mask: np.ndarray,
    bg_strength: float = 1.0,
    face_strength: float = 0.45,
    face_warmth: float = 0.0,
    face_brightness: float = 0.0,
    face_branch_override: np.ndarray | None = None,
    bg_branch_override: np.ndarray | None = None,
) -> np.ndarray:
    """Independently blend and fine-tune Face/Skin vs Background regions."""
    bg_s = float(np.clip(bg_strength, 0.0, 1.0))
    fc_s = float(np.clip(face_strength, 0.0, 1.0))

    bg_target = bg_branch_override if bg_branch_override is not None else graded_img
    fc_target = face_branch_override if face_branch_override is not None else graded_img

    bg_out = src_img * (1.0 - bg_s) + bg_target * bg_s
    fc_out = src_img * (1.0 - fc_s) + fc_target * fc_s

    # Apply subtle face warmth & brightness adjustments in Oklab space
    if abs(face_warmth) > 1e-4 or abs(face_brightness) > 1e-4:
        fc_lab = srgb_to_oklab(fc_out)
        # face_warmth in [-1, 1] -> gentle peach/warm (+a, +b) or cool (-a, -b)
        w = float(np.clip(face_warmth, -1.0, 1.0))
        b_adj = float(np.clip(face_brightness, -1.0, 1.0))
        fc_lab[..., 0] = np.clip(fc_lab[..., 0] + b_adj * 0.12, 0.0, 1.0)
        fc_lab[..., 1] = fc_lab[..., 1] + w * 0.022
        fc_lab[..., 2] = fc_lab[..., 2] + w * 0.036
        fc_out = oklab_to_srgb(fc_lab, soft_gamut_clip=True)

    m = np.clip(face_mask, 0.0, 1.0)[..., None]
    out = fc_out * m + bg_out * (1.0 - m)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def render_mask_overlay(src_img: np.ndarray, face_mask: np.ndarray) -> np.ndarray:
    """Create a Lightroom-style translucent purple/pink overlay highlighting detected face/skin."""
    m = np.clip(face_mask, 0.0, 1.0)[..., None]
    overlay_color = np.array([0.85, 0.38, 0.72], dtype=np.float32)  # Gemini rose-violet
    # Slightly dim background so detected face/skin pops clearly
    bg_dim = src_img * 0.65
    fg_tint = src_img * 0.55 + overlay_color * 0.45
    return np.clip(fg_tint * m + bg_dim * (1.0 - m), 0.0, 1.0).astype(np.float32)


def render_with_algorithm(
    algo_id: str,
    src_img: np.ndarray,
    ref_fit: np.ndarray,
    lut: np.ndarray,
    cfg: MatchConfig,
    strength: float,
    face_mask: np.ndarray | None = None,
    split_controls: dict[str, Any] | None = None,
    skip_extremes: bool = True,
) -> np.ndarray:
    """Render an image using the selected algorithm + optional Face/BG controls + border protection."""
    use_split = bool(split_controls and split_controls.get("enabled", False))
    base_strength = 1.0 if use_split else strength
    ref_clean = crop_solid_borders(ref_fit) if skip_extremes else ref_fit

    if algo_id == "dl_face_bg_split":
        blended, face_br, bg_br = run_face_bg_split_transfer(
            src_img, ref_clean, src_face_mask=face_mask, seed=cfg.seed
        )
        bg_br = _apply_oklab_post_controls(
            src_img, bg_br, cfg.luma_strength, cfg.chroma_strength, 0.0, 1.0
        )
        face_br = _apply_oklab_post_controls(
            src_img, face_br, cfg.luma_strength, cfg.chroma_strength, cfg.skin_protect, 1.0
        )
        if face_mask is None:
            face_mask, _ = extract_face_skin_mask(src_img)
        if use_split:
            out = apply_face_bg_split_controls(
                src_img,
                blended,
                face_mask,
                bg_strength=float(split_controls.get("bg_strength", 1.0)) * strength,
                face_strength=float(split_controls.get("face_strength", 0.60)) * strength,
                face_warmth=float(split_controls.get("face_warmth", 0.0)),
                face_brightness=float(split_controls.get("face_brightness", 0.0)),
                face_branch_override=face_br,
                bg_branch_override=bg_br,
            )
        else:
            m = np.clip(face_mask, 0.0, 1.0)[..., None]
            merged = face_br * m + bg_br * (1.0 - m)
            if strength < 1.0:
                merged = src_img * (1.0 - strength) + merged * strength
            out = np.clip(merged, 0.0, 1.0).astype(np.float32)
        return preserve_black_white_extremes(src_img, out) if skip_extremes else out

    if algo_id.startswith("cm_"):
        method_map = {
            "cm_mkl": "mkl",
            "cm_mvgd": "mvgd",
            "cm_reinhard": "reinhard",
            "cm_hm": "hm",
            "cm_hm_mkl_hm": "hm-mkl-hm",
            "cm_hm_mvgd_hm": "hm-mvgd-hm",
        }
        raw_out = _run_color_matcher(src_img, ref_clean, method_map[algo_id])
        graded = _apply_oklab_post_controls(
            src_img,
            raw_out,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=0.0 if use_split else cfg.skin_protect,
            strength=base_strength,
        )
    elif algo_id == "dl_neural_ct":
        raw_out = run_vgg19_semantic_transfer(src_img, ref_clean)
        graded = _apply_oklab_post_controls(
            src_img,
            raw_out,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=0.0 if use_split else cfg.skin_protect,
            strength=base_strength,
        )
    elif algo_id == "dl_semantic_canon":
        raw_out = run_semantic_canonical_transfer(src_img, ref_clean)
        graded = _apply_oklab_post_controls(
            src_img,
            raw_out,
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=0.0 if use_split else cfg.skin_protect,
            strength=base_strength,
        )
    else:
        graded = apply_lut_trilinear(src_img, lut, strength=base_strength)
        if (not use_split) and cfg.skin_protect > 0.0:
            sp = float(np.clip(cfg.skin_protect, 0.0, 1.0))
            fm = (face_mask if face_mask is not None else compute_face_skin_mask(src_img)) * sp * 0.5
            graded = src_img * fm[..., None] + graded * (1.0 - fm[..., None])

    if use_split:
        if face_mask is None:
            face_mask, _ = extract_face_skin_mask(src_img)
        out = apply_face_bg_split_controls(
            src_img,
            graded,
            face_mask,
            bg_strength=float(split_controls.get("bg_strength", 1.0)) * strength,
            face_strength=float(split_controls.get("face_strength", 0.60)) * strength,
            face_warmth=float(split_controls.get("face_warmth", 0.0)),
            face_brightness=float(split_controls.get("face_brightness", 0.0)),
        )
    else:
        out = np.clip(graded, 0.0, 1.0).astype(np.float32)

    return preserve_black_white_extremes(src_img, out) if skip_extremes else out
