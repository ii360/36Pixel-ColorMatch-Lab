"""Local Web UI server for Multi-Algorithm Reference-Based Color Matching & 3D LUT Studio.

Supports built-in Oklab Sliced OT, hahnec/color-matcher, PythonOT/POT,
and ColorTransferLib classic literature algorithms with side-by-side gallery comparison
and standard Adobe .cube 3D LUT export.

Usage:
    python3 web_app.py
    python3 web_app.py --port 8765
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps

from algorithms import (
    ALGORITHM_MAP,
    ALGORITHMS,
    HAS_TORCH_DL,
    extract_face_skin_mask,
    get_device_label,
    list_algorithms_metadata,
    render_mask_overlay,
    render_with_algorithm,
    run_algorithm_fit_lut,
)
from color_space import srgb_to_oklab
from lut_engine import MatchConfig
from main import create_demo_images, make_comparison_sheet

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    BASE_DIR = Path(sys._MEIPASS)
    DEMO_DIR = Path(tempfile.gettempdir()) / "prism_3dlut_lab_demo"
else:
    BASE_DIR = Path(__file__).resolve().parent
    DEMO_DIR = BASE_DIR / "output"
WEB_DIR = BASE_DIR / "web"

MAX_PREVIEW_SIDE = 1400
MAX_FIT_SIDE = 512


def _decode_image_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Decode uploaded image bytes into (full_srgb, preview_srgb, fit_srgb, (w, h))."""
    with Image.open(io.BytesIO(data)) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        orig_size = img.size

        full_arr = np.asarray(img, dtype=np.float32) / 255.0

        if max(img.size) > MAX_PREVIEW_SIDE:
            prev_img = img.copy()
            prev_img.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE), Image.Resampling.LANCZOS)
            preview_arr = np.asarray(prev_img, dtype=np.float32) / 255.0
        else:
            preview_arr = full_arr

        if max(img.size) > MAX_FIT_SIDE:
            fit_img = img.copy()
            fit_img.thumbnail((MAX_FIT_SIDE, MAX_FIT_SIDE), Image.Resampling.LANCZOS)
            fit_arr = np.asarray(fit_img, dtype=np.float32) / 255.0
        else:
            fit_arr = preview_arr

    return full_arr, preview_arr, fit_arr, orig_size


def _encode_image_srgb(arr: np.ndarray, fmt: str = "PNG", quality: int = 92) -> bytes:
    uint8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(uint8)
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _format_cube_bytes(lut: np.ndarray, title: str = "ColorMatch_3DLUT") -> bytes:
    size = lut.shape[0]
    ordered = lut.transpose(2, 1, 0, 3).reshape(-1, 3)
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in ordered)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _parse_params(params: dict[str, Any]) -> tuple[str, MatchConfig, float, dict[str, Any]]:
    algo_id = str(params.get("algorithm", "dl_nilut"))
    if algo_id not in ALGORITHM_MAP:
        algo_id = "oklab_idt"
    lut_size = int(params.get("lut_size", 33))
    if lut_size not in (17, 33, 65):
        lut_size = 33
    iterations = max(5, min(60, int(params.get("iterations", 25))))
    luma_strength = float(np.clip(float(params.get("luma_strength", 0.85)), 0.0, 1.0))
    chroma_strength = float(np.clip(float(params.get("chroma_strength", 1.0)), 0.0, 1.0))
    skin_protect = float(np.clip(float(params.get("skin_protect", 0.0)), 0.0, 1.0))
    smooth_passes = max(0, min(3, int(params.get("smooth_passes", 1))))
    strength = float(np.clip(float(params.get("strength", 0.60)), 0.0, 1.0))

    split_controls = {
        "enabled": bool(params.get("split_enabled", True)),
        "bg_strength": float(np.clip(float(params.get("bg_strength", 1.0)), 0.0, 1.0)),
        "face_strength": float(np.clip(float(params.get("face_strength", 0.60)), 0.0, 1.0)),
        "face_warmth": float(np.clip(float(params.get("face_warmth", 0.0)), -1.0, 1.0)),
        "face_brightness": float(np.clip(float(params.get("face_brightness", 0.0)), -1.0, 1.0)),
        "skip_extremes": bool(params.get("skip_extremes", True)),
        "mask_mode": "person" if str(params.get("mask_mode", "face_skin")) == "person" else "face_skin",
    }

    cfg = MatchConfig(
        lut_size=lut_size,
        iterations=iterations,
        luma_strength=luma_strength,
        chroma_strength=chroma_strength,
        skin_protect=skin_protect,
        smooth_passes=smooth_passes,
    )
    return algo_id, cfg, strength, split_controls


class AppState:
    """Thread-safe in-memory state for the single-user local color grading studio."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.source_name: str = "source"
        self.source_size: tuple[int, int] | None = None
        self.source_full: np.ndarray | None = None
        self.source_preview: np.ndarray | None = None
        self.source_fit: np.ndarray | None = None
        self.source_preview_bytes: bytes | None = None

        self.ref_name: str = "reference"
        self.ref_size: tuple[int, int] | None = None
        self.ref_preview: np.ndarray | None = None
        self.ref_fit: np.ndarray | None = None
        self.ref_preview_bytes: bytes | None = None

        self.last_algo_id: str = "dl_nilut"
        self.last_cfg: MatchConfig = MatchConfig()
        self.last_strength: float = 1.0
        self.last_split_controls: dict[str, Any] = {"enabled": False}
        self.lut: np.ndarray | None = None
        self.lut_cache_key: tuple[Any, ...] | None = None

        self.source_face_mask_preview: np.ndarray | None = None
        self.source_face_mask_fit: np.ndarray | None = None
        self.source_mask_overlay_bytes: bytes | None = None
        self.source_mask_meta: dict[str, Any] | None = None
        self.source_mask_mode: str = "face_skin"

        self.result_preview: np.ndarray | None = None
        self.result_preview_bytes: bytes | None = None
        self.version: int = 0
        self.source_id: int = 0
        self.ref_id: int = 0

    def ensure_source_face_mask(self, mask_mode: str | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Lazily compute and cache face/skin or full-person masks for the current source image."""
        target_mode = mask_mode or self.source_mask_mode
        with self.lock:
            if (
                self.source_face_mask_preview is not None
                and self.source_face_mask_fit is not None
                and self.source_mask_meta is not None
                and self.source_mask_mode == target_mode
            ):
                return self.source_face_mask_preview, self.source_face_mask_fit, self.source_mask_meta
            src_prev = self.source_preview
            src_fit = self.source_fit
        if src_prev is None or src_fit is None:
            raise ValueError("请先上传原图。")

        mask_prev, meta = extract_face_skin_mask(src_prev, mask_mode=target_mode)
        fit_h, fit_w = src_fit.shape[:2]
        mask_fit = cv2.resize(mask_prev, (fit_w, fit_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        overlay = render_mask_overlay(src_prev, mask_prev)
        overlay_bytes = _encode_image_srgb(overlay, fmt="JPEG", quality=90)

        with self.lock:
            self.source_face_mask_preview = mask_prev
            self.source_face_mask_fit = mask_fit
            self.source_mask_overlay_bytes = overlay_bytes
            self.source_mask_meta = meta
            self.source_mask_mode = target_mode
        return mask_prev, mask_fit, meta

    def get_raw_mask_png(self, mask_mode: str | None = None) -> bytes:
        mask_prev, _, _ = self.ensure_source_face_mask(mask_mode=mask_mode)
        u8 = np.clip(np.round(mask_prev * 255.0), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode="L").save(buf, format="PNG")
        return buf.getvalue()

    def update_custom_mask(self, png_bytes: bytes) -> dict[str, Any]:
        with self.lock:
            src_prev = self.source_preview
            src_fit = self.source_fit
        if src_prev is None or src_fit is None:
            raise ValueError("请先上传原图。")

        with Image.open(io.BytesIO(png_bytes)) as im:
            gray = im.convert("L")
            ph, pw = src_prev.shape[:2]
            if gray.size != (pw, ph):
                gray = gray.resize((pw, ph), Image.Resampling.BILINEAR)
            mask_prev = (np.asarray(gray, dtype=np.float32) / 255.0).clip(0.0, 1.0)

        # Gentle feathering so hand-painted strokes blend seamlessly without hard edges
        k = max(5, int(min(ph, pw) * 0.012) | 1)
        mask_prev = cv2.GaussianBlur(mask_prev, (k, k), 0).clip(0.0, 1.0).astype(np.float32)
        fh, fw = src_fit.shape[:2]
        mask_fit = cv2.resize(mask_prev, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32)
        overlay = render_mask_overlay(src_prev, mask_prev)
        overlay_bytes = _encode_image_srgb(overlay, fmt="JPEG", quality=90)
        meta = {
            "has_person": True,
            "face_count": 0,
            "coverage": round(float((mask_prev > 0.25).mean()), 4),
            "custom": True,
        }

        with self.lock:
            self.source_face_mask_preview = mask_prev
            self.source_face_mask_fit = mask_fit
            self.source_mask_overlay_bytes = overlay_bytes
            self.source_mask_meta = meta
            self.version += 1
            ver = self.version
        return {"ok": True, "version": ver, "face_meta": meta}

    def reset_mask(self, mask_mode: str | None = None) -> dict[str, Any]:
        with self.lock:
            self.source_face_mask_preview = None
            self.source_face_mask_fit = None
            self.source_mask_overlay_bytes = None
            self.source_mask_meta = None
        _, _, meta = self.ensure_source_face_mask(mask_mode=mask_mode)
        return {"ok": True, "face_meta": meta}

    def set_image(self, role: str, data: bytes, name: str) -> dict[str, Any]:
        full_arr, prev_arr, fit_arr, orig_size = _decode_image_bytes(data)
        prev_bytes = _encode_image_srgb(prev_arr, fmt="JPEG", quality=92)

        with self.lock:
            self.version += 1
            if role == "source":
                self.source_name = Path(name).stem or "source"
                self.source_size = orig_size
                self.source_full = full_arr
                self.source_preview = prev_arr
                self.source_fit = fit_arr
                self.source_preview_bytes = prev_bytes
                self.source_id += 1
                self.source_face_mask_preview = None
                self.source_face_mask_fit = None
                self.source_mask_overlay_bytes = None
                self.source_mask_meta = None
            elif role == "reference":
                self.ref_name = Path(name).stem or "reference"
                self.ref_size = orig_size
                self.ref_preview = prev_arr
                self.ref_fit = fit_arr
                self.ref_preview_bytes = prev_bytes
                self.ref_id += 1
            else:
                raise ValueError(f"Unsupported role: {role}")

            self.lut = None
            self.lut_cache_key = None
            self.result_preview = None
            self.result_preview_bytes = None

            return {
                "ok": True,
                "role": role,
                "name": name,
                "width": orig_size[0],
                "height": orig_size[1],
                "version": self.version,
                "ready": self.source_fit is not None and self.ref_fit is not None,
            }

    def load_demo(self) -> dict[str, Any]:
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        src_path, ref_path = create_demo_images(DEMO_DIR)
        src_info = self.set_image("source", src_path.read_bytes(), src_path.name)
        ref_info = self.set_image("reference", ref_path.read_bytes(), ref_path.name)
        return {
            "ok": True,
            "source": src_info,
            "reference": ref_info,
            "version": ref_info["version"],
        }

    def run_match(self, params: dict[str, Any]) -> dict[str, Any]:
        algo_id, cfg, strength, split_controls = _parse_params(params)

        with self.lock:
            if self.source_fit is None or self.ref_fit is None or self.source_preview is None:
                raise ValueError("请先上传原图和参考图，或点击加载内置 Demo。")
            src_fit = self.source_fit
            ref_fit = self.ref_fit
            src_preview = self.source_preview
            cache_key = (
                self.source_id,
                self.ref_id,
                algo_id,
                cfg.lut_size,
                cfg.iterations,
                round(cfg.luma_strength, 4),
                round(cfg.chroma_strength, 4),
                round(cfg.skin_protect, 4),
                cfg.smooth_passes,
                bool(split_controls.get("skip_extremes", True)),
            )
            cached_lut = self.lut if self.lut_cache_key == cache_key else None

        need_mask = split_controls["enabled"] or algo_id == "dl_face_bg_split"
        mask_mode = split_controls.get("mask_mode", "face_skin")
        mask_prev, mask_fit, mask_meta = (
            self.ensure_source_face_mask(mask_mode=mask_mode) if need_mask else (None, None, None)
        )
        skip_ext = bool(split_controls.get("skip_extremes", True))

        t0 = time.perf_counter()
        reused_lut = cached_lut is not None
        if cached_lut is not None:
            lut = cached_lut
        else:
            lut, _ = run_algorithm_fit_lut(algo_id, src_fit, ref_fit, cfg, skip_extremes=skip_ext)
        t_lut = time.perf_counter()

        graded_preview = render_with_algorithm(
            algo_id,
            src_preview,
            ref_fit,
            lut,
            cfg,
            strength,
            face_mask=mask_prev,
            split_controls=split_controls,
            skip_extremes=skip_ext,
        )
        t_render = time.perf_counter()

        graded_fit = render_with_algorithm(
            algo_id,
            src_fit,
            ref_fit,
            lut,
            cfg,
            strength,
            face_mask=mask_fit,
            split_controls=split_controls,
            skip_extremes=skip_ext,
        )
        src_lab = srgb_to_oklab(src_fit).reshape(-1, 3)
        ref_lab = srgb_to_oklab(ref_fit).reshape(-1, 3)
        out_lab = srgb_to_oklab(graded_fit).reshape(-1, 3)
        before_err = float(np.linalg.norm(src_lab.mean(axis=0) - ref_lab.mean(axis=0)))
        after_err = float(np.linalg.norm(out_lab.mean(axis=0) - ref_lab.mean(axis=0)))

        preview_bytes = _encode_image_srgb(graded_preview, fmt="JPEG", quality=93)

        with self.lock:
            self.last_algo_id = algo_id
            self.last_cfg = cfg
            self.last_strength = strength
            self.last_split_controls = split_controls
            self.lut = lut
            self.lut_cache_key = cache_key
            self.result_preview = graded_preview
            self.result_preview_bytes = preview_bytes
            self.version += 1
            ver = self.version

        algo_info = ALGORITHM_MAP[algo_id]
        return {
            "ok": True,
            "version": ver,
            "algorithm": algo_id,
            "algorithm_name": algo_info.name,
            "source_repo": algo_info.source_repo,
            "reused_lut": reused_lut,
            "lut_ms": round((t_lut - t0) * 1000.0, 1),
            "render_ms": round((t_render - t_lut) * 1000.0, 1),
            "oklab_before": round(before_err, 4),
            "oklab_after": round(after_err, 4),
            "lut_size": cfg.lut_size,
            "face_meta": mask_meta,
        }

    def compare_all(self, params: dict[str, Any]) -> dict[str, Any]:
        _, cfg, strength, split_controls = _parse_params(params)
        fast_cfg = MatchConfig(
            lut_size=17,
            iterations=min(cfg.iterations, 20),
            luma_strength=cfg.luma_strength,
            chroma_strength=cfg.chroma_strength,
            skin_protect=cfg.skin_protect,
            smooth_passes=cfg.smooth_passes,
        )

        with self.lock:
            if self.source_fit is None or self.ref_fit is None:
                raise ValueError("请先上传原图和参考图，或点击加载内置 Demo。")
            src_fit = self.source_fit
            ref_fit = self.ref_fit

        _, mask_fit, _ = self.ensure_source_face_mask(mask_mode=split_controls.get("mask_mode", "face_skin"))

        src_lab = srgb_to_oklab(src_fit).reshape(-1, 3)
        ref_lab = srgb_to_oklab(ref_fit).reshape(-1, 3)
        before_err = float(np.linalg.norm(src_lab.mean(axis=0) - ref_lab.mean(axis=0)))

        results: list[dict[str, Any]] = []
        t_all0 = time.perf_counter()
        for algo in ALGORITHMS:
            t0 = time.perf_counter()
            try:
                skip_ext = bool(split_controls.get("skip_extremes", True))
                lut, _ = run_algorithm_fit_lut(algo.id, src_fit, ref_fit, fast_cfg, skip_extremes=skip_ext)
                out_fit = render_with_algorithm(
                    algo.id,
                    src_fit,
                    ref_fit,
                    lut,
                    fast_cfg,
                    strength,
                    face_mask=mask_fit,
                    split_controls=split_controls,
                    skip_extremes=skip_ext,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                out_lab = srgb_to_oklab(out_fit).reshape(-1, 3)
                after_err = round(float(np.linalg.norm(out_lab.mean(axis=0) - ref_lab.mean(axis=0))), 4)
                jpg_bytes = _encode_image_srgb(out_fit, fmt="JPEG", quality=86)
                b64 = base64.b64encode(jpg_bytes).decode("ascii")

                results.append(
                    {
                        "id": algo.id,
                        "name": algo.name,
                        "group": algo.group,
                        "source_repo": algo.source_repo,
                        "source_url": algo.source_url,
                        "description": algo.description,
                        "elapsed_ms": elapsed_ms,
                        "oklab_after": after_err,
                        "image_data_url": f"data:image/jpeg;base64,{b64}",
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "id": algo.id,
                        "name": algo.name,
                        "group": algo.group,
                        "source_repo": algo.source_repo,
                        "error": str(exc),
                    }
                )

        return {
            "ok": True,
            "oklab_before": round(before_err, 4),
            "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 1),
            "items": results,
        }


STATE = AppState()


class ColorMatchHandler(BaseHTTPRequestHandler):
    server_version = "ColorMatchStudio/2.0"

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        filename: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.exists():
                self._send_json({"error": "web/index.html not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/logo.png":
            logo_file = WEB_DIR / "logo.png"
            if not logo_file.exists():
                self._send_json({"error": "web/logo.png not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(logo_file.read_bytes(), "image/png")
            return

        if path == "/favicon.png":
            fav_file = WEB_DIR / "favicon.png"
            if not fav_file.exists():
                self._send_json({"error": "web/favicon.png not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(fav_file.read_bytes(), "image/png")
            return

        if path == "/api/algorithms":
            self._send_json(
                {
                    "ok": True,
                    "dl_available": HAS_TORCH_DL,
                    "dl_device": get_device_label(),
                    "algorithms": list_algorithms_metadata(),
                }
            )
            return

        if path == "/api/status":
            with STATE.lock:
                self._send_json(
                    {
                        "has_source": STATE.source_preview_bytes is not None,
                        "has_reference": STATE.ref_preview_bytes is not None,
                        "has_result": STATE.result_preview_bytes is not None,
                        "source_size": STATE.source_size,
                        "ref_size": STATE.ref_size,
                        "algorithm": STATE.last_algo_id,
                        "version": STATE.version,
                    }
                )
            return

        if path == "/api/mask/raw":
            try:
                mode = qs.get("mode", [None])[0]
                data = STATE.get_raw_mask_png(mask_mode=mode)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_bytes(data, "image/png")
            return

        if path.startswith("/api/image/"):
            kind = path.split("/")[-1]
            if kind == "mask":
                try:
                    STATE.ensure_source_face_mask()
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
            with STATE.lock:
                if kind == "source":
                    data = STATE.source_preview_bytes
                elif kind == "reference":
                    data = STATE.ref_preview_bytes
                elif kind == "result":
                    data = STATE.result_preview_bytes
                elif kind == "mask":
                    data = STATE.source_mask_overlay_bytes
                else:
                    data = None
            if data is None:
                self._send_json({"error": f"Image '{kind}' not available"}, HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(data, "image/jpeg")
            return

        if path == "/api/download/cube":
            with STATE.lock:
                lut = STATE.lut
                algo_id = STATE.last_algo_id
                title = f"{STATE.source_name}_to_{STATE.ref_name}_{algo_id}"
            if lut is None:
                self._send_json({"error": "请先生成仿色结果"}, HTTPStatus.BAD_REQUEST)
                return
            cube_bytes = _format_cube_bytes(lut, title=title)
            self._send_bytes(
                cube_bytes,
                "text/plain; charset=utf-8",
                filename=f"matched_{algo_id}.cube",
            )
            return

        if path == "/api/download/image":
            fmt = (qs.get("format", ["png"])[0] or "png").lower()
            with STATE.lock:
                lut = STATE.lut
                src_full = STATE.source_full
                ref_fit = STATE.ref_fit
                algo_id = STATE.last_algo_id
                cfg = STATE.last_cfg
                strength = STATE.last_strength
                split_controls = STATE.last_split_controls
            if lut is None or src_full is None or ref_fit is None:
                self._send_json({"error": "请先生成仿色结果"}, HTTPStatus.BAD_REQUEST)
                return
            full_mask = None
            if split_controls.get("enabled") or algo_id == "dl_face_bg_split":
                mask_prev, _, _ = STATE.ensure_source_face_mask()
                fh, fw = src_full.shape[:2]
                full_mask = cv2.resize(mask_prev, (fw, fh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            graded_full = render_with_algorithm(
                algo_id,
                src_full,
                ref_fit,
                lut,
                cfg,
                strength,
                face_mask=full_mask,
                split_controls=split_controls,
                skip_extremes=bool(split_controls.get("skip_extremes", True)),
            )
            if fmt in ("jpg", "jpeg"):
                img_bytes = _encode_image_srgb(graded_full, fmt="JPEG", quality=96)
                self._send_bytes(img_bytes, "image/jpeg", filename=f"matched_{algo_id}.jpg")
            else:
                img_bytes = _encode_image_srgb(graded_full, fmt="PNG")
                self._send_bytes(img_bytes, "image/png", filename=f"matched_{algo_id}.png")
            return

        if path == "/api/download/comparison":
            with STATE.lock:
                src_p = STATE.source_preview
                ref_p = STATE.ref_preview
                res_p = STATE.result_preview
                algo_id = STATE.last_algo_id
            if src_p is None or ref_p is None or res_p is None:
                self._send_json({"error": "请先生成仿色结果"}, HTTPStatus.BAD_REQUEST)
                return
            sheet = make_comparison_sheet(src_p, ref_p, res_p, target_height=720)
            img_bytes = _encode_image_srgb(sheet, fmt="PNG")
            self._send_bytes(img_bytes, "image/png", filename=f"comparison_{algo_id}.png")
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        content_len = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_len) if content_len > 0 else b""

        try:
            if path == "/api/demo":
                info = STATE.load_demo()
                self._send_json(info)
                return

            if path == "/api/upload":
                role = qs.get("role", [""])[0]
                name = unquote(qs.get("name", [f"{role}.png"])[0])
                if not body:
                    self._send_json({"error": "上传内容为空"}, HTTPStatus.BAD_REQUEST)
                    return
                info = STATE.set_image(role, body, name)
                self._send_json(info)
                return

            if path == "/api/match":
                params = json.loads(body.decode("utf-8")) if body else {}
                result = STATE.run_match(params)
                self._send_json(result)
                return

            if path == "/api/compare_all":
                params = json.loads(body.decode("utf-8")) if body else {}
                result = STATE.compare_all(params)
                self._send_json(result)
                return

            if path == "/api/mask/update":
                if not body:
                    self._send_json({"error": "蒙版数据为空"}, HTTPStatus.BAD_REQUEST)
                    return
                result = STATE.update_custom_mask(body)
                self._send_json(result)
                return

            if path == "/api/mask/reset":
                params = json.loads(body.decode("utf-8")) if body else {}
                result = STATE.reset_mask(mask_mode=params.get("mask_mode"))
                self._send_json(result)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def _find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    for p in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred_port


def main() -> None:
    parser = argparse.ArgumentParser(description="多算法仿色实验室")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Automatically open browser after startup")
    args = parser.parse_args()

    port = _find_available_port(args.host, args.port)
    server = ThreadingHTTPServer((args.host, port), ColorMatchHandler)
    browse_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    url = f"http://{browse_host}:{port}"
    print(f"多算法仿色实验室已启动: {url}", flush=True)

    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
