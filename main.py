"""CLI entry point for Reference-based 3D LUT Color Matching Prototype.

Usage:
  1. Quick self-test with synthetic images:
     python3 main.py --demo

  2. Match your own photo to a reference image:
     python3 main.py --source photo.jpg --ref reference.jpg --out-dir output
"""

from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from color_space import srgb_to_oklab
from lut_engine import (
    MatchConfig,
    apply_lut_trilinear,
    generate_color_match_lut,
    save_cube_lut,
)


def load_image_srgb(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Load an image as float32 sRGB array in [0, 1], optionally resizing."""
    img = Image.open(path).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def save_image_srgb(arr: np.ndarray, path: str | Path, quality: int = 95) -> None:
    """Save a float32 sRGB [0, 1] array to disk."""
    uint8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(uint8, mode="RGB")
    suffix = Path(path).suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        img.save(path, quality=quality, subsampling=0)
    else:
        img.save(path)


def make_comparison_sheet(
    source: np.ndarray,
    reference: np.ndarray,
    output: np.ndarray,
    target_height: int = 600,
) -> np.ndarray:
    """Create a labeled side-by-side comparison: Source | Reference | Matched."""
    panels = []
    for title, arr in [("Source", source), ("Reference", reference), ("Matched (3D LUT)", output)]:
        uint8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(uint8, mode="RGB")
        scale = target_height / im.height
        new_w = max(1, int(round(im.width * scale)))
        im = im.resize((new_w, target_height), Image.Resampling.LANCZOS)

        # Add top label bar
        bar_h = 36
        canvas = Image.new("RGB", (new_w, target_height + bar_h), (24, 24, 28))
        canvas.paste(im, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), title, fill=(240, 240, 245))
        panels.append(canvas)

    gap = 8
    total_w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    sheet = Image.new("RGB", (total_w, target_height + 36), (12, 12, 14))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.width + gap
    return np.asarray(sheet, dtype=np.float32) / 255.0


def create_demo_images(out_dir: Path) -> tuple[Path, Path]:
    """Generate a pair of synthetic test images (neutral landscape + filmic reference)."""
    h, w = 512, 768
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = x / (w - 1)
    yn = y / (h - 1)

    # Neutral daylight scene: blue sky, warm sun glow, green hills, portrait skin patch
    sky_mask = (yn < 0.55).astype(np.float32)
    sky = np.stack(
        [
            0.45 + 0.25 * yn,
            0.62 + 0.18 * yn,
            0.88 - 0.10 * yn,
        ],
        axis=-1,
    )
    hill = np.stack(
        [
            0.22 + 0.18 * (1.0 - yn) + 0.06 * np.sin(xn * 12.0),
            0.42 + 0.20 * (1.0 - yn) + 0.05 * np.cos(xn * 8.0),
            0.20 + 0.10 * xn,
        ],
        axis=-1,
    )
    src = sky * sky_mask[..., None] + hill * (1.0 - sky_mask[..., None])

    # Add a soft warm portrait circle in the foreground to verify skin tones
    dist = np.sqrt(((xn - 0.52) * 1.5) ** 2 + ((yn - 0.62) * 1.0) ** 2)
    portrait_mask = np.clip(1.0 - (dist - 0.14) / 0.03, 0.0, 1.0)[..., None]
    skin = np.array([0.84, 0.66, 0.56], dtype=np.float32) * (0.85 + 0.18 * (1.0 - xn))[..., None]
    src = src * (1.0 - portrait_mask) + skin * portrait_mask
    src = np.clip(src, 0.0, 1.0)

    # Reference image: moody cinematic teal-and-orange sunset look
    ref_sky = np.stack(
        [
            0.12 + 0.78 * (yn ** 1.3),
            0.24 + 0.36 * yn,
            0.34 - 0.14 * yn,
        ],
        axis=-1,
    )
    ref_ground = np.stack(
        [
            0.08 + 0.16 * (1.0 - yn),
            0.16 + 0.14 * xn,
            0.20 + 0.10 * (1.0 - xn),
        ],
        axis=-1,
    )
    ref = ref_sky * sky_mask[..., None] + ref_ground * (1.0 - sky_mask[..., None])
    # Warm sunset highlight orb
    sun_dist = np.sqrt(((xn - 0.72) * 1.5) ** 2 + ((yn - 0.35) * 1.0) ** 2)
    sun_glow = np.exp(-(sun_dist ** 2) / 0.06)[..., None]
    ref = np.clip(ref + sun_glow * np.array([0.75, 0.38, 0.12], dtype=np.float32), 0.0, 1.0)

    src_path = out_dir / "demo_source.png"
    ref_path = out_dir / "demo_reference.png"
    save_image_srgb(src, src_path)
    save_image_srgb(ref, ref_path)
    return src_path, ref_path


def print_distribution_report(src: np.ndarray, ref: np.ndarray, out: np.ndarray) -> None:
    """Print Oklab mean/std alignment metrics before and after matching."""
    src_lab = srgb_to_oklab(src).reshape(-1, 3)
    ref_lab = srgb_to_oklab(ref).reshape(-1, 3)
    out_lab = srgb_to_oklab(out).reshape(-1, 3)

    before_err = np.linalg.norm(src_lab.mean(axis=0) - ref_lab.mean(axis=0))
    after_err = np.linalg.norm(out_lab.mean(axis=0) - ref_lab.mean(axis=0))
    print(f"Oklab Mean Distance  | Before: {before_err:.4f} -> After: {after_err:.4f}")
    print(
        f"Oklab Std  (L, a, b) | Ref: {np.round(ref_lab.std(axis=0), 4)} "
        f"| Out: {np.round(out_lab.std(axis=0), 4)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reference-based 3D LUT Color Matching Prototype (Oklab Sliced OT)"
    )
    parser.add_argument("--source", type=str, help="Path to source image")
    parser.add_argument("--ref", type=str, help="Path to reference image")
    parser.add_argument("--out-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--demo", action="store_true", help="Run built-in synthetic demo")
    parser.add_argument("--lut-size", type=int, default=33, help="3D LUT grid size (default: 33)")
    parser.add_argument("--strength", type=float, default=1.0, help="Overall LUT blend strength [0..1]")
    parser.add_argument("--luma-strength", type=float, default=0.85, help="Luminance/contrast match [0..1]")
    parser.add_argument("--chroma-strength", type=float, default=1.0, help="Color/hue/sat match [0..1]")
    parser.add_argument("--skin-protect", type=float, default=0.0, help="Skin-tone protection [0..1]")
    parser.add_argument("--iterations", type=int, default=25, help="Sliced OT iterations (default: 25)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        src_path, ref_path = create_demo_images(out_dir)
        print(f"[Demo] Generated synthetic images in {out_dir}")
    else:
        if not args.source or not args.ref:
            raise SystemExit("Please provide --source and --ref, or run with --demo.")
        src_path = Path(args.source)
        ref_path = Path(args.ref)

    t0 = time.perf_counter()
    # Fit 3D LUT on fast thumbnails (max 512px)
    src_small = load_image_srgb(src_path, max_side=512)
    ref_small = load_image_srgb(ref_path, max_side=512)

    cfg = MatchConfig(
        lut_size=args.lut_size,
        iterations=args.iterations,
        luma_strength=args.luma_strength,
        chroma_strength=args.chroma_strength,
        skin_protect=args.skin_protect,
    )
    lut = generate_color_match_lut(src_small, ref_small, cfg)
    t_lut = time.perf_counter()

    # Export standard Adobe .cube file
    lut_path = out_dir / "matched_grade.cube"
    save_cube_lut(lut, lut_path, title=f"{src_path.stem}_to_{ref_path.stem}")

    # Render full-resolution source image with trilinear 3D LUT interpolation
    src_full = load_image_srgb(src_path, max_side=None)
    graded_full = apply_lut_trilinear(src_full, lut, strength=args.strength)
    t_render = time.perf_counter()

    out_img_path = out_dir / "matched_output.png"
    save_image_srgb(graded_full, out_img_path)

    # Save side-by-side comparison sheet
    comp = make_comparison_sheet(src_small, ref_small, apply_lut_trilinear(src_small, lut, args.strength))
    comp_path = out_dir / "comparison.png"
    save_image_srgb(comp, comp_path)

    print(f"3D LUT Generation ({cfg.lut_size}^3): {(t_lut - t0) * 1000:.1f} ms")
    print(f"Full-Res Render ({src_full.shape[1]}x{src_full.shape[0]}): {(t_render - t_lut) * 1000:.1f} ms")
    print_distribution_report(src_small, ref_small, apply_lut_trilinear(src_small, lut, args.strength))
    print(f"Saved LUT       : {lut_path.resolve()}")
    print(f"Saved Output    : {out_img_path.resolve()}")
    print(f"Saved Comparison: {comp_path.resolve()}")


if __name__ == "__main__":
    main()
