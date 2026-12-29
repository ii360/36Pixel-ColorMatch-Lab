"""Cross-platform PyInstaller build script for Prism多算法 3D LUT仿色实验室.

Produces a fully offline standalone desktop app (no Python needed on target machines):
  - macOS   : dist/Prism多算法3DLUT仿色实验室.app
  - Windows : dist/Prism多算法3DLUT仿色实验室/Prism多算法3DLUT仿色实验室.exe

Usage:
  python3 build_app.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = os.environ.get("PRISM_APP_NAME", "36Pixel的多算法仿色实验室")
ROOT = Path(__file__).resolve().parent


def ensure_offline_weights() -> None:
    """Ensure pretrained ResNet18 + DeepLabV3 weights exist in models/ for offline bundling."""
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    resnet_file = models_dir / "resnet18-f37072fd.pth"
    deeplab_file = models_dir / "deeplabv3_mobilenet_v3_large-fc3c493d.pth"
    mp_file = models_dir / "selfie_multiclass_256x256.tflite"

    if not mp_file.exists():
        print("[Build] Downloading MediaPipe Multiclass Selfie Segmenter (16MB)...")
        import urllib.request

        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
            mp_file,
        )

    if resnet_file.exists() and deeplab_file.exists():
        print("[Build] Offline weights already present in models/")
        return

    print("[Build] Downloading pretrained weights for offline bundling...")
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights,
        deeplabv3_mobilenet_v3_large,
    )

    _ = resnet18(weights=ResNet18_Weights.DEFAULT)
    _ = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)

    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    for fname in (resnet_file.name, deeplab_file.name):
        src = cache_dir / fname
        if src.exists() and not (models_dir / fname).exists():
            shutil.copy2(src, models_dir / fname)
            print(f"[Build] Bundled {fname}")


def build() -> None:
    ensure_offline_weights()
    sep = ";" if platform.system() == "Windows" else ":"
    import tempfile

    tmp_root = Path(tempfile.gettempdir()) / "prism_lut_pyinstaller"
    work_dir = tmp_root / "build"
    cache_dir = tmp_root / "cache"
    tmp_dist = tmp_root / "dist"
    for d in (work_dir, cache_dir, tmp_dist):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        f"--name={APP_NAME}",
        f"--workpath={work_dir}",
        f"--distpath={tmp_dist}",
        f"--specpath={work_dir}",
        f"--add-data={ROOT / 'web'}{sep}web",
        f"--add-data={ROOT / 'models'}{sep}models",
        "--collect-data=cv2",
        "--collect-all=mediapipe",
        "--collect-submodules=color_matcher",
        "--collect-submodules=ot",
        "--hidden-import=scipy.special._cdflib",
        "--hidden-import=scipy.spatial._qhull",
        "--hidden-import=PIL._tkinter_finder",
        "--exclude-module=tkinter",
        "--exclude-module=IPython",
        "--exclude-module=pytest",
        "--exclude-module=notebook",
        "--exclude-module=matplotlib.tests",
        "--exclude-module=scipy.tests",
        "--exclude-module=torch.test",
        str(ROOT / "desktop_launcher.py"),
    ]

    if platform.system() == "Darwin":
        cmd.append("--osx-bundle-identifier=com.36pixel.lutlab")
        icns = ROOT / "assets" / "app_icon.icns"
        if icns.exists():
            cmd.append(f"--icon={icns}")
    else:
        ico = ROOT / "assets" / "app_icon.ico"
        if ico.exists():
            cmd.append(f"--icon={ico}")

    print("[Build] Running PyInstaller on fast local temp disk...")
    env = os.environ.copy()
    env["PYINSTALLER_CONFIG_DIR"] = str(cache_dir)
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)

    dist_dir = ROOT / "dist"
    dist_dir.mkdir(exist_ok=True)
    if platform.system() == "Darwin":
        src_app = tmp_dist / f"{APP_NAME}.app"
        # Set LSUIElement=True so macOS Dock doesn't bounce endlessly waiting for a Cocoa window
        import plistlib

        plist_path = src_app / "Contents" / "Info.plist"
        if plist_path.exists():
            with plist_path.open("rb") as f:
                pl = plistlib.load(f)
            pl["LSUIElement"] = True
            with plist_path.open("wb") as f:
                plistlib.dump(pl, f)

        out_folder = ROOT / "01_成品应用（直接点这里用）"
        out_folder.mkdir(exist_ok=True)
        dst_app = out_folder / f"{APP_NAME}.app"
        if dst_app.exists():
            shutil.rmtree(dst_app, ignore_errors=True)
        zip_out = out_folder / "发给其他Mac电脑_免Python离线版.zip"
        if zip_out.exists():
            zip_out.unlink()
        print("[Build] Packaging macOS .app into clean zip archive...")
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", src_app.name, str(zip_out)],
            check=True,
            cwd=str(tmp_dist),
        )
        print(f"[Build] Copying .app to {dst_app} ...")
        subprocess.run(["ditto", "--norsrc", str(src_app), str(dst_app)], check=True)
        # Clean AppleDouble ._ files when building onto exFAT external drives
        subprocess.run(["find", str(dst_app), "-name", "._*", "-delete"], check=False)
        size_mb = zip_out.stat().st_size / (1024 * 1024)
        print(f"\n[Build] SUCCESS!\n  App : {dst_app}\n  Zip : {zip_out} ({size_mb:.1f} MB)")
    else:
        src_dir = tmp_dist / APP_NAME
        dst_dir = dist_dir / APP_NAME
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)
        shutil.copytree(src_dir, dst_dir)
        zip_out = dist_dir / f"{APP_NAME}_Windows_x64.zip"
        if zip_out.exists():
            zip_out.unlink()
        print("[Build] Packaging Windows app folder into zip archive...")
        import zipfile

        with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in dst_dir.rglob("*"):
                if file_path.is_file():
                    arcname = Path(APP_NAME) / file_path.relative_to(dst_dir)
                    zf.write(file_path, arcname)
        size_mb = zip_out.stat().st_size / (1024 * 1024)
        print(f"\n[Build] SUCCESS!\n  Dir : {dst_dir}\n  Zip : {zip_out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    build()
