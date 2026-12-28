@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   正在构建 36Pixel的多算法仿色实验室 (Windows 免安装独立版)
echo ==================================================

python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
python build_app.py

echo.
echo 构建完成！请查看 dist\36Pixel的多算法仿色实验室 文件夹，
echo 压缩该文件夹后发给任意 Windows 电脑，无需安装 Python 即可双击 .exe 运行！
pause
