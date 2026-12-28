@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ======================================================
echo   36Pixel的多算法仿色实验室 (Windows 一键启动器)
echo   作者 bilibili: ii_mk2  小红书: ii
echo ======================================================

call :FIND_PYTHON
if "%PYTHON_BIN%"=="" (
    echo.
    echo [提示] 未检测到 Python 3，正在尝试使用 Windows 自带 winget 自动安装 Python 3.11...
    where winget >nul 2>&1
    if %errorlevel%==0 (
        winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
        set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"
        call :FIND_PYTHON
    )
)

if "%PYTHON_BIN%"=="" (
    echo.
    echo [错误] 自动安装未完成或未检测到 Python 3。
    echo 请手动安装 Python 3.11（https://www.python.org/downloads/），
    echo 安装时请务必勾选 "Add Python to PATH"，然后重新双击本文件。
    pause
    exit /b 1
)

set "VENV_DIR=.venv"
set "MARKER_FILE=%VENV_DIR%\.installed_mode"

if not exist "%MARKER_FILE%" (
    echo.
    echo 首次运行，正在准备独立 Python 环境（不会影响系统其他程序）...
    echo 请选择安装模式：
    echo   [1] 完整版（17 种算法，含 PyTorch 深度学习 + MediaPipe 高精度蒙版，推荐）
    echo   [2] 轻量极速版（12 种传统/最优传输算法，下载小、安装快）
    echo.
    set /p "MODE_CHOICE=请输入 1 或 2（默认 1）: "
    if "%MODE_CHOICE%"=="" set "MODE_CHOICE=1"

    if not exist "%VENV_DIR%" (
        %PYTHON_BIN% -m venv "%VENV_DIR%"
        if errorlevel 1 (
            echo [错误] 创建虚拟环境失败，请检查 Python 安装是否完整。
            pause
            exit /b 1
        )
    )

    "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1

    if "%MODE_CHOICE%"=="2" (
        set "REQ_FILE=requirements-lite.txt"
        set "MODE_NAME=lite"
        echo 正在安装轻量版依赖（!REQ_FILE!），首次安装请耐心等待...
        "%VENV_DIR%\Scripts\python.exe" -m pip install -r "!REQ_FILE!"
        if errorlevel 1 (
            echo 官方源较慢或失败，正在尝试使用清华镜像源重试...
            "%VENV_DIR%\Scripts\python.exe" -m pip install -r "!REQ_FILE!" -i https://pypi.tuna.tsinghua.edu.cn/simple
            if errorlevel 1 (
                echo [错误] 依赖安装失败，请检查网络连接后重试。
                pause
                exit /b 1
            )
        )
    ) else (
        set "REQ_FILE=requirements.txt"
        set "MODE_NAME=full"
        where nvidia-smi >nul 2>&1
        if !errorlevel!==0 (
            echo.
            echo [GPU] 检测到 NVIDIA 显卡！正在优先安装 CUDA 12.4 GPU 加速版 PyTorch...
            "%VENV_DIR%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
            if errorlevel 1 (
                echo [提示] CUDA 源下载失败，将自动回退安装标准版 PyTorch...
            )
        ) else (
            echo [提示] 未检测到 NVIDIA 独立显卡，将安装 CPU 版深度学习依赖...
        )
        echo 正在安装其余依赖（!REQ_FILE!），首次安装请耐心等待...
        "%VENV_DIR%\Scripts\python.exe" -m pip install -r "!REQ_FILE!"
        if errorlevel 1 (
            echo 官方源较慢或失败，正在尝试使用清华镜像源重试...
            "%VENV_DIR%\Scripts\python.exe" -m pip install -r "!REQ_FILE!" -i https://pypi.tuna.tsinghua.edu.cn/simple
            if errorlevel 1 (
                echo [错误] 依赖安装失败，请检查网络连接后重试。
                pause
                exit /b 1
            )
        )
    )

    echo !MODE_NAME!> "%MARKER_FILE%"
    echo 环境准备完成！
)

echo.
echo 正在启动 36Pixel的多算法仿色实验室，浏览器将自动打开...
echo （关闭此窗口即可停止服务）
echo.

"%VENV_DIR%\Scripts\python.exe" web_app.py --open
if errorlevel 1 (
    echo [错误] 程序异常退出。
    pause
)
exit /b 0

:FIND_PYTHON
set "PYTHON_BIN="
where py >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_BIN=py -3"
    exit /b 0
)
where python >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_BIN=python"
    exit /b 0
)
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "PYTHON_BIN=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    exit /b 0
)
exit /b 1
