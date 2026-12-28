#!/bin/bash
set -e

# 切换到脚本所在目录（支持中文与空格路径）
cd "$(dirname "$0")"

echo "=================================================="
echo "  Prism多算法 3D LUT仿色实验室 (macOS 启动器)"
echo "=================================================="

# 查找 Python 3
PYTHON_BIN=""
for cand in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$cand")"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "[错误] 未检测到 Python 3。"
  echo "请先安装 Python 3（推荐访问 https://www.python.org/downloads/ 或运行 brew install python）。"
  read -r -p "按回车键退出..."
  exit 1
fi

VENV_DIR=".venv"
MARKER_FILE="$VENV_DIR/.installed_mode"

if [ ! -f "$MARKER_FILE" ]; then
  echo ""
  echo "首次运行，正在准备独立 Python 环境（不会影响系统其他程序）..."
  echo "请选择安装模式："
  echo "  [1] 完整版（16 种算法，含 PyTorch 深度学习 + Apple MPS 加速，推荐）"
  echo "  [2] 轻量极速版（12 种传统/最优传输算法，下载小、安装快）"
  echo ""
  read -r -p "请输入 1 或 2（默认 1）: " MODE_CHOICE
  MODE_CHOICE="${MODE_CHOICE:-1}"

  if [ ! -d "$VENV_DIR" ]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  "$VENV_DIR/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true

  if [ "$MODE_CHOICE" = "2" ]; then
    REQ_FILE="requirements-lite.txt"
    MODE_NAME="lite"
  else
    REQ_FILE="requirements.txt"
    MODE_NAME="full"
  fi

  echo "正在安装依赖（$REQ_FILE），首次安装请耐心等待..."
  if ! "$VENV_DIR/bin/python" -m pip install -r "$REQ_FILE"; then
    echo "官方源较慢或失败，正在尝试使用清华镜像源重试..."
    "$VENV_DIR/bin/python" -m pip install -r "$REQ_FILE" -i https://pypi.tuna.tsinghua.edu.cn/simple
  fi

  echo "$MODE_NAME" > "$MARKER_FILE"
  echo "环境准备完成！"
fi

echo ""
echo "正在启动 Prism多算法 3D LUT仿色实验室，浏览器将自动打开..."
echo "（关闭此终端窗口即可停止服务）"
echo ""

"$VENV_DIR/bin/python" web_app.py --open
