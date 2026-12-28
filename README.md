# 36Pixel · 多算法仿色实验室

> **不是普通套固定 LUT 调色，而是基于 GitHub 热门开源神经网络与最优传输算法，实时读取参考图的色彩风格与影调结构，迁移到你的图片上，真正做到多素材风格高度一致。**

**作者**：bilibili `ii_mk2` ｜ 小红书 `ii`

---

## 为什么不同于普通“套 LUT / 套滤镜”？

普通 LUT 是写死的固定颜色映射，换一张光影或曝光不同的原图直接套用极易翻车（高光过曝、暗部发灰、人脸偏绿）。  
**多算法仿色实验室** 会同时分析你的**原图**与**参考图**，动态学习专属色彩迁移模型：
- **读图学风格**：自动提取参考图的阴影 / 中灰 / 高光三区影调、色彩分布与语义对应关系，让成片与参考图保持高度一致的视觉气质；
- **反向生成 3D LUT**：不仅直接渲染原始高清成片（PNG / JPG），还能将 AI 学到的专属风格一键导出为行业标准 **`.cube` 3D LUT**，直接导入 Lightroom、达芬奇、剪映、Premiere 批量复用。

---

## 核心亮点

### 1. 精选 15 种 GitHub 热门开源与深度学习算法（支持一键全算法画廊对比）
- **深度学习 / 神经 LUT 路线（PyTorch 本地 GPU 加速：Mac Apple MPS / Windows NVIDIA CUDA）**
  - **NILUT 神经隐式 3D LUT（默认推荐）**（参考 [mv-lab/nilut](https://github.com/mv-lab/nilut)）：在本地 GPU 上实时训练神经隐式 LUT，联合优化深度感知风格损失与三区影调分布，带严格单调递增与平滑约束，杜绝高光反相与色带，原生导出 `.cube`。
  - **人脸 / 背景双区独立仿色**：原图人脸单独学习参考图肤色，原图背景单独学习参考图环境色调，互不串色。
  - **深度语义对应局部仿色**（参考 [hmmlillian/Neural-Color-Transfer](https://github.com/hmmlillian/Neural-Color-Transfer)）：基于预训练深度特征自动实现天空对天空、植被对植被、主体对主体的局部色彩匹配，并用引导滤波保持照片锐度。
  - **DeepLabV3 语义分割 + 中性域仿色**（融合 [Jinwon-Ko/CanonCGT](https://github.com/Jinwon-Ko/CanonCGT) 思想）：先剥离原图自带偏色归一化至中性底片，再分离前景主体与背景独立迁移。
  - **神经三区影调 Lift/Gamma/Gain**（参考 [HuiZeng/Image-Adaptive-3DLUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT)）：电影级可微分三色轮 + 3×3 色彩矩阵 + S 曲线联合优化。
- **经典最优传输与数学统计路线**
  - **Oklab Sliced OT (IDT)**：在感知均匀的 Oklab 空间执行切片最优传输。
  - **[hahnec/color-matcher](https://github.com/hahnec/color-matcher)**：`MKL`、`MVGD`、`Reinhard`、`HM`、`HM-MKL-HM`、`HM-MVGD-HM`。
  - **[PythonOT/POT](https://github.com/PythonOT/POT)**：`EMD`（精确最优传输）、`Sinkhorn`（熵正则 OT）、`LinearOT`（高斯线性 OT）。

### 2. Google MediaPipe 高精度 AI 人像蒙版：脸部管脸部，背景管背景
- 内置离线 **MediaPipe Multiclass Selfie Segmenter** 多类人像分割模型，不依赖固定肤色阈值（歪头、侧脸、冷白皮、逆光、偏色光下依然精准）；
- 支持一键切换 **「人脸 / 皮肤」** 与 **「整个人物主体」** 双模式；
- 背景可 100% 吃满参考图强烈氛围，人脸/人物可独立调节仿色强度（默认 `60%`）、冷暖气色与曝光亮度；
- 内置**柔和羽化蒙版画笔**：支持手绘添加 / 橡皮擦除、实时圆形大小光标、滑块 / 鼠标滚轮 / `[` `]` 快捷键调大小与一键重置 AI 蒙版。

### 3. 摄影后期级防翻车细节
- **自动跳过死黑 / 死白区（默认开启）**：拟合时自动剔除电影黑边与白色相框，输出时平滑保留原图纯黑纯白不被染脏；
- **多视图实时对比**：支持滑块分屏对比、三联对比、仅看成片、按住对比原图、一键 15 算法画廊对比，以及右上角「重置所有调整」；
- **100% 本地离线运行**：所有 AI 模型权重与推理完全在本地电脑完成，照片不上传云端。

---

## 安装与使用

### 1. macOS（Apple Silicon M1/M2/M3/M4，免 Python 离线版）
- 解压 `dist/36Pixel的多算法仿色实验室_macOS_arm64_免Python离线版.zip`，双击 **`36Pixel的多算法仿色实验室.app`** 即可自动打开浏览器使用。
- 首次打开若 macOS 提示“无法验证开发者”，只需**右键应用 → 点击「打开」**即可。

### 2. Windows（支持 NVIDIA CUDA GPU 自动加速）
- **便携一键版**：解压 `dist/36Pixel的多算法仿色实验室_Windows_便携版.zip`（已内置全部 3 个离线 AI 模型），双击 **`启动_36Pixel_Windows.bat`**：
  - 未安装 Python 时会自动调用 Windows 自带 `winget` 安装 Python 3.11；
  - 自动检测 `nvidia-smi`，有 NVIDIA 独立显卡自动安装 **CUDA 12.4 GPU 加速版 PyTorch**，无独显自动使用 CPU 版；
  - 完成后自动弹出浏览器。
- **生成纯免 Python 独立 `.exe`**：
  - 在 Windows 上双击 `打包_Windows_EXE.bat` 本地构建；
  - 或推送到 GitHub 后运行 `.github/workflows/build-desktop.yml` 自动产出 `macOS .app` + `Windows .exe` 双端离线包。

### 3. 开发者命令行启动
```bash
pip3 install -r requirements.txt
python3 web_app.py --open
```

---

## 项目结构
- `web_app.py` / `desktop_launcher.py`：本地 Web 服务与桌面应用启动入口
- `web/index.html` / `web/logo.png`：Google Gemini 暗色风格 Web 工作台界面与品牌 Logo
- `dl_algorithms.py`：PyTorch 深度学习仿色引擎（NILUT / 语义对应 / DeepLabV3 中性域 / 神经三区影调 / MediaPipe 双模式人像蒙版）
- `algorithms.py`：15 种算法统一注册表、人脸/背景分离调色与 3D LUT 蒸馏
- `lut_engine.py` / `color_space.py`：Oklab 色彩空间、切片最优传输、`.cube` 导出与死黑/死白边框保护
- `build_app.py` / `.github/workflows/build-desktop.yml`：跨平台免 Python 离线应用打包脚本与 CI 构建配置
