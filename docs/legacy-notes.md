# 停车场智能车牌识别

---

> 本文档记录重构前的实现和兼容性背景。当前项目结构、安装方法与算法说明
> 以根目录 `README.md` 为准；根目录 `main.py` 现在只负责启动应用。

## 项目概述

本项目整合了多种车牌检测与识别的方案。主要模块：

- **桌面应用（plate_app/）**：基于 PyQt5 的界面、业务编排、图像绘制和识别服务。
- **MTCNN + STN + LPRNet（License_Plate_Detection_Pytorch-master）**：基于 PyTorch 的两阶段方案（MTCNN 做检测、STN 做变形校正、LPRNet 做识别）。
- **YOLOv8 + PaddleOCR（YOLOV8_and_PaddleOCR.py）**：基于 ultralytics 的目标检测 + PaddleOCR 文字识别的组合实现。
- **YOLOv8 + HyperLPR3（YOLOV8_and_HyperLPR3.py）**：YOLOv8 做车牌定位，结合 HyperLPR 或自定义后处理的识别实现。

项目同时包含若干模型权重与示例数据（`model/`、`License_Plate_Detection_Pytorch-master/LPRNet/weights/`、`车牌识别test/images/` 等）。

---

## 目录结构（摘录）

```python
停车场车牌识别与管理/
├─ main.py                       # GUI 主程序（PyQt）
├─ MTCNN_STN_LPRNet.py           # MTCNN + STN + LPRNet（封装/工具）
├─ YOLOV8_and_PaddleOCR.py       # YOLOv8 + PaddleOCR 示例脚本（可直接运行）
├─ YOLOV8_and_HyperLPR3.py       # YOLOv8 + HyperLPR3（类封装，供 GUI/其它脚本调用）
├─ model/LP_Localization.pt      # 用于定位/校正的模型（示例）
├─ 车牌识别test/                 # 示例图片、测试资源
└─ License_Plate_Detection_Pytorch-master/   # LPRNet + MTCNN 子模块（含训练/测试脚本）
    ├─ LPRNet/
    ├─ MTCNN/
    └─ main.py                   
```

---

## 依赖（快速安装）

项目根目录提供了 `requirements.txt`，推荐先创建虚拟环境再安装：

```
conda create 环境名称 python==3.8 (创建环境)
conda activate 环境名称  （切换环境）
cd 项目目录：  （切换到项目目录下）
pip install -r requirements.txt   (批量安装pthon库)
```

`requirements.txt` 中包含（示例）：

```
ultralytics==8.3.82
opencv-python==4.11.0.86
numpy==1.24.4
matplotlib==3.7.5
pillow==10.4.0
PyQt5==5.15.11
paddlepaddle==3.0.0
paddleocr==2.10.0
pyttsx3==2.99
scikit-learn==1.3.2
```

---

## 快速运行

### (1) GUI（推荐：交互式测试）

```bash
# 在项目根目录下运行
python main.py
```

GUI 支持摄像头/视频/图片输入，并集成了不同的识别方法便于对比。

main.py调用了三种算法（YOLOV8_and_PaddleOCR.py，YOLOV8_and_HyperLPR3.py ，MTCNN_STN_LPRNet.py  ）

### (2) 页面详细介绍：

#### 左侧（功能菜单）：

​						主窗口为车牌检测系统（车牌识别算法主页面），退出系统

#### 中间（控制面板）：

​						可以调用不同的算法进行图片，视频和摄像头实时画面识别车牌号，下方附有算法的检测次数和准确率

#### 右侧（检测区域）：

​						展示图片，视频和摄像头实时画面下的车牌定位效果，展示矫正后的车牌，以及展示识别到的车牌号和车牌类型

---

## 模型文件说明（仓库中已有）

- `model/LP_Localization.pt` （用于车牌定位）。
- `License_Plate_Detection_Pytorch-master/LPRNet/weights/*.pth` — LPRNet/STN 的权重文件（包含训练好的模型）。

---

## 开发者说明（代码逻辑要点）

- `main.py`（根目录）负责 GUI 展示、不同方法的切换以及视频流处理。程序中使用 PyQt5 进行界面构建
- `MTCNN_STN_LPRNet.py` 封装了基于 MTCNN 的车牌定位、STN 的校正以及 LPRNet 的识别函数（包含 `LicensePlateDetector` 或类似类）。
- `YOLOV8_and_PaddleOCR.py` 使用 `ultralytics` 调用 YOLOv8 做检测，之后调用 `paddleocr` 做文字识别，封装为 `LicensePlatePaddleOCR` 类并提供脚本入口。
- `YOLOV8_and_HyperLPR3.py` 提供 `LicensePlateDetector` 类，用于在检测后做更复杂的图像预处理与识别策略（可能包含形态学/透视校正/后处理）。
- `License_Plate_Detection_Pytorch-master/` 是一个较为独立的子模块，包含 LPRNet 的详细实现、训练与测试脚本。


---

## 跨平台运行说明（Windows / macOS）

本项目已完成跨平台适配，Windows 与 macOS 均可直接运行测试：

- **字体**：Windows 自动使用「微软雅黑」，macOS 自动使用「苹方」，无需手动改代码。
- **摄像头**：Windows 优先使用 DSHOW 后端，macOS 优先使用 AVFoundation 后端，避免黑屏/打不开。
- **中文路径**：图片/视频读取已兼容中文路径（`cv2.imread` 在 Windows 上对中文路径会失败，已改用 `np.fromfile + imdecode`）。
- **计算设备**：MTCNN + STN + LPRNet 会自动选择 CUDA（NVIDIA 显卡）→ MPS（Apple Silicon）→ CPU。

### 三种算法的平台差异

| 算法 | Windows | macOS |
|------|---------|-------|
| YOLOv8 + PaddleOCR | ✅ 正常（PaddleOCR 支持 GPU） | ✅ 正常（PaddleOCR 只能 CPU，识别约 0.3~4 秒） |
| YOLOv8 + HyperLPR3 | ✅ 正常（缺 `hyperlpr3` 时会自动 pip 安装） | ⚠️ 仅定位（`hyperlpr3` 通常无法在 Apple Silicon 安装，已降级为“只画定位框、不识别文字”，不会卡死或报错） |
| MTCNN + STN + LPRNet | ✅ 正常（CUDA 加速） | ✅ 正常（MPS 加速） |

### 环境安装

- Windows：`conda create -n 车牌 python=3.8`，然后 `pip install -r requirements.txt`。
- macOS（Apple Silicon）：建议 Python 3.10。本机已验证可用环境：`conda` 的 `car` 环境（路径 `/Users/a1/anaconda3/envs/car/bin/python`）。

### 性能说明

- 主窗口背景动画已从“每 50ms 重建样式表”改为静态渐变——旧实现会让整个界面（按钮、文件对话框）越来越卡，这是之前“连续测试卡顿”的根因。
- 识别本身在 macOS 上偏慢是正常现象：PaddleOCR / MTCNN 在 Apple Silicon 上没有完整 GPU 加速，单张约 0.3~5 秒。

### 本次改善清单

1. 移除主窗口流动背景动画（消除界面卡顿）。
2. 跨平台字体自动切换。
3. 跨平台摄像头后端自动选择。
4. 图片/视频中文路径读取兼容。
5. `hyperlpr3` 在 macOS 上的降级处理（不再卡在自动 pip 安装、不再崩溃）。
6. MTCNN/LPRNet 支持 Apple Silicon 的 MPS 加速。
7. 删除识别流程里约 39 条「调试信息」print（stdout 刷屏会拖慢界面，也影响可读性）。
8. 摄像头实时识别加节流：不再每帧都跑完整识别，识别耗时较长时新帧直接复用上一次结果，避免 QTimer 事件排队叠加导致界面越来越卡。
9. 清理 Qt 不支持的 `box-shadow` QSS 属性（消除启动时的 Unknown property 警告）。
10. 识别到车牌后，在原图的车牌框上方绘制「黄色底色 + 黑色文字」的车牌信息标签（车牌号 + 类型），与硬件端项目的显示效果一致。

原始代码完整备份在 `_backup_before_improve_20261206/`。
