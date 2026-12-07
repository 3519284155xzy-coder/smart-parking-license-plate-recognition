# 智能停车场车牌识别系统

[![Quality](https://github.com/3519284155xzy-coder/smart-parking-license-plate-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/3519284155xzy-coder/smart-parking-license-plate-recognition/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8)

一款面向学习、演示和科研实验的中文车牌检测与识别桌面应用。项目集成
YOLOv8、PaddleOCR、HyperLPR3、MTCNN、STN 与 LPRNet，支持图片、视频和
摄像头输入，并提供可切换的识别方案。

> 本项目用于学习、演示与研究。采集、存储、展示或分享车牌图片前，请确认
> 当地的隐私、数据保护和场所管理要求，并获得必要授权。

## 界面预览

![系统主界面](docs/images/main-interface.png)

界面从左到右依次提供功能菜单、检测控制与算法选择，以及原始画面、车牌预览
和识别结果。检测框、车牌信息标签与结果卡片会同步更新。

## 项目亮点

- **三种识别方案**：可在同一界面中切换 YOLOv8 + PaddleOCR、YOLOv8 +
  HyperLPR3、MTCNN + STN + LPRNet。
- **多种输入源**：支持本地图片、视频文件和实时摄像头画面。
- **完整结果展示**：同时显示原始画面、车牌定位框、校正后的车牌、车牌号码
  和车牌类型。
- **标签自适应绘制**：车牌号与类型以高对比度标签显示，字号随画面和车牌框
  自动调整，并避免标签越出图像边界。
- **模型延迟加载**：应用启动时不加载大型识别模型，只有开始识别后才初始化
  对应后端，缩短界面启动时间。
- **跨平台处理**：适配 Windows、macOS 和 Linux 的字体、图片路径与摄像头
  后端，并处理中文路径读取问题。
- **实时流优化**：摄像头识别采用节流和结果复用，避免模型处理较慢时积累
  UI 事件。
- **可验证的工程结构**：提供算法适配层、单元测试、GitHub Actions、忽略规则
  和贡献指南。

## 功能概览

| 功能 | 说明 |
| --- | --- |
| 图片识别 | 选择本地图片，定位车牌并识别号码与类型 |
| 视频识别 | 逐帧处理本地视频并展示识别结果 |
| 摄像头识别 | 调用本机摄像头进行实时检测和识别 |
| 算法切换 | 在三种检测/识别方案之间切换 |
| 车牌校正 | 对倾斜或透视变形车牌进行裁剪与校正 |
| 结果统计 | 显示检测次数和当前会话识别成功率 |
| 摄像头切换 | 自动尝试其他可用摄像头索引 |
| 中文路径 | 兼容 Windows 等平台上的中文图片路径 |

## 算法方案

| 方案 | 检测 / 识别组件 | 适用场景 | 环境说明 |
| --- | --- | --- | --- |
| YOLOv8 + PaddleOCR | YOLOv8 定位，PaddleOCR 识别文字 | 通用图片与视频演示 | 需要 Ultralytics、PaddlePaddle、PaddleOCR |
| YOLOv8 + HyperLPR3 | YOLOv8 定位，HyperLPR3 识别 | 对中文车牌识别流程进行对比实验 | HyperLPR3 为可选依赖；不支持时可降级为仅定位 |
| MTCNN + STN + LPRNet | MTCNN 定位，STN 校正，LPRNet 识别 | 展示检测、校正、识别三阶段流程 | 需要 PyTorch、MTCNN 和 LPRNet 权重 |

三套后端对外的返回结果会由算法适配层统一为：

```text
(车牌图像路径, 车牌号码, 检测框坐标, 车牌类型)
```

因此 GUI 不需要为每个算法分别编写不同的结果解析分支。

### 识别效果

![车牌识别结果示例](docs/images/recognition-result.png)

上图为使用项目自带样例运行 YOLOv8 + PaddleOCR 得到的实际结果，包含车牌
定位与信息标注、校正后的车牌区域，以及车牌号码和类型。

## 技术栈

| 分类 | 技术 |
| --- | --- |
| 桌面界面 | PyQt5 |
| 图像处理 | OpenCV、NumPy、Pillow |
| 目标检测 | Ultralytics YOLOv8 |
| 文字识别 | PaddleOCR、HyperLPR3、LPRNet |
| 深度学习 | PyTorch |
| 算法校正 | MTCNN、STN、透视变换、轮廓检测 |
| 自动化检查 | GitHub Actions、`unittest`、`compileall` |

## 代码架构

界面、识别调度和算法实现已经分层，避免将图片、视频、摄像头和绘图逻辑继续
堆积在单一文件中。

| 层级 | 模块 | 职责 |
| --- | --- | --- |
| 应用入口 | `main.py` | 初始化 Qt 应用并启动主窗口 |
| 主窗口 | `plate_app/ui/main_window.py` | 页面导航与窗口生命周期 |
| 业务页面 | `plate_app/license_plate_page.py` | 图片、视频和摄像头工作流编排 |
| 界面组件 | `plate_app/ui/components.py` | 控件创建、布局和信号连接 |
| 界面样式 | `plate_app/ui/styles.py` | 集中维护 QSS 样式 |
| 图像绘制 | `plate_app/ui/rendering.py` | 检测框、车牌标签和 OpenCV/Qt 图像转换 |
| 摄像头服务 | `plate_app/services/camera.py` | 跨平台打开与切换摄像头 |
| 识别服务 | `plate_app/services/recognition.py` | 统一图片、视频和摄像头帧的算法调用 |
| 结果工具 | `plate_app/result_utils.py` | 统一旧接口结果格式和失败消息判断 |
| 算法实现 | 根目录三个算法模块 | YOLO、OCR、MTCNN、STN、LPRNet 具体实现 |

`plate_app/window.py` 保留为兼容导出入口。已有代码可以继续从该模块导入
`MainApplication` 和 `LicensePlateDetectionApp`，但新代码应直接引用对应的
UI 或业务模块。

## 处理流程

```mermaid
flowchart LR
    A[图片 / 视频 / 摄像头] --> B[PyQt5 主界面]
    B --> C[算法适配层]
    C --> D[YOLOv8 + PaddleOCR]
    C --> E[YOLOv8 + HyperLPR3]
    C --> F[MTCNN + STN + LPRNet]
    D --> G[车牌定位与字符识别]
    E --> G
    F --> G
    G --> H[车牌裁剪 / 透视校正]
    H --> I[车牌号码、类型与定位框]
    I --> J[界面展示与检测统计]
```

## 项目结构

```text
.
├── main.py                                  # 极简应用入口
├── plate_app/
│   ├── license_plate_page.py                # 图片/视频/摄像头工作流
│   ├── algorithms.py                        # 算法选择与结果协议适配
│   ├── config.py                            # 字体、路径等全局配置
│   ├── result_utils.py                      # 纯结果格式与状态判断工具
│   ├── services/
│   │   ├── camera.py                        # 跨平台摄像头服务
│   │   └── recognition.py                   # 识别会话与统一结果适配
│   ├── ui/
│   │   ├── components.py                    # 页面控件与布局
│   │   ├── main_window.py                   # 主窗口与导航
│   │   ├── rendering.py                     # 检测框、标签和图像显示
│   │   └── styles.py                        # 集中维护的 QSS 样式
│   └── window.py                            # 兼容导出入口
├── YOLOV8_and_PaddleOCR.py                  # YOLOv8 + PaddleOCR 实现
├── YOLOV8_and_HyperLPR3.py                  # YOLOv8 + HyperLPR3 实现
├── MTCNN_STN_LPRNet.py                      # MTCNN + STN + LPRNet 封装
├── License_Plate_Detection_Pytorch-master/  # 上游 MTCNN/LPRNet 实现及权重
├── model/
│   └── LP_Localization.pt                   # YOLO 车牌定位模型
├── project_utils.py                         # 图片读取与临时文件工具
├── SimHei.ttf                               # 中文标签字体
├── tests/
│   ├── test_algorithm_adapter.py            # 算法兼容层单元测试
│   └── test_result_utils.py                 # 结果处理纯函数测试
├── docs/
│   ├── images/
│   │   ├── main-interface.png                # 系统主界面截图
│   │   └── recognition-result.png            # 识别效果示例
│   └── legacy-notes.md                      # 历史实现与适配说明
├── .github/workflows/ci.yml                 # GitHub Actions 快速检查
├── requirements.txt                         # 运行时依赖
├── requirements-dev.txt                     # 本地开发工具
├── pyproject.toml                           # 项目与 Ruff 配置
├── NOTICE.md                                # 第三方代码与素材说明
└── CONTRIBUTING.md                          # 贡献与验证约定
```

## 环境要求

- Python 3.10（推荐）
- pip
- 支持 PyQt5 的桌面环境
- 建议至少 4 GB 可用内存；使用深度学习后端时建议 8 GB 以上
- 摄像头功能需要设备及系统摄像头权限

PyTorch 包需要根据操作系统和硬件选择 CPU、CUDA 或 macOS 对应版本。如果
`pip install` 没有安装到合适版本，请先参考
[PyTorch 官方安装页](https://pytorch.org/get-started/locally/)。

## 安装

### 1. 获取项目

```bash
git clone https://github.com/3519284155xzy-coder/smart-parking-license-plate-recognition.git
cd smart-parking-license-plate-recognition
```

也可以从 GitHub 页面下载 ZIP 后解压，并进入项目根目录。

### 2. 创建虚拟环境

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. 安装依赖

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如需使用 YOLOv8 + HyperLPR3，请根据平台支持情况另行安装 `hyperlpr3`：

```bash
python -m pip install hyperlpr3
```

HyperLPR3 在部分平台或 Python 版本上可能没有可用安装包。此时应用会降级为
仅执行车牌定位，不会阻塞图片、视频或摄像头界面启动。

## 运行

确保当前终端位于项目根目录，然后执行：

```bash
python main.py
```

典型使用流程：

1. 在“检测算法选择”中选择一种方案。
2. 选择“图片检测”“视频检测”或“实时检测”中的操作。
3. 在检测区域查看原始画面、车牌定位框和校正后的车牌。
4. 在界面底部查看识别到的车牌号、车牌类型和会话统计。

项目自带示例素材位于：

```text
车牌识别test/images/
车牌识别test/vedio/
```

运行 MTCNN + STN + LPRNet 时，请保留
`License_Plate_Detection_Pytorch-master/` 及其中的权重文件。使用 YOLO
定位时，请保留 `model/LP_Localization.pt`。

## 输出说明

检测完成后，界面会展示：

| 输出 | 含义 |
| --- | --- |
| 原始检测画面 | 输入图片、视频帧或摄像头画面，并叠加车牌定位框 |
| 车牌信息标签 | 在车牌附近显示车牌号码和车牌类型 |
| 车牌预览 | 裁剪或校正后的车牌区域 |
| 车牌号码 | 后端识别出的最终文本 |
| 车牌类型 | 蓝牌、绿牌、黄牌或未知 |
| 检测统计 | 当前会话的检测次数与成功率 |

## 开发与验证

提交代码前建议执行以下检查：

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

可选静态检查：

```bash
python -m pip install -r requirements-dev.txt
ruff check .
```

项目中的 GitHub Actions 会在每次 `push` 和 Pull Request 时执行：

1. 使用 Python 3.10 检出代码。
2. 编译检查全部 Python 文件。
3. 使用 Ruff 检查应用代码风格和导入顺序。
4. 运行不依赖大型模型的结果适配层单元测试。

CI 当前定位为快速检查，不会下载模型或在 CI 中运行完整推理。

## 常见问题

### 启动时报 `No module named 'PyQt5'`

确认已经激活正确的虚拟环境并安装依赖：

```bash
python -m pip install -r requirements.txt
```

### 安装 PyTorch 失败或速度很慢

先根据操作系统和显卡环境，从 PyTorch 官方页面选择对应安装命令，然后重新
执行项目依赖安装。

### HyperLPR3 显示不可用

该后端是可选组件。在不支持的平台上，程序会保留车牌定位能力并跳过文字识别。
这是预期的降级行为，不影响另外两种算法启动。

### 摄像头无法打开或显示黑屏

- 检查系统是否允许应用访问摄像头。
- 尝试点击“切换摄像头”。
- 关闭其他正在占用摄像头的软件。
- 若摄像头索引变化，可重新启动应用后再次尝试。

### 中文路径图片无法读取

项目中的图片读取工具会处理中文路径。若使用自定义脚本，请调用
`project_utils.read_image()`，不要直接依赖 `cv2.imread()`。

### 实时识别速度较慢

推理速度取决于 CPU、GPU、输入分辨率和所选算法。应用会限制摄像头识别频率，
并在识别期间复用最近一次结果，以保持界面响应。

### 找不到模型或权重文件

确认下载的是完整仓库，而不是只下载了部分源码。以下文件需要保留：

```text
model/LP_Localization.pt
License_Plate_Detection_Pytorch-master/LPRNet/weights/
License_Plate_Detection_Pytorch-master/MTCNN/weights/
```

## 数据与隐私

- 不要提交真实场景的敏感车牌图片、监控视频或个人身份信息。
- 若仓库面向公开访问，请在上传前确认示例素材和模型权重的再分发权限。
- 应用运行过程中生成的临时图片会由工具函数清理。
- 不要把账号密码、访问 Token 或 `.env` 文件提交到仓库。

## 已知限制

- 识别效果受光照、模糊、遮挡、拍摄角度和车牌尺寸影响。
- 不同算法对操作系统、硬件和依赖版本的兼容性不同。
- 当前界面主要面向演示和单次识别流程，不等同于生产级停车场收费系统。
- 仓库未提供经过独立测试的统一准确率指标；结果会随数据集和环境变化。

## 后续可扩展方向

- 增加批量图片测试和准确率报告。
- 增加结果导出、历史记录与数据库接口。
- 增加 PyInstaller 等桌面安装包构建流程。
- 增加 Docker 化推理服务或 Web API。
- 为不同识别后端补充更完整的集成测试。

## 贡献

欢迎提交问题、改进建议和 Pull Request。提交前请阅读
[CONTRIBUTING.md](CONTRIBUTING.md)，并保持算法模块的兼容接口不变。

## 第三方声明与许可证

本仓库根目录目前未声明项目级开源许可证。在添加许可证之前，请不要默认认为
项目代码可以不受限制地复制或再分发。

`License_Plate_Detection_Pytorch-master/`、模型权重、示例图片和视频可能受
各自上游作者的使用条款约束。详情请阅读 [NOTICE.md](NOTICE.md)；对外发布
或商业使用前应单独核验授权。

## 致谢

- MTCNN + STN + LPRNet 参考上游
  `License_Plate_Detection_Pytorch-master/` 实现。
- 车牌定位使用 [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO。
- 文字识别可使用 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
  或 [HyperLPR3](https://github.com/szad670401/HyperLPR)。
