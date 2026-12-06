# 停车场智能车牌识别

桌面端车牌检测与识别演示系统，提供三种可切换方案：YOLOv8 +
PaddleOCR、YOLOv8 + HyperLPR3、MTCNN + STN + LPRNet。界面支持图片、
视频和摄像头输入，并展示定位框、裁剪/校正后的车牌和识别结果。

> 本项目用于学习、演示与研究。请在采集、存储或分享车牌信息前确认当地的
> 隐私、数据保护和场所管理要求。

## 特性

- 惰性加载算法：启动界面时不加载大模型，选择识别操作后才加载对应后端。
- 跨平台处理：Windows/macOS/Linux 字体与摄像头后端适配，中文图片路径可读。
- 三套算法统一结果协议：GUI 不依赖某一个后端的返回值数量。
- 摄像头识别节流与识别文本防抖，避免模型慢时积累 UI 事件。
- GitHub 就绪：忽略规则、快速 CI、兼容层单元测试和贡献指南齐备。

## 项目结构

```text
.
├── main.py                         # 极简应用入口
├── plate_app/
│   ├── window.py                   # PyQt 界面与交互编排
│   ├── algorithms.py               # 算法选择与旧接口适配
│   └── config.py                   # 跨平台 UI 配置
├── project_utils.py                # 图像路径与安全临时文件工具
├── YOLOV8_and_PaddleOCR.py         # 算法一
├── YOLOV8_and_HyperLPR3.py         # 算法二
├── MTCNN_STN_LPRNet.py             # 算法三封装
├── model/                          # YOLO 定位模型
├── License_Plate_Detection_Pytorch-master/ # MTCNN/LPRNet 上游实现与权重
├── 车牌识别test/                    # 本地演示素材
├── tests/                          # 不加载模型的快速测试
└── .github/workflows/ci.yml        # GitHub Actions 快速检查
```

## 环境与安装

建议使用 Python 3.10 和独立虚拟环境。PyTorch 的具体安装命令会因
Windows/CUDA、macOS Apple Silicon 和 CPU 环境而不同；若 `pip install` 未能
选择合适的包，请先按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)
安装 PyTorch，再安装本项目依赖。

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`HyperLPR3` 是可选后端。在 Windows 上，应用会在缺失时尝试安装；在 macOS
Apple Silicon 等不受支持环境中会安全降级为仅定位，不会阻塞程序启动。

## 运行

在项目根目录执行：

```bash
python main.py
```

在界面中选择算法，然后选择图片、视频或开启摄像头。项目内示例图片位于
`车牌识别test/images/`。MTCNN + STN + LPRNet 需要保留
`License_Plate_Detection_Pytorch-master/` 及其权重目录；YOLO 路径需要保留
`model/LP_Localization.pt`。

## 开发与验证

以下检查不会加载大模型，适合每次提交前执行：

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

可选静态检查：

```bash
python -m pip install -r requirements-dev.txt
ruff check .
```

## 上传 GitHub 前检查

1. 确认不含真实车牌、监控视频、账号密钥或未获授权的数据。
2. 阅读 [NOTICE.md](NOTICE.md)，核验上游代码、模型和数据的授权。
3. 为你自己的新增代码选择并加入合适的许可证；当前项目未擅自指定许可证。
4. 执行上方验证命令后，再初始化并推送仓库。

```bash
git init
git add .
git commit -m "feat: professionalize plate recognition app"
git branch -M main
# 在 GitHub 创建空仓库后：
git remote add origin <你的仓库地址>
git push -u origin main
```

## 致谢

- 上游 MTCNN + STN + LPRNet 实现位于
  `License_Plate_Detection_Pytorch-master/`。
- 车牌定位使用 Ultralytics YOLO，文字识别可使用 PaddleOCR 或 HyperLPR3。

详细的协作约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。
