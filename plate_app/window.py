from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox,
                             QGroupBox, QSplitter, QStackedWidget, QFrame)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
import cv2
import numpy as np
import os
import time

from plate_app.algorithms import get_algorithm_module, recognize_image
from plate_app.config import IS_MACOS, IS_WINDOWS, PLATE_LABEL_FONT_PATH, app_font
from project_utils import read_image, remove_file, write_temporary_image

def open_camera(index):
    """跨平台打开摄像头：Windows 优先 DSHOW，macOS 优先 AVFoundation。"""
    if IS_WINDOWS:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif IS_MACOS:
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def imread_unicode(path):
    """读取图片，兼容中文路径（Windows 下 cv2.imread 对中文路径会失败）。"""
    return read_image(path)


class MainApplication(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("车牌识别基础赛系统")
        self.setGeometry(100, 100, 1200, 780)
        self.setMinimumSize(800, 500)  # 设置最小尺寸，防止窗口过小

        self.initUI()
        self._apply_static_background()

    def _apply_static_background(self):
        """静态背景：只在启动时设置一次。

        原来的“流动背景”每 50ms 用 setStyleSheet 重建一次渐变，
        会让 Qt 反复重算整个窗口样式并重绘，导致按钮、文件对话框等所有交互明显卡顿，
        因此改为静态渐变。
        """
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #E8F4FD, stop:0.5 #64B5F6, stop:1 #E8F4FD);
            }
        """)

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        # 移除局部背景设置，使用整体流动背景
        self.main_widget = main_widget

        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

        # ========== 左侧功能列表 ==========
        left_panel = QFrame()
        left_panel.setFrameShape(QFrame.StyledPanel)
        left_panel.setMinimumWidth(200)
        left_panel.setMaximumWidth(300)

        left_layout = QVBoxLayout()
        left_panel.setLayout(left_layout)

        title_label = QLabel("功能菜单")
        title_label.setFont(app_font(16, bold=True))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; padding: 15px 0;")
        left_layout.addWidget(title_label)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        left_layout.addWidget(line)

        self.function_buttons = []
        functions = [
            ("车牌检测系统", ""),
            ("退出系统", "")
        ]

        for text, icon_path in functions:
            btn = QPushButton(text)
            btn.setFont(app_font(14))
            btn.setFixedHeight(100)
            btn.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #FF6B35, stop:0.5 #E55A2B, stop:1 #D1451E);
                    color: white;
                    border: none;
                    border-radius: 15px;
                    padding: 15px;
                    margin: 8px;
                    text-align: center;
                    font-weight: bold;
                    border: 2px solid #B73E1A;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #FF8A65, stop:0.5 #FF6B35, stop:1 #E55A2B);
                    border: 2px solid #FF8A65;
                }
                QPushButton:pressed {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #E55A2B, stop:0.5 #D1451E, stop:1 #B73E1A);
                    border: 2px solid #D1451E;
                }
            """)
            self.function_buttons.append(btn)
            left_layout.addWidget(btn)

        left_layout.setSpacing(5)
        left_layout.addStretch(1)

        for i, btn in enumerate(self.function_buttons):
            btn.clicked.connect(lambda checked, index=i: self.change_function(index))

        main_layout.addWidget(left_panel)

        # ========== 右侧功能区域 ==========
        self.stacked_widget = QStackedWidget()
        main_layout.addWidget(self.stacked_widget, 1)

        self.license_plate_detection = LicensePlateDetectionApp()
        self.exit_page = ExitApp()

        self.stacked_widget.addWidget(self.license_plate_detection)
        self.stacked_widget.addWidget(self.exit_page)

        self.change_function(0)

    def change_function(self, index):
        self.stacked_widget.setCurrentIndex(index)

        for i, btn in enumerate(self.function_buttons):
            if i == index:
                btn.setStyleSheet("""
                    QPushButton {
                        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                            stop:0 #D1451E, stop:0.5 #B73E1A, stop:1 #8B2E1A);
                        color: white;
                        border: 2px solid #8B2E1A;
                        border-radius: 15px;
                        padding: 15px;
                        margin: 8px;
                        text-align: center;
                        font-weight: bold;
                    }
                """)
            else:
                btn.setStyleSheet("""
                    QPushButton {
                        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                            stop:0 #FF6B35, stop:0.5 #E55A2B, stop:1 #D1451E);
                        color: white;
                        border: 2px solid #B73E1A;
                        border-radius: 15px;
                        padding: 15px;
                        margin: 8px;
                        text-align: center;
                        font-weight: bold;
                    }
                    QPushButton:hover {
                        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                            stop:0 #FF8A65, stop:0.5 #FF6B35, stop:1 #E55A2B);
                        border: 2px solid #FF8A65;
                    }
                    QPushButton:pressed {
                        background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                            stop:0 #E55A2B, stop:0.5 #D1451E, stop:1 #B73E1A);
                        border: 2px solid #D1451E;
                    }
                """)

        if index == 1:
            self.close()


class LicensePlateDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.video_path = None
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.gate_status = False
        self.last_plate = ""
        # 文本防抖：连续一致N帧后再更新显示
        self._cand_text = ""
        self._cand_count = 0
        self._display_text = ""
        self._missing_frames = 0

        # 摄像头识别节流：避免每帧都做完整识别。识别耗时较长时，期间到达的新帧
        # 直接复用上一次结果，防止 QTimer 事件排队叠加、UI 越来越卡。
        self._detect_busy = False
        self._last_detect_time = 0.0
        self._detect_interval = 0.5  # 秒，两次识别的最大频率
        self._last_result = (None, "", None, "")

        # 检测统计
        self.detection_count = 0
        self.successful_detections = 0


        # 已移除语音与数据库初始化

        self.initUI()

        # 初始化状态显示
        self.update_status_display()

    def __del__(self):
        return

    def _current_box_color(self):
        """根据当前算法返回BGR颜色。
        第一种(YOLOv8 + PaddleOCR): 绿色
        第二种(YOLOv8 + HyperLPR3): 黄色
        第三种(MTCNN + STN + LPRNet): 红色
        """
        try:
            alg = self.algorithm_combo.currentText()
        except Exception:
            alg = ""
        if alg == "YOLOv8 + HyperLPR3":
            return (0, 255, 255)  # yellow
        if alg == "MTCNN + STN + LPRNet":
            return (0, 0, 255)    # red
        return (0, 255, 0)        # green default

    def _draw_plate_label(self, image, plate_box, plate_text, plate_color=""):
        """在车牌框上方绘制黄色底色的车牌信息标签（黑字黄底）。
        与硬件端项目在车牌上方显示车牌号/类型的效果保持一致。"""
        if image is None or plate_box is None:
            return image
        try:
            x1, y1, x2, y2 = (int(round(float(value))) for value in plate_box)
        except (TypeError, ValueError):
            return image
        overlay_text = (plate_text or "").strip()
        if plate_color and plate_color != "未知":
            overlay_text = f"{overlay_text}  {plate_color}" if overlay_text else plate_color
        if not overlay_text:
            return image

        image_h, image_w = image.shape[:2]
        plate_w = max(1, x2 - x1)
        plate_h = max(1, y2 - y1)
        # 字号跟随图片中的车牌本身，保持略大于车牌字符但不过度遮挡画面。
        font_size = max(
            18,
            min(72, round(max(plate_w * 0.26, plate_h * 0.95))),
        )

        try:
            from PIL import Image, ImageDraw, ImageFont

            if not PLATE_LABEL_FONT_PATH.is_file():
                raise FileNotFoundError(str(PLATE_LABEL_FONT_PATH))

            # 为极窄画面缩小字号，保证标签始终完整落在图像内。
            font = ImageFont.truetype(str(PLATE_LABEL_FONT_PATH), font_size)
            padding_x = max(6, font_size // 3)
            padding_y = max(3, font_size // 6)
            while True:
                text_box = font.getbbox(overlay_text)
                text_w = text_box[2] - text_box[0]
                text_h = text_box[3] - text_box[1]
                label_w = text_w + padding_x * 2
                label_h = text_h + padding_y * 2
                if label_w <= image_w - 4 and label_h <= image_h - 4:
                    break
                if font_size <= 10:
                    raise ValueError("车牌标签超出图像边界")
                font_size -= 1
                font = ImageFont.truetype(str(PLATE_LABEL_FONT_PATH), font_size)
                padding_x = max(6, font_size // 3)
                padding_y = max(3, font_size // 6)

            # 优先以车牌框中心对齐；靠近画面边缘时自动向内收。
            label_left = min(
                max((x1 + x2 - label_w) // 2, 2),
                max(2, image_w - label_w - 2),
            )
            if y1 - label_h - 4 >= 2:
                label_top = y1 - label_h - 4
            else:
                label_top = min(y2 + 4, image_h - label_h - 2)

            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            draw = ImageDraw.Draw(pil_img)
            label_right = label_left + label_w
            label_bottom = label_top + label_h
            draw.rounded_rectangle(
                [(label_left, label_top), (label_right, label_bottom)],
                radius=max(2, font_size // 5),
                fill=(255, 214, 0),
                outline=(35, 35, 35),
                width=max(1, font_size // 40),
            )
            draw.text(
                (label_left + padding_x - text_box[0],
                 label_top + padding_y - text_box[1]),
                overlay_text,
                font=font,
                fill=(0, 0, 0),
            )
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            # 兜底：OpenCV 无法绘制中文，仅显示可安全渲染的英文字符，避免问号。
            fallback_text = overlay_text.encode("ascii", "ignore").decode("ascii").strip()
            font_scale = max(0.65, min(1.2, font_size / 80))
            thickness = max(1, round(font_scale * 2))
            (text_w, text_h), baseline = cv2.getTextSize(
                fallback_text or "plate",
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness,
            )
            label_w = text_w + 12
            label_h = text_h + baseline + 8
            label_left = min(max(x1, 0), max(0, image_w - label_w - 1))
            label_top = y1 - label_h - 4
            if label_top < 0:
                label_top = min(y2 + 4, image_h - label_h - 1)
            label_top = max(0, label_top)
            cv2.rectangle(
                image,
                (label_left, label_top),
                (label_left + label_w, label_top + label_h),
                (0, 214, 255),
                -1,
            )
            if fallback_text:
                cv2.putText(
                    image,
                    fallback_text,
                    (label_left + 6, label_top + 4 + text_h),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )
            return image

    def update_status_display(self):
        """更新状态显示"""
        # 更新检测次数
        self.detection_count_label.setText(f"检测次数: {self.detection_count}")

        # 更新识别成功率
        if self.detection_count > 0:
            success_rate = (self.successful_detections / self.detection_count) * 100
            self.success_rate_label.setText(f"识别成功率: {success_rate:.1f}%")
        else:
            self.success_rate_label.setText("识别成功率: 0%")

        # 更新模型状态
        self.model_status_label.setText("模型状态: 已就绪")
        self.model_status_label.setStyleSheet("color: #27ae60; padding: 5px;")

    def check_plate_in_database(self, plate_number):
        return False

    def speak_plate_info(self, plate_number):
        return

    def initUI(self):
        main_layout = QHBoxLayout()
        self.setLayout(main_layout)

        # 左侧控制面板
        control_panel = QGroupBox("控制面板")

        control_layout = QVBoxLayout()
        control_panel.setLayout(control_layout)
        control_panel.setMinimumWidth(250)
        control_panel.setMaximumWidth(350)

        # 右侧显示区域
        display_panel = QGroupBox("检测区域")

        display_layout = QVBoxLayout()
        display_panel.setLayout(display_layout)

        main_layout.addWidget(control_panel)
        main_layout.addWidget(display_panel, 1)

        # ========== 控制面板内容 ==========
        font = app_font(10)

        # 算法选择
        algorithm_group = QGroupBox("检测算法选择")
        algorithm_group.setStyleSheet("""
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                color: #2c3e50;
                border: 2px solid #3498db;
                border-radius: 12px;
                margin-top: 12px;
                padding-top: 12px;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 rgba(52, 152, 219, 0.08),
                    stop:1 rgba(52, 152, 219, 0.03));
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #3498db,
                    stop:1 #2980b9);
                color: white;
                border-radius: 6px;
                font-weight: bold;
            }
        """)

        algorithm_layout = QVBoxLayout()
        algorithm_layout.setSpacing(6)
        algorithm_layout.setContentsMargins(12, 12, 12, 12)

        # 算法说明标签
        algorithm_desc = QLabel("请选择适合的检测算法进行车牌识别")
        algorithm_desc.setFont(font)
        algorithm_desc.setStyleSheet("""
            color: #7f8c8d;
            font-size: 10px;
            font-style: italic;
            padding: 4px;
            background: rgba(255, 255, 255, 0.8);
            border-radius: 5px;
            border: 1px solid #bdc3c7;
        """)
        algorithm_desc.setAlignment(Qt.AlignCenter)
        algorithm_layout.addWidget(algorithm_desc)

        # 算法选择下拉框
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["YOLOv8 + PaddleOCR", "YOLOv8 + HyperLPR3", "MTCNN + STN + LPRNet"])
        self.algorithm_combo.setStyleSheet("""
            QComboBox {
                border: 2px solid #3498db;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 12px;
                font-weight: bold;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ffffff,
                    stop:1 #f8f9fa);
                min-height: 20px;
                color: #2c3e50;
                text-align: center;
            }
            QComboBox:hover {
                border: 2px solid #2980b9;
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #f8f9fa,
                    stop:1 #e9ecef);
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #3498db;
                margin-right: 5px;
            }
            QComboBox QAbstractItemView {
                border: 2px solid #3498db;
                border-radius: 8px;
                background: white;
                selection-background-color: #3498db;
                selection-color: white;
                padding: 6px;
                font-size: 12px;
            }
            QComboBox QAbstractItemView::item {
                text-align: center;
                padding: 4px;
            }
        """)
        algorithm_layout.addWidget(self.algorithm_combo)



        algorithm_group.setLayout(algorithm_layout)

        # 图片检测
        image_group = QGroupBox("图片检测")
        image_layout = QVBoxLayout()
        image_group.setLayout(image_layout)

        self.image_button = QPushButton("选择图片")
        self.image_button.setFont(font)
        self.image_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #4facfe, stop:1 #00f2fe);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #00f2fe, stop:1 #4facfe);
            }
        """)
        self.image_button.clicked.connect(self.load_image)
        image_layout.addWidget(self.image_button)

        # 视频检测
        video_group = QGroupBox("视频检测")
        video_layout = QVBoxLayout()
        video_group.setLayout(video_layout)

        self.video_button = QPushButton("选择视频")
        self.video_button.setFont(font)
        self.video_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #4CAF50, stop:1 #2E7D32);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2E7D32, stop:1 #4CAF50);
            }
        """)
        self.video_button.clicked.connect(self.load_video)
        video_layout.addWidget(self.video_button)

        # 摄像头检测
        camera_group = QGroupBox("实时检测")
        camera_layout = QVBoxLayout()
        camera_group.setLayout(camera_layout)

        self.camera_button = QPushButton("开启摄像头")
        self.camera_button.setFont(font)
        self.camera_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #FF9800, stop:1 #E65100);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #E65100, stop:1 #FF9800);
            }
        """)
        self.camera_button.clicked.connect(self.toggle_camera)
        camera_layout.addWidget(self.camera_button)

        # 新增：切换摄像头按钮
        self.switch_camera_button = QPushButton("切换摄像头")
        self.switch_camera_button.setFont(font)
        self.switch_camera_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #9C27B0, stop:1 #6A1B9A);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-weight: bold;
                margin-top: 8px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #6A1B9A, stop:1 #9C27B0);
            }
        """)
        self.switch_camera_button.clicked.connect(self.switch_camera)
        camera_layout.addWidget(self.switch_camera_button)



        control_layout.addWidget(algorithm_group)
        control_layout.addWidget(image_group)
        control_layout.addWidget(video_group)
        control_layout.addWidget(camera_group)

        # 系统状态信息
        status_group = QGroupBox("系统状态")
        status_layout = QVBoxLayout()
        status_layout.setSpacing(5)
        status_layout.setContentsMargins(10, 10, 10, 10)
        status_group.setLayout(status_layout)

        # 模型加载状态
        self.model_status_label = QLabel("模型状态: 已就绪")
        self.model_status_label.setFont(app_font(10, bold=True))
        self.model_status_label.setStyleSheet("""
            QLabel {
                color: #27ae60;
                padding: 8px;
                background-color: white;
                border-radius: 5px;
                border: 1px solid #2ECC71;
                margin: 2px;
            }
        """)
        self.model_status_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.model_status_label)

        # 检测统计
        self.detection_count_label = QLabel("检测次数: 0")
        self.detection_count_label.setFont(app_font(10, bold=True))
        self.detection_count_label.setStyleSheet("""
            QLabel {
                color: #27AE60;
                padding: 8px;
                background-color: white;
                border-radius: 5px;
                border: 1px solid #2ECC71;
                margin: 2px;
            }
        """)
        self.detection_count_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.detection_count_label)

        # 识别成功率
        self.success_rate_label = QLabel("识别成功率: 0%")
        self.success_rate_label.setFont(app_font(10, bold=True))
        self.success_rate_label.setStyleSheet("""
            QLabel {
                color: #2980B9;
                padding: 8px;
                background-color: white;
                border-radius: 5px;
                border: 1px solid #3498DB;
                margin: 2px;
            }
        """)
        self.success_rate_label.setAlignment(Qt.AlignCenter)
        status_layout.addWidget(self.success_rate_label)

        control_layout.addWidget(status_group)

        # 系统信息
        info_group = QGroupBox("系统信息")
        info_layout = QVBoxLayout()
        info_layout.setSpacing(5)
        info_layout.setContentsMargins(10, 10, 10, 10)
        info_group.setLayout(info_layout)

        # 版本信息
        version_info = QLabel("版本: v2.1")
        version_info.setFont(app_font(10, bold=True))
        version_info.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                padding: 8px;
                background: white;
                border-radius: 5px;
                border: 1px solid #bdc3c7;
                margin: 2px;
            }
        """)
        version_info.setAlignment(Qt.AlignCenter)
        info_layout.addWidget(version_info)

        # 构建信息
        build_info = QLabel("构建: 2025.9.15")
        build_info.setFont(app_font(10, bold=True))
        build_info.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                padding: 8px;
                background: white;
                border-radius: 5px;
                border: 1px solid #bdc3c7;
                margin: 2px;
            }
        """)
        build_info.setAlignment(Qt.AlignCenter)
        info_layout.addWidget(build_info)

        control_layout.addWidget(info_group)

        control_layout.addStretch(1)

        # ========== 显示面板内容 ==========
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)  # 防止子组件被折叠
        splitter.setHandleWidth(5)  # 设置分割条宽度
        splitter.setSizes([400, 200, 30])  # 调整：给车牌显示区域更多空间
        display_layout.addWidget(splitter)

        # 原始图像显示区域
        self.original_image_label = QLabel()
        self.original_image_label.setAlignment(Qt.AlignCenter)
        self.original_image_label.setStyleSheet("""
            QLabel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                border: 2px solid #3498db;
                border-radius: 10px;
                color: #ecf0f1;
                font: bold 16px "微软雅黑";
            }
        """)
        self.original_image_label.setText("等待选择图片...")
        self.original_image_label.setMinimumHeight(200)
        self.original_image_label.setMinimumWidth(400)

        # 车牌图像显示区域
        self.plate_image_label = QLabel()
        self.plate_image_label.setAlignment(Qt.AlignCenter)
        self.plate_image_label.setStyleSheet("""
            QLabel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                border: 2px solid #e74c3c;
                border-radius: 10px;
                color: #ecf0f1;
                font: bold 14px "微软雅黑";
            }
        """)
        self.plate_image_label.setText("车牌区域预览")
        self.plate_image_label.setMinimumHeight(150)  # 增加高度以显示完整车牌
        self.plate_image_label.setMinimumWidth(400)

        # 底部结果区域：左右两栏（左：车牌号，右：车牌类型）
        bottom_container = QWidget()
        bottom_container.setMinimumHeight(30)
        bottom_container.setMinimumWidth(400)
        bottom_layout = QHBoxLayout()
        bottom_layout.setContentsMargins(10, 10, 10, 10)
        bottom_layout.setSpacing(20)
        bottom_container.setLayout(bottom_layout)
        bottom_container.setStyleSheet("""
            QWidget {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #ecf0f1, stop:0.5 #bdc3c7, stop:1 #ecf0f1);
                border: 2px solid #95a5a6;
                border-radius: 15px;
                margin: 5px;
            }
        """)

        # 车牌号显示区域
        self.plate_text_left = QLabel("等待识别...")
        self.plate_text_left.setAlignment(Qt.AlignCenter)
        self.plate_text_left.setFont(app_font(16, bold=True))
        self.plate_text_left.setStyleSheet("""
            color: #e74c3c;
            padding: 5px;
            background: rgba(255, 255, 255, 0.8);
            border-radius: 6px;
            border: 2px solid #e74c3c;
        """)

        # 车牌类型显示区域
        self.plate_text_right = QLabel("等待识别...")
        self.plate_text_right.setAlignment(Qt.AlignCenter)
        self.plate_text_right.setFont(app_font(16, bold=True))
        self.plate_text_right.setStyleSheet("""
            color: #e74c3c;
            padding: 5px;
            background: rgba(255, 255, 255, 0.8);
            border-radius: 6px;
            border: 2px solid #e74c3c;
        """)

        bottom_layout.addWidget(self.plate_text_left, 1)
        bottom_layout.addWidget(self.plate_text_right, 1)

        splitter.addWidget(self.original_image_label)
        splitter.addWidget(self.plate_image_label)
        splitter.addWidget(bottom_container)

    def update_gate_visual(self):
        return

    def open_gate(self):
        return

    def close_gate(self):
        return

    def load_image(self):
        self.stop_camera()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.image_path = file_path
            pixmap = QPixmap(file_path)
            self.original_image_label.setPixmap(pixmap.scaled(
                self.original_image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            self.detect_plate()

    def load_video(self):
        self.stop_camera()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov)"
        )
        if file_path:
            self.video_path = file_path
            self.detect_video()

    def toggle_camera(self):
        if not hasattr(self, 'camera_index'):
            self.camera_index = 0
        if self.cap is None:
            self.cap = open_camera(self.camera_index)
            if self.cap is None:
                QMessageBox.warning(self, "警告", f"无法打开摄像头{self.camera_index}!")
                return
            self.camera_button.setText("关闭摄像头")
            self.timer.start(30)
        else:
            self.stop_camera()
            self.camera_button.setText("开启摄像头")

    def switch_camera(self):
        """切换摄像头索引并重启摄像头"""
        if not hasattr(self, 'camera_index'):
            self.camera_index = 0
        self.camera_index += 1
        # 测试下一个摄像头是否可用，最多尝试10个
        for i in range(10):
            idx = (self.camera_index + i) % 10
            cap = open_camera(idx)
            if cap is not None:
                cap.release()
                self.camera_index = idx
                break
        # 如果摄像头正在开启，重启摄像头
        if self.cap is not None:
            self.stop_camera()
            self.cap = open_camera(self.camera_index)
            if self.cap is not None:
                self.camera_button.setText("关闭摄像头")
                self.timer.start(30)
            else:
                QMessageBox.warning(self, "警告", f"无法打开摄像头{self.camera_index}!")
                self.cap = None
                self.camera_button.setText("开启摄像头")

    def stop_camera(self):
        if self.cap is not None:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.original_image_label.clear()
            self.plate_image_label.clear()
            # 重置底部结果文本
            self.plate_text_left.setText("车牌：")
            self.plate_text_right.setText("类型：")
            self.original_image_label.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                    border: 2px solid #3498db;
                    border-radius: 10px;
                    color: #ecf0f1;
                    font: bold 16px "微软雅黑";
                }
            """)
            self.plate_image_label.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                    border: 2px solid #e74c3c;
                    border-radius: 10px;
                    color: #ecf0f1;
                    font: bold 14px "微软雅黑";
                }
            """)

    def update_frame(self):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                now = time.time()
                # 节流：只有空闲且距上次识别超过间隔时才真正识别，否则复用上次结果
                if (not self._detect_busy and
                        now - self._last_detect_time >= self._detect_interval):
                    self._detect_busy = True
                    try:
                        plate_img, plate_text, plate_box, plate_color = self.process_frame(frame)
                        self._last_result = (plate_img, plate_text, plate_box, plate_color)
                    finally:
                        self._detect_busy = False
                        self._last_detect_time = time.time()
                else:
                    plate_img, plate_text, plate_box, plate_color = self._last_result

                # 如果有车牌位置信息，绘制绿色方框
                if plate_box is not None:
                    x1, y1, x2, y2 = plate_box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), self._current_box_color(), 2)
                    frame = self._draw_plate_label(frame, plate_box, plate_text, plate_color)

                self.display_frame(frame, self.original_image_label)

                if plate_img is not None:
                    self.display_frame(plate_img, self.plate_image_label)

                # 文本防抖动：需要连续3帧一致才更新
                if plate_text and plate_text != "未识别到车牌":
                    if plate_text == self._cand_text:
                        self._cand_count += 1
                    else:
                        self._cand_text = plate_text
                        self._cand_count = 1
                    if self._cand_count >= 3:
                        self._display_text = self._cand_text
                        self._missing_frames = 0
                else:
                    # 未识别时缓慢衰减，避免立刻清空
                    self._missing_frames += 1
                    if self._missing_frames > 15:
                        self._display_text = ""
                        self._cand_text = ""
                        self._cand_count = 0

                display_text = self._display_text if self._display_text else (plate_text if plate_text else "未识别到车牌")
                self.plate_text_left.setText(f"车牌：{display_text if display_text else ''}")
                self.plate_text_right.setText(f"类型：{plate_color}" if plate_color else "类型：")

                # 只在车辆停止且获得最终结果时才播报
                if (plate_text and
                    plate_text != "未识别到车牌" and
                    plate_text != "车辆移动中..." and
                    "未检测到" not in plate_text):
                    self.speak_plate_info(plate_text)

    def detect_plate(self):
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先加载图片!")
            return

        try:
            algorithm = self.algorithm_combo.currentText()
            # 统一初始化，避免未赋值引用
            plate_img_path = None
            plate_text = ""
            plate_box = None
            plate_color = ""

            module = get_algorithm_module(algorithm)
            plate_img_path, plate_text, plate_box, plate_color = recognize_image(
                module, self.image_path
            )

            # 读取原图并在上面绘制车牌框（兼容中文路径）
            original_image = read_image(self.image_path)
            if original_image is not None and plate_box is not None:
                x1, y1, x2, y2 = plate_box
                cv2.rectangle(original_image, (x1, y1), (x2, y2), self._current_box_color(), 2)
                original_image = self._draw_plate_label(original_image, plate_box, plate_text, plate_color)
                self.display_frame(original_image, self.original_image_label)


            # 显示车牌图像 - 改进的错误处理和调试

            plate_displayed = False

            # 优先使用算法处理后的车牌图像
            if plate_img_path and os.path.exists(plate_img_path):
                try:
                    plate_img = cv2.imread(plate_img_path)
                    if plate_img is not None and plate_img.size > 0:

                        # 检查图像质量
                        if len(plate_img.shape) == 3:
                            unique_colors = len(np.unique(plate_img.reshape(-1, plate_img.shape[2]), axis=0))

                            # 检查图像亮度和对比度
                            img_min, img_max = plate_img.min(), plate_img.max()

                            if unique_colors < 2:  # 颜色种类太少，可能是异常图像（放宽条件）
                                plate_img = None
                            elif img_max - img_min < 50:  # 对比度太低，尝试增强
                                # 增强对比度
                                enhanced_img = cv2.convertScaleAbs(plate_img, alpha=255.0/(img_max-img_min+1), beta=-img_min*255.0/(img_max-img_min+1))
                                plate_img = enhanced_img

                        if plate_img is not None:
                            self.display_frame(plate_img, self.plate_image_label)
                            plate_displayed = True
                            # 清理临时文件
                            try:
                                os.unlink(plate_img_path)
                            except Exception as e:
                                pass
                        else:
                            pass
                    else:
                        pass
                except Exception as e:
                    pass

            # 如果算法处理后的图像显示失败，尝试使用原始裁剪区域
            if not plate_displayed and plate_box is not None:
                try:
                    x1, y1, x2, y2 = plate_box

                    # 确保坐标有效
                    if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
                        original_img = cv2.imread(self.image_path)
                        if original_img is not None:
                            h, w = original_img.shape[:2]
                            # 确保坐标不超出图像边界
                            x1 = max(0, min(x1, w-1))
                            y1 = max(0, min(y1, h-1))
                            x2 = max(x1+1, min(x2, w))
                            y2 = max(y1+1, min(y2, h))

                            plate_roi = original_img[y1:y2, x1:x2]

                            if plate_roi.size > 0:
                                self.display_frame(plate_roi, self.plate_image_label)
                                plate_displayed = True
                            else:
                                pass
                        else:
                            pass
                    else:
                        pass
                except Exception as e:
                    pass

            # 如果所有方法都失败，尝试显示原始图像的车牌区域
            if not plate_displayed and plate_box is not None:
                try:
                    x1, y1, x2, y2 = plate_box
                    # 确保坐标有效
                    if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
                        original_img = cv2.imread(self.image_path)
                        if original_img is not None:
                            h, w = original_img.shape[:2]
                            # 确保坐标不超出图像边界
                            x1 = max(0, min(x1, w-1))
                            y1 = max(0, min(y1, h-1))
                            x2 = max(x1+1, min(x2, w))
                            y2 = max(y1+1, min(y2, h))

                            plate_roi = original_img[y1:y2, x1:x2]
                            if plate_roi.size > 0:
                                # 增强对比度
                                img_min, img_max = plate_roi.min(), plate_roi.max()
                                if img_max - img_min < 50:
                                    plate_roi = cv2.convertScaleAbs(plate_roi, alpha=255.0/(img_max-img_min+1), beta=-img_min*255.0/(img_max-img_min+1))

                                self.display_frame(plate_roi, self.plate_image_label)
                                plate_displayed = True
                except Exception as e:
                    pass

            # 如果所有方法都失败，清空显示区域
            if not plate_displayed:
                self.plate_image_label.clear()
                self.plate_image_label.setText("车牌区域预览")

            # 保持原有的样式
            self.plate_image_label.setStyleSheet("""
                QLabel {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                    border: 2px solid #e74c3c;
                    border-radius: 10px;
                    color: #ecf0f1;
                    font: bold 14px "微软雅黑";
                }
            """)

            # 强制使用手动检测，不管算法返回什么结果
            if plate_img_path and os.path.exists(plate_img_path):
                try:
                    plate_img = cv2.imread(plate_img_path)
                    if plate_img is not None:
                        # 尝试调用算法的颜色检测函数
                        if hasattr(module, 'detect_plate_color'):
                            plate_color = module.detect_plate_color(plate_img)
                        else:
                            pass
                except Exception as e:
                    pass

            # 如果还是没有颜色信息，使用默认值
            if not plate_color or plate_color == "":
                plate_color = "未知"

            self.plate_text_left.setText(f"车牌：{plate_text if plate_text else ''}")
            self.plate_text_right.setText(f"类型：{plate_color}")

            # 更新检测统计
            self.detection_count += 1
            if (plate_text and
                plate_text != "未识别到车牌" and
                "未检测到" not in plate_text and
                "检测失败" not in plate_text and
                "识别失败" not in plate_text and
                "未识别到有效字符" not in plate_text and
                len(plate_text.strip()) > 0):
                self.successful_detections += 1
                self.speak_plate_info(plate_text)

            # 更新状态显示
            self.update_status_display()

        except Exception as e:
            QMessageBox.critical(self, "错误", f"检测过程中发生错误:\n{str(e)}")
            print(f"Error: {str(e)}")

    def detect_video(self):
        if not self.video_path:
            QMessageBox.warning(self, "警告", "请先加载视频!")
            return

        try:
            algorithm = self.algorithm_combo.currentText()

            module = get_algorithm_module(algorithm)
            if algorithm == "YOLOv8 + HyperLPR3":
                # 提前创建检测器，避免每帧重复初始化
                hpr3_detector = module.LicensePlateDetector()

            cap = cv2.VideoCapture(self.video_path)

            # 重置车牌跟踪状态
            if hasattr(module, 'reset_plate_tracking'):
                module.reset_plate_tracking()

            # 视频检测变量，用于跟踪是否成功检测到车牌
            video_success = False
            final_plate_text = ""
            final_plate_color = ""
            plate_color = ""  # 初始化plate_color变量

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                temp_frame_path = write_temporary_image(frame, prefix="video_frame_")

                # 使用带跟踪的车牌识别/或HyperLPR3专用流程
                if algorithm == "YOLOv8 + HyperLPR3":
                    res = hpr3_detector.process_image(temp_frame_path)
                    plate_img_path = None
                    plate_text = ""
                    plate_box = None
                    if res:
                        best = res[0]
                        plate_text = best.get('text', '')
                        plate_box = best.get('box')
                        if plate_box is not None:
                            x1, y1, x2, y2 = plate_box
                            roi = frame[y1:y2, x1:x2]
                            plate_img_path = write_temporary_image(roi, prefix="plate_roi_")
                else:
                    if hasattr(module, 'recognize_plate_with_tracking'):
                        result = module.recognize_plate_with_tracking(temp_frame_path)
                        if isinstance(result, tuple) and len(result) == 3:
                            plate_img_path, plate_text, plate_box = result
                        else:
                            plate_img_path, plate_text, plate_box = result, "", None
                    elif hasattr(module, 'recognize_plate_video'):
                        # 使用视频专用函数（不进行矫正）
                        result = module.recognize_plate_video(temp_frame_path)
                        if isinstance(result, tuple) and len(result) == 3:
                            plate_img_path, plate_text, plate_box = result
                        elif isinstance(result, tuple) and len(result) == 4:
                            plate_img_path, plate_text, plate_box, plate_color = result
                        else:
                            plate_img_path, plate_text, plate_box = result, "", None
                    else:
                        result = module.recognize_plate(temp_frame_path)
                        if isinstance(result, tuple) and len(result) == 2:
                            plate_img_path, plate_text = result
                            plate_box = None
                        else:
                            plate_img_path, plate_text, plate_box = result, "", None

                # 如果有车牌位置信息，绘制绿色方框
                if plate_box is not None:
                    x1, y1, x2, y2 = plate_box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), self._current_box_color(), 2)
                    frame = self._draw_plate_label(frame, plate_box, plate_text, plate_color)

                self.display_frame(frame, self.original_image_label)

                plate_color = ""
                if plate_img_path and os.path.exists(plate_img_path):
                    plate_img = cv2.imread(plate_img_path)
                    self.display_frame(plate_img, self.plate_image_label)
                    # 计算并显示车牌类型
                    try:
                        if hasattr(module, 'detect_plate_color'):
                            plate_color = module.detect_plate_color(plate_img)
                    except Exception as _:
                        plate_color = ""
                else:
                    self.plate_image_label.clear()
                    self.plate_image_label.setStyleSheet("""
                        QLabel {
                            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 #2c3e50, stop:0.5 #34495e, stop:1 #2c3e50);
                            border: 2px solid #e74c3c;
                            border-radius: 10px;
                            color: #ecf0f1;
                            font: bold 14px "微软雅黑";
                        }
                    """)

                self.plate_text_left.setText(f"车牌：{plate_text if plate_text else ''}")
                self.plate_text_right.setText(f"类型：{plate_color}" if plate_color else "类型：")

                # 记录视频中成功检测到的车牌信息
                if (plate_text and
                    plate_text != "未识别到车牌" and
                    "未检测到" not in plate_text and
                    "检测失败" not in plate_text and
                    "车辆移动中" not in plate_text and
                    "检测中" not in plate_text and
                    len(plate_text.strip()) > 0):
                    video_success = True
                    final_plate_text = plate_text
                    final_plate_color = plate_color
                    self.speak_plate_info(plate_text)

                # 更新状态显示
                self.update_status_display()

                # 只在车辆停止且获得最终结果时才播报
                if (plate_text and
                    plate_text != "未识别到车牌" and
                    plate_text != "未检测到车牌" and
                    plate_text != "车辆移动中..." and
                    "未检测到" not in plate_text and
                    "检测中" not in plate_text):
                    self.speak_plate_info(plate_text)

                remove_file(temp_frame_path)
                remove_file(plate_img_path)

                QApplication.processEvents()
                cv2.waitKey(10)

            cap.release()

            # 视频检测结束后，根据是否成功检测到车牌来更新统计
            if video_success:
                # 只有在成功检测到车牌时才增加检测次数和成功次数
                self.detection_count += 1
                self.successful_detections += 1
                # 显示最终检测结果
                self.plate_text_left.setText(f"车牌：{final_plate_text}")
                self.plate_text_right.setText(f"类型：{final_plate_color}")
                # 更新状态显示
                self.update_status_display()

        except Exception as e:
            QMessageBox.critical(self, "错误", f"检测过程中发生错误:\n{str(e)}")
            print(f"Error: {str(e)}")

    def process_frame(self, frame):
        try:
            algorithm = self.algorithm_combo.currentText()

            module = get_algorithm_module(algorithm)
            if algorithm == "YOLOv8 + HyperLPR3":
                if not hasattr(self, 'hpr3_detector'):
                    self.hpr3_detector = module.LicensePlateDetector()

            temp_frame_path = write_temporary_image(frame, prefix="camera_frame_")

            # 使用带跟踪的车牌识别/或HyperLPR3专用
            if algorithm == "YOLOv8 + HyperLPR3":
                res = self.hpr3_detector.process_image(temp_frame_path)
                plate_img_path = None
                plate_text = ""
                plate_box = None
                if res:
                    best = res[0]
                    plate_text = best.get('text', '')
                    plate_box = best.get('box')
                    if plate_box is not None:
                        x1, y1, x2, y2 = plate_box
                        roi = frame[y1:y2, x1:x2]
                        plate_img_path = write_temporary_image(roi, prefix="plate_roi_")
            elif algorithm == "MTCNN + STN + LPRNet":
                if hasattr(module, 'recognize_plate_with_box'):
                    result = module.recognize_plate_with_box(temp_frame_path)
                    if isinstance(result, tuple) and len(result) == 4:
                        plate_img_path, plate_text, plate_box, plate_color_unused = result
                    elif isinstance(result, tuple) and len(result) == 3:
                        plate_img_path, plate_text, plate_box = result
                    else:
                        plate_img_path, plate_text = result, ""
                        plate_box = None
                else:
                    plate_img_path, plate_text = module.recognize_plate(temp_frame_path)
                    plate_box = None
            else:
                # YOLOv8 + PaddleOCR 实时路径：优先使用视频专用接口，返回未矫正ROI与检测框
                if hasattr(module, 'recognize_plate_video'):
                    result = module.recognize_plate_video(temp_frame_path)
                    if isinstance(result, tuple) and len(result) == 3:
                        plate_img_path, plate_text, plate_box = result
                    else:
                        # 回退到通用接口（可能无检测框）
                        result2 = module.recognize_plate(temp_frame_path)
                        if isinstance(result2, tuple) and len(result2) == 2:
                            plate_img_path, plate_text = result2
                            plate_box = None
                        else:
                            plate_img_path, plate_text, plate_box = result2, "", None
                else:
                    # 回退到通用接口（可能无检测框）
                    result = module.recognize_plate(temp_frame_path)
                    if isinstance(result, tuple) and len(result) == 2:
                        plate_img_path, plate_text = result
                        plate_box = None
                    else:
                        plate_img_path, plate_text, plate_box = result, "", None

            plate_img = None
            plate_color = ""
            if plate_img_path and os.path.exists(plate_img_path):
                plate_img = cv2.imread(plate_img_path)
                # 计算并显示车牌类型
                try:
                    if hasattr(module, 'detect_plate_color'):
                        plate_color = module.detect_plate_color(plate_img)
                except Exception as _:
                    plate_color = ""
                remove_file(plate_img_path)

            remove_file(temp_frame_path)

            return plate_img, plate_text, plate_box, plate_color

        except Exception as e:
            print(f"Error: {str(e)}")
            return None, "检测失败", None, ""

    def display_frame(self, frame, label):
        try:
            if frame is None or frame.size == 0:
                label.clear()
                return

            height, width, channel = frame.shape

            # 确保frame是连续的内存布局
            if not frame.flags['C_CONTIGUOUS']:
                frame = np.ascontiguousarray(frame)

            # 确保图像数据类型正确
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)

            if channel == 3:
                bytes_per_line = 3 * width
                # OpenCV读取的是BGR格式，转换为RGB格式
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                q_img = QImage(rgb_frame.tobytes(), width, height, bytes_per_line, QImage.Format_RGB888)
            elif channel == 1:  # 灰度图
                bytes_per_line = width
                q_img = QImage(frame.tobytes(), width, height, bytes_per_line, QImage.Format_Grayscale8)
            else:
                raise ValueError(f"不支持的图像通道数: {channel}")

            if q_img.isNull():
                label.clear()
                return

            pixmap = QPixmap.fromImage(q_img)
            if pixmap.isNull():
                label.clear()
                return

            # 使用KeepAspectRatio但限制最大尺寸，防止过度拉伸
            label_size = label.size()
            if label_size.width() > 0 and label_size.height() > 0:
                # 保持宽高比，但限制在标签尺寸内
                scaled_pixmap = pixmap.scaled(
                    label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                label.setPixmap(scaled_pixmap)
            else:
                # 如果标签尺寸无效，使用默认缩放
                label.setPixmap(pixmap.scaled(
                    label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                ))
        except Exception as e:
            print(f"Display frame error: {str(e)}")
            label.clear()



class ExitApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        title_label = QLabel("感谢使用车牌识别基础赛系统")
        title_label.setFont(app_font(24, bold=True))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; padding: 20px 0;")
        layout.addWidget(title_label)

        content_frame = QFrame()
        content_frame.setStyleSheet("background-color: #f5f5f5; border-radius: 10px;")
        content_layout = QVBoxLayout()
        content_frame.setLayout(content_layout)

        info_label = QLabel("系统即将关闭，感谢您的使用！")
        info_label.setFont(app_font(16))
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("padding: 30px;")

        exit_button = QPushButton("确认退出")
        exit_button.setFont(app_font(14))
        exit_button.setFixedSize(200, 50)
        exit_button.setStyleSheet("""
            QPushButton {
                background-color: #c0392b;
            }
        """)
        exit_button.clicked.connect(QApplication.instance().quit)

        content_layout.addWidget(info_label)
        content_layout.addWidget(exit_button, 0, Qt.AlignCenter)
        layout.addWidget(content_frame, 1)
