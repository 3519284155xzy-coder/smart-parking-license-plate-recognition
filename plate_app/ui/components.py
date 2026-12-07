"""Composable widgets for the license-plate recognition page."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from plate_app.config import app_font
from plate_app.ui.styles import (
    ACTION_BUTTON_STYLES,
    ALGORITHM_COMBO_STYLE,
    ALGORITHM_DESCRIPTION_STYLE,
    ALGORITHM_GROUP_STYLE,
    DETECTION_COUNT_STYLE,
    INFO_LABEL_STYLE,
    MODEL_STATUS_STYLE,
    ORIGINAL_IMAGE_STYLE,
    PLATE_IMAGE_STYLE,
    RESULT_CONTAINER_STYLE,
    RESULT_LABEL_STYLE,
    SUCCESS_RATE_STYLE,
)


def build_license_plate_page(page) -> None:
    """Create the page widgets on ``page`` and connect their signals."""
    main_layout = QHBoxLayout()
    page.setLayout(main_layout)

    control_panel = QGroupBox("控制面板")
    control_layout = QVBoxLayout()
    control_panel.setLayout(control_layout)
    control_panel.setMinimumWidth(250)
    control_panel.setMaximumWidth(350)

    display_panel = QGroupBox("检测区域")
    display_layout = QVBoxLayout()
    display_panel.setLayout(display_layout)

    main_layout.addWidget(control_panel)
    main_layout.addWidget(display_panel, 1)

    _build_controls(page, control_layout)
    _build_display(page, display_layout)


def _build_controls(page, control_layout: QVBoxLayout) -> None:
    font = app_font(10)

    algorithm_group = QGroupBox("检测算法选择")
    algorithm_group.setStyleSheet(ALGORITHM_GROUP_STYLE)
    algorithm_layout = QVBoxLayout()
    algorithm_layout.setSpacing(6)
    algorithm_layout.setContentsMargins(12, 12, 12, 12)
    algorithm_group.setLayout(algorithm_layout)

    algorithm_description = QLabel("请选择适合的检测算法进行车牌识别")
    algorithm_description.setFont(font)
    algorithm_description.setStyleSheet(ALGORITHM_DESCRIPTION_STYLE)
    algorithm_description.setAlignment(Qt.AlignCenter)
    algorithm_layout.addWidget(algorithm_description)

    page.algorithm_combo = QComboBox()
    page.algorithm_combo.addItems(
        [
            "YOLOv8 + PaddleOCR",
            "YOLOv8 + HyperLPR3",
            "MTCNN + STN + LPRNet",
        ]
    )
    page.algorithm_combo.setStyleSheet(ALGORITHM_COMBO_STYLE)
    algorithm_layout.addWidget(page.algorithm_combo)

    image_group, image_layout = _action_group("图片检测")
    page.image_button = _action_button("选择图片", font, "image")
    page.image_button.clicked.connect(page.load_image)
    image_layout.addWidget(page.image_button)

    video_group, video_layout = _action_group("视频检测")
    page.video_button = _action_button("选择视频", font, "video")
    page.video_button.clicked.connect(page.load_video)
    video_layout.addWidget(page.video_button)

    camera_group, camera_layout = _action_group("实时检测")
    page.camera_button = _action_button("开启摄像头", font, "camera")
    page.camera_button.clicked.connect(page.toggle_camera)
    camera_layout.addWidget(page.camera_button)
    page.switch_camera_button = _action_button("切换摄像头", font, "switch")
    page.switch_camera_button.clicked.connect(page.switch_camera)
    camera_layout.addWidget(page.switch_camera_button)

    control_layout.addWidget(algorithm_group)
    control_layout.addWidget(image_group)
    control_layout.addWidget(video_group)
    control_layout.addWidget(camera_group)
    control_layout.addWidget(_build_status_group(page))
    control_layout.addWidget(_build_info_group())
    control_layout.addStretch(1)


def _build_display(page, display_layout: QVBoxLayout) -> None:
    splitter = QSplitter(Qt.Vertical)
    splitter.setChildrenCollapsible(False)
    splitter.setHandleWidth(5)
    splitter.setSizes([400, 200, 30])
    display_layout.addWidget(splitter)

    page.original_image_label = QLabel()
    page.original_image_label.setAlignment(Qt.AlignCenter)
    page.original_image_label.setStyleSheet(ORIGINAL_IMAGE_STYLE)
    page.original_image_label.setText("等待选择图片...")
    page.original_image_label.setMinimumHeight(200)
    page.original_image_label.setMinimumWidth(400)

    page.plate_image_label = QLabel()
    page.plate_image_label.setAlignment(Qt.AlignCenter)
    page.plate_image_label.setStyleSheet(PLATE_IMAGE_STYLE)
    page.plate_image_label.setText("车牌区域预览")
    page.plate_image_label.setMinimumHeight(150)
    page.plate_image_label.setMinimumWidth(400)

    result_container = QWidget()
    result_container.setMinimumHeight(30)
    result_container.setMinimumWidth(400)
    result_container.setStyleSheet(RESULT_CONTAINER_STYLE)
    result_layout = QHBoxLayout()
    result_layout.setContentsMargins(10, 10, 10, 10)
    result_layout.setSpacing(20)
    result_container.setLayout(result_layout)

    page.plate_text_left = _result_label("等待识别...")
    page.plate_text_right = _result_label("等待识别...")
    result_layout.addWidget(page.plate_text_left, 1)
    result_layout.addWidget(page.plate_text_right, 1)

    splitter.addWidget(page.original_image_label)
    splitter.addWidget(page.plate_image_label)
    splitter.addWidget(result_container)


def _build_status_group(page) -> QGroupBox:
    status_group = QGroupBox("系统状态")
    status_layout = QVBoxLayout()
    status_layout.setSpacing(5)
    status_layout.setContentsMargins(10, 10, 10, 10)
    status_group.setLayout(status_layout)

    page.model_status_label = _status_label("模型状态: 已就绪", MODEL_STATUS_STYLE)
    page.detection_count_label = _status_label("检测次数: 0", DETECTION_COUNT_STYLE)
    page.success_rate_label = _status_label("识别成功率: 0%", SUCCESS_RATE_STYLE)
    status_layout.addWidget(page.model_status_label)
    status_layout.addWidget(page.detection_count_label)
    status_layout.addWidget(page.success_rate_label)
    return status_group


def _build_info_group() -> QGroupBox:
    info_group = QGroupBox("系统信息")
    info_layout = QVBoxLayout()
    info_layout.setSpacing(5)
    info_layout.setContentsMargins(10, 10, 10, 10)
    info_group.setLayout(info_layout)
    info_layout.addWidget(_status_label("版本: v2.1", INFO_LABEL_STYLE))
    info_layout.addWidget(_status_label("构建: 2025.9.15", INFO_LABEL_STYLE))
    return info_group


def _action_group(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    group = QGroupBox(title)
    layout = QVBoxLayout()
    group.setLayout(layout)
    return group, layout


def _action_button(text: str, font, style_name: str) -> QPushButton:
    button = QPushButton(text)
    button.setFont(font)
    button.setStyleSheet(ACTION_BUTTON_STYLES[style_name])
    return button


def _status_label(text: str, stylesheet: str) -> QLabel:
    label = QLabel(text)
    label.setFont(app_font(10, bold=True))
    label.setStyleSheet(stylesheet)
    label.setAlignment(Qt.AlignCenter)
    return label


def _result_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setAlignment(Qt.AlignCenter)
    label.setFont(app_font(16, bold=True))
    label.setStyleSheet(RESULT_LABEL_STYLE)
    return label
