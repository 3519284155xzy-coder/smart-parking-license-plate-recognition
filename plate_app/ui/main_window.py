"""Main application shell and navigation between pages."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from plate_app.config import app_font
from plate_app.license_plate_page import LicensePlatePage
from plate_app.ui.styles import (
    EXIT_BUTTON_STYLE,
    MAIN_WINDOW_STYLE,
    NAV_ACTIVE_STYLE,
    NAV_BUTTON_STYLE,
)


class MainApplication(QMainWindow):
    """Top-level window that owns navigation and application pages."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("车牌识别基础赛系统")
        self.setGeometry(100, 100, 1200, 780)
        self.setMinimumSize(800, 500)
        self.initUI()
        self._apply_static_background()

    def _apply_static_background(self) -> None:
        self.setStyleSheet(MAIN_WINDOW_STYLE)

    def initUI(self) -> None:
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        self.main_widget = main_widget

        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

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
        for text in ("车牌检测系统", "退出系统"):
            button = QPushButton(text)
            button.setFont(app_font(14))
            button.setFixedHeight(100)
            button.setStyleSheet(NAV_BUTTON_STYLE)
            self.function_buttons.append(button)
            left_layout.addWidget(button)

        left_layout.setSpacing(5)
        left_layout.addStretch(1)
        for index, button in enumerate(self.function_buttons):
            button.clicked.connect(
                lambda checked=False, page_index=index: self.change_function(page_index)
            )

        main_layout.addWidget(left_panel)

        self.stacked_widget = QStackedWidget()
        main_layout.addWidget(self.stacked_widget, 1)
        self.license_plate_detection = LicensePlatePage()
        self.exit_page = ExitApp()
        self.stacked_widget.addWidget(self.license_plate_detection)
        self.stacked_widget.addWidget(self.exit_page)
        self.change_function(0)

    def change_function(self, index: int) -> None:
        self.stacked_widget.setCurrentIndex(index)
        for button_index, button in enumerate(self.function_buttons):
            button.setStyleSheet(NAV_ACTIVE_STYLE if button_index == index else NAV_BUTTON_STYLE)
        if index == 1:
            self.close()


class ExitApp(QWidget):
    """Confirmation page retained for compatibility with the original UI flow."""

    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self) -> None:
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
        exit_button.setStyleSheet(EXIT_BUTTON_STYLE)
        exit_button.clicked.connect(QApplication.instance().quit)

        content_layout.addWidget(info_label)
        content_layout.addWidget(exit_button, 0, Qt.AlignCenter)
        layout.addWidget(content_frame, 1)
