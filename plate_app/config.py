"""Application-wide UI configuration."""

import platform
from pathlib import Path

from PyQt5.QtGui import QFont


IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLATE_LABEL_FONT_PATH = PROJECT_ROOT / "SimHei.ttf"
APP_FONT_FAMILY = "微软雅黑" if IS_WINDOWS else ("PingFang SC" if IS_MACOS else "Sans")


def app_font(size: int, bold: bool = False) -> QFont:
    """Return a sensible cross-platform application font."""
    return QFont(APP_FONT_FAMILY, size, QFont.Bold if bold else QFont.Normal)
