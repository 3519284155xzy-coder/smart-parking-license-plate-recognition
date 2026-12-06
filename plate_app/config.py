"""Application-wide UI configuration."""

import platform

from PyQt5.QtGui import QFont


IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"
APP_FONT_FAMILY = "微软雅黑" if IS_WINDOWS else ("PingFang SC" if IS_MACOS else "Sans")


def app_font(size: int, bold: bool = False) -> QFont:
    """Return a sensible cross-platform application font."""
    return QFont(APP_FONT_FAMILY, size, QFont.Bold if bold else QFont.Normal)
