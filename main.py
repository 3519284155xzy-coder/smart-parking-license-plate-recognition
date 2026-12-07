"""Application entry point.

Keep this file intentionally small: UI implementation lives in ``plate_app``;
recognition implementations remain in their existing algorithm modules.
"""

import sys

from PyQt5.QtWidgets import QApplication

from plate_app.config import app_font
from plate_app.ui.main_window import MainApplication


def main() -> int:
    """Create and run the desktop application."""
    app = QApplication(sys.argv)
    app.setFont(app_font(10))
    window = MainApplication()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
