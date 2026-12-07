"""Compatibility exports for the refactored desktop application.

New code should import from ``plate_app.ui.main_window`` and
``plate_app.license_plate_page``. Existing imports continue to work.
"""

from plate_app.license_plate_page import LicensePlateDetectionApp, LicensePlatePage
from plate_app.services.camera import open_camera
from plate_app.ui.main_window import ExitApp, MainApplication

__all__ = [
    "ExitApp",
    "LicensePlateDetectionApp",
    "LicensePlatePage",
    "MainApplication",
    "open_camera",
]
