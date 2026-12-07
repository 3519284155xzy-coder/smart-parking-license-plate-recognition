"""Cross-platform camera helpers."""

from __future__ import annotations

from typing import Optional

import cv2

from plate_app.config import IS_MACOS, IS_WINDOWS


def open_camera(index: int) -> Optional[cv2.VideoCapture]:
    """Open a camera with the preferred backend for the current platform."""
    if IS_WINDOWS:
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif IS_MACOS:
        capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def find_available_camera(current_index: int, search_limit: int = 10) -> Optional[int]:
    """Return the next camera index that can be opened."""
    start_index = (current_index + 1) % search_limit
    for offset in range(search_limit):
        index = (start_index + offset) % search_limit
        capture = open_camera(index)
        if capture is not None:
            capture.release()
            return index
    return None
