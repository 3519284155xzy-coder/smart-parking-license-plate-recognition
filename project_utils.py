"""Small, dependency-light helpers shared by the desktop application.

The algorithms intentionally keep their public functions unchanged. Helpers in
this module cover only filesystem and image-boundary concerns so GUI code does
not duplicate error-prone temporary-file handling.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def read_image(path: str | os.PathLike[str]) -> Optional[np.ndarray]:
    """Read an image from paths that may contain non-ASCII characters."""
    try:
        data = np.fromfile(os.fspath(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, ValueError, cv2.error):
        return cv2.imread(os.fspath(path))


def write_temporary_image(image: np.ndarray, *, prefix: str = "plate_") -> str:
    """Write *image* to a unique JPEG path and return that path.

    The caller owns the returned file and must call :func:`remove_file` after
    use. Unlike ``tempfile.mktemp``, this reserves a unique filename first.
    """
    if image is None or image.size == 0:
        raise ValueError("cannot save an empty image")

    with tempfile.NamedTemporaryFile(prefix=prefix, suffix=".jpg", delete=False) as handle:
        path = handle.name
    if not cv2.imwrite(path, image):
        remove_file(path)
        raise OSError("OpenCV could not write the temporary image")
    return path


def remove_file(path: str | os.PathLike[str] | None) -> None:
    """Best-effort cleanup for a file created by this process."""
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        # Cleanup must never hide a recognition result or UI error.
        pass
