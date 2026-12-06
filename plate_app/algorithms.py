"""Algorithm selection and lazy module loading.

Recognition packages load large model weights. Keeping this lookup separate
means models are imported only after a user chooses an operation.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Optional, Tuple


ALGORITHM_MODULES = {
    "YOLOv8 + PaddleOCR": "YOLOV8_and_PaddleOCR",
    "YOLOv8 + HyperLPR3": "YOLOV8_and_HyperLPR3",
    "MTCNN + STN + LPRNet": "MTCNN_STN_LPRNet",
}


def get_algorithm_module(algorithm_name: str) -> ModuleType:
    """Return the recognition module represented by a GUI option."""
    try:
        return importlib.import_module(ALGORITHM_MODULES[algorithm_name])
    except KeyError as exc:
        raise ValueError(f"未知检测算法：{algorithm_name}") from exc


def recognize_image(module: ModuleType, image_path: str) -> Tuple[Optional[str], str, Any, str]:
    """Call a legacy algorithm module through one stable result contract.

    Older modules return either two, three, or four values. The GUI always
    receives ``(plate_image_path, text, box, colour)`` so it does not need
    algorithm-specific unpacking branches.
    """
    if hasattr(module, "recognize_plate_with_box"):
        result = module.recognize_plate_with_box(image_path)
    else:
        result = module.recognize_plate(image_path)

    if not isinstance(result, tuple):
        return None, "", None, ""
    if len(result) == 4:
        return result
    if len(result) == 3:
        image, text, box = result
        return image, text, box, ""
    if len(result) == 2:
        image, text = result
        return image, text, None, ""
    return None, "", None, ""
