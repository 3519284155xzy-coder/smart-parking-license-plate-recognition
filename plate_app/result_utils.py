"""Pure helpers for normalizing recognition results."""

from __future__ import annotations

from typing import Any, Optional, Tuple

_RESULT_ERROR_MARKERS = (
    "未识别到车牌",
    "未检测到",
    "检测失败",
    "识别失败",
    "未识别到有效字符",
)
_STREAM_ERROR_MARKERS = ("车辆移动中", "检测中")


def is_successful_plate_text(text: str, *, streaming: bool = False) -> bool:
    """Return whether a backend result represents a usable plate number."""
    normalized = (text or "").strip()
    if not normalized or any(marker in normalized for marker in _RESULT_ERROR_MARKERS):
        return False
    if streaming and any(marker in normalized for marker in _STREAM_ERROR_MARKERS):
        return False
    return True


def normalize_result(result: Any) -> Tuple[Optional[str], str, Any, str]:
    """Normalize the legacy two-, three-, and four-value result formats."""
    if not isinstance(result, tuple):
        return None, "", None, ""
    if len(result) == 4:
        return result
    if len(result) == 3:
        image_path, text, box = result
        return image_path, text, box, ""
    if len(result) == 2:
        image_path, text = result
        return image_path, text, None, ""
    return None, "", None, ""
