"""OpenCV-to-Qt rendering and plate annotation helpers."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel

from plate_app.config import PLATE_LABEL_FONT_PATH


def algorithm_box_color(algorithm_name: str) -> tuple[int, int, int]:
    """Return the BGR colour associated with a recognition backend."""
    if algorithm_name == "YOLOv8 + HyperLPR3":
        return 0, 255, 255
    if algorithm_name == "MTCNN + STN + LPRNet":
        return 0, 0, 255
    return 0, 255, 0


def prepare_plate_image(plate_image: np.ndarray | None) -> np.ndarray | None:
    """Validate and lightly enhance a backend-produced plate image."""
    if plate_image is None or plate_image.size == 0:
        return None
    if len(plate_image.shape) == 3:
        unique_colors = len(np.unique(plate_image.reshape(-1, plate_image.shape[2]), axis=0))
        if unique_colors < 2:
            return None

    image_min = int(plate_image.min())
    image_max = int(plate_image.max())
    if image_max - image_min < 50:
        scale = 255.0 / (image_max - image_min + 1)
        plate_image = cv2.convertScaleAbs(
            plate_image,
            alpha=scale,
            beta=-image_min * scale,
        )
    return plate_image


def crop_plate(frame: np.ndarray | None, box: Any) -> np.ndarray | None:
    """Safely crop a plate box from a BGR frame."""
    if frame is None or box is None:
        return None
    try:
        x1, y1, x2, y2 = (int(value) for value in box)
    except (TypeError, ValueError):
        return None

    height, width = frame.shape[:2]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    crop = frame[y1:y2, x1:x2]
    return prepare_plate_image(crop)


def annotate_frame(
    frame: np.ndarray,
    box: Any,
    text: str,
    color: str,
    box_color: tuple[int, int, int],
) -> np.ndarray:
    """Draw the detection box and the readable plate label."""
    if box is None:
        return frame
    x1, y1, x2, y2 = (int(value) for value in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    return draw_plate_label(frame, box, text, color)


def draw_plate_label(
    image: np.ndarray,
    plate_box: Any,
    plate_text: str,
    plate_color: str = "",
) -> np.ndarray:
    """Draw a high-contrast plate label sized relative to the plate box."""
    if image is None or plate_box is None:
        return image
    try:
        x1, y1, x2, y2 = (int(round(float(value))) for value in plate_box)
    except (TypeError, ValueError):
        return image

    overlay_text = (plate_text or "").strip()
    if plate_color and plate_color != "未知":
        overlay_text = f"{overlay_text}  {plate_color}" if overlay_text else plate_color
    if not overlay_text:
        return image

    image_h, image_w = image.shape[:2]
    plate_w = max(1, x2 - x1)
    plate_h = max(1, y2 - y1)
    font_size = max(18, min(72, round(max(plate_w * 0.26, plate_h * 0.95))))

    try:
        if not PLATE_LABEL_FONT_PATH.is_file():
            raise FileNotFoundError(str(PLATE_LABEL_FONT_PATH))

        font = ImageFont.truetype(str(PLATE_LABEL_FONT_PATH), font_size)
        padding_x = max(6, font_size // 3)
        padding_y = max(3, font_size // 6)
        while True:
            text_box = font.getbbox(overlay_text)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            label_w = text_w + padding_x * 2
            label_h = text_h + padding_y * 2
            if label_w <= image_w - 4 and label_h <= image_h - 4:
                break
            if font_size <= 10:
                raise ValueError("车牌标签超出图像边界")
            font_size -= 1
            font = ImageFont.truetype(str(PLATE_LABEL_FONT_PATH), font_size)
            padding_x = max(6, font_size // 3)
            padding_y = max(3, font_size // 6)

        label_left = min(
            max((x1 + x2 - label_w) // 2, 2),
            max(2, image_w - label_w - 2),
        )
        if y1 - label_h - 4 >= 2:
            label_top = y1 - label_h - 4
        else:
            label_top = min(y2 + 4, image_h - label_h - 2)

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        draw = ImageDraw.Draw(pil_image)
        draw.rounded_rectangle(
            [(label_left, label_top), (label_left + label_w, label_top + label_h)],
            radius=max(2, font_size // 5),
            fill=(255, 214, 0),
            outline=(35, 35, 35),
            width=max(1, font_size // 40),
        )
        draw.text(
            (
                label_left + padding_x - text_box[0],
                label_top + padding_y - text_box[1],
            ),
            overlay_text,
            font=font,
            fill=(0, 0, 0),
        )
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception:
        return _draw_ascii_fallback(
            image,
            overlay_text,
            x1,
            y1,
            x2,
            y2,
            font_size,
        )


def _draw_ascii_fallback(
    image: np.ndarray,
    overlay_text: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    font_size: int,
) -> np.ndarray:
    """Draw an ASCII-only fallback because OpenCV cannot render Chinese text."""
    fallback_text = overlay_text.encode("ascii", "ignore").decode("ascii").strip()
    font_scale = max(0.65, min(1.2, font_size / 80))
    thickness = max(1, round(font_scale * 2))
    (text_w, text_h), baseline = cv2.getTextSize(
        fallback_text or "plate",
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
    )
    image_h, image_w = image.shape[:2]
    label_w = text_w + 12
    label_h = text_h + baseline + 8
    label_left = min(max(x1, 0), max(0, image_w - label_w - 1))
    label_top = y1 - label_h - 4
    if label_top < 0:
        label_top = min(y2 + 4, image_h - label_h - 1)
    label_top = max(0, label_top)
    cv2.rectangle(
        image,
        (label_left, label_top),
        (label_left + label_w, label_top + label_h),
        (0, 214, 255),
        -1,
    )
    if fallback_text:
        cv2.putText(
            image,
            fallback_text,
            (label_left + 6, label_top + 4 + text_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
    return image


def display_frame(frame: np.ndarray | None, label: QLabel) -> None:
    """Render a BGR or grayscale OpenCV image into a QLabel."""
    try:
        if frame is None or frame.size == 0:
            label.clear()
            return
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        if frame.dtype != np.uint8:
            frame = frame.astype(np.uint8)

        height, width, channels = frame.shape
        if channels == 3:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = QImage(
                rgb_frame.tobytes(),
                width,
                height,
                3 * width,
                QImage.Format_RGB888,
            )
        elif channels == 1:
            image = QImage(
                frame.tobytes(),
                width,
                height,
                width,
                QImage.Format_Grayscale8,
            )
        else:
            raise ValueError(f"不支持的图像通道数: {channels}")

        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            label.clear()
            return
        label_size = label.size()
        if label_size.width() > 0 and label_size.height() > 0:
            pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pixmap)
    except Exception as error:
        print(f"Display frame error: {error}")
        label.clear()
