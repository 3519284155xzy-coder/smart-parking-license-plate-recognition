"""Stable runtime adapter around the three legacy recognition modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from plate_app.algorithms import get_algorithm_module, recognize_image
from plate_app.result_utils import is_successful_plate_text, normalize_result
from project_utils import read_image, remove_file, write_temporary_image


@dataclass(frozen=True)
class RecognitionResult:
    """Backend-independent result consumed by the UI."""

    plate_image: Optional[np.ndarray]
    text: str
    box: Any
    color: str

    @property
    def successful(self) -> bool:
        return is_successful_plate_text(self.text)


class RecognitionSession:
    """Load one backend lazily and keep any stream-specific state."""

    def __init__(self, algorithm_name: str):
        self.algorithm_name = algorithm_name
        self.module = get_algorithm_module(algorithm_name)
        self._hyper_detector = None

        reset_tracking = getattr(self.module, "reset_plate_tracking", None)
        if callable(reset_tracking):
            reset_tracking()

    def recognize_image(self, image_path: str) -> RecognitionResult:
        result = recognize_image(self.module, image_path)
        return self._consume_result(result)

    def recognize_video_frame(self, frame: np.ndarray, frame_path: str) -> RecognitionResult:
        if self.algorithm_name == "YOLOv8 + HyperLPR3":
            result = self._recognize_hyperlpr(frame, frame_path)
        elif hasattr(self.module, "recognize_plate_with_tracking"):
            result = normalize_result(self.module.recognize_plate_with_tracking(frame_path))
        elif hasattr(self.module, "recognize_plate_video"):
            result = normalize_result(self.module.recognize_plate_video(frame_path))
        else:
            result = normalize_result(self.module.recognize_plate(frame_path))
        return self._consume_result(result)

    def recognize_camera_frame(self, frame: np.ndarray, frame_path: str) -> RecognitionResult:
        if self.algorithm_name == "YOLOv8 + HyperLPR3":
            result = self._recognize_hyperlpr(frame, frame_path)
        elif self.algorithm_name == "MTCNN + STN + LPRNet":
            recognizer = getattr(self.module, "recognize_plate_with_box", None)
            result = (
                normalize_result(recognizer(frame_path))
                if callable(recognizer)
                else normalize_result(self.module.recognize_plate(frame_path))
            )
        elif hasattr(self.module, "recognize_plate_video"):
            result = normalize_result(self.module.recognize_plate_video(frame_path))
        else:
            result = normalize_result(self.module.recognize_plate(frame_path))
        return self._consume_result(result)

    def _recognize_hyperlpr(self, frame: np.ndarray, frame_path: str) -> Tuple[Any, ...]:
        if self._hyper_detector is None:
            detector_class = getattr(self.module, "LicensePlateDetector")
            self._hyper_detector = detector_class()

        detections = self._hyper_detector.process_image(frame_path)
        if not detections:
            return None, "", None, ""

        best = detections[0]
        text = best.get("text", "")
        box = best.get("box")
        plate_path = None
        if box is not None:
            x1, y1, x2, y2 = box
            plate_path = write_temporary_image(
                frame[y1:y2, x1:x2],
                prefix="plate_roi_",
            )
        return plate_path, text, box, ""

    def _consume_result(self, result: Tuple[Any, ...]) -> RecognitionResult:
        plate_path, text, box, color = normalize_result(result)
        plate_image = read_image(plate_path) if plate_path else None

        if plate_image is not None and not color:
            color = _detect_plate_color(self.module, plate_image)

        remove_file(plate_path)
        return RecognitionResult(
            plate_image=plate_image,
            text=str(text or ""),
            box=box,
            color=str(color or ""),
        )


def _detect_plate_color(module: Any, plate_image: np.ndarray) -> str:
    detector = getattr(module, "detect_plate_color", None)
    if not callable(detector):
        return ""
    try:
        return str(detector(plate_image) or "")
    except Exception:
        return ""
