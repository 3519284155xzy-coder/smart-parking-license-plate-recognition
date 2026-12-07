"""License-plate recognition page and interaction controller."""

from __future__ import annotations

import time

import cv2
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from plate_app.result_utils import is_successful_plate_text
from plate_app.services.camera import find_available_camera, open_camera
from plate_app.services.recognition import RecognitionSession
from plate_app.ui.components import build_license_plate_page
from plate_app.ui.rendering import (
    algorithm_box_color,
    annotate_frame,
    crop_plate,
    display_frame,
    draw_plate_label,
    prepare_plate_image,
)
from plate_app.ui.styles import ORIGINAL_IMAGE_STYLE, PLATE_IMAGE_STYLE
from project_utils import read_image, remove_file, write_temporary_image


class LicensePlatePage(QWidget):
    """Coordinate image, video, and camera recognition workflows."""

    def __init__(self):
        super().__init__()
        self.image_path = None
        self.video_path = None
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.gate_status = False
        self.last_plate = ""

        self._cand_text = ""
        self._cand_count = 0
        self._display_text = ""
        self._missing_frames = 0

        self._detect_busy = False
        self._last_detect_time = 0.0
        self._detect_interval = 0.5
        self._last_result = (None, "", None, "")
        self._camera_session: RecognitionSession | None = None
        self._camera_session_algorithm = ""

        self.detection_count = 0
        self.successful_detections = 0

        self.initUI()
        self.update_status_display()

    def initUI(self) -> None:
        build_license_plate_page(self)

    def closeEvent(self, event) -> None:
        self._release_camera()
        super().closeEvent(event)

    def _current_box_color(self) -> tuple[int, int, int]:
        return algorithm_box_color(self._current_algorithm())

    def _current_algorithm(self) -> str:
        try:
            return self.algorithm_combo.currentText()
        except Exception:
            return ""

    def _draw_plate_label(
        self,
        image,
        plate_box,
        plate_text,
        plate_color="",
    ):
        return draw_plate_label(image, plate_box, plate_text, plate_color)

    def display_frame(self, frame, label) -> None:
        display_frame(frame, label)

    def update_status_display(self) -> None:
        self.detection_count_label.setText(f"检测次数: {self.detection_count}")
        if self.detection_count > 0:
            success_rate = self.successful_detections / self.detection_count * 100
            self.success_rate_label.setText(f"识别成功率: {success_rate:.1f}%")
        else:
            self.success_rate_label.setText("识别成功率: 0%")
        self.model_status_label.setText("模型状态: 已就绪")
        self.model_status_label.setStyleSheet("color: #27ae60; padding: 5px;")

    # Kept as no-op extension points used by earlier versions of the project.
    def check_plate_in_database(self, plate_number: str) -> bool:
        return False

    def speak_plate_info(self, plate_number: str) -> None:
        return

    def update_gate_visual(self) -> None:
        return

    def open_gate(self) -> None:
        return

    def close_gate(self) -> None:
        return

    def load_image(self) -> None:
        self.stop_camera()
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp)",
        )
        if not file_path:
            return

        self.image_path = file_path
        pixmap = QPixmap(file_path)
        self.original_image_label.setPixmap(
            pixmap.scaled(
                self.original_image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )
        self.detect_plate()

    def load_video(self) -> None:
        self.stop_camera()
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            "",
            "视频文件 (*.mp4 *.avi *.mov)",
        )
        if file_path:
            self.video_path = file_path
            self.detect_video()

    def toggle_camera(self) -> None:
        if not hasattr(self, "camera_index"):
            self.camera_index = 0

        if self.cap is None:
            self.cap = open_camera(self.camera_index)
            if self.cap is None:
                QMessageBox.warning(
                    self,
                    "警告",
                    f"无法打开摄像头{self.camera_index}!",
                )
                return
            self.camera_button.setText("关闭摄像头")
            self.timer.start(30)
        else:
            self.stop_camera()
            self.camera_button.setText("开启摄像头")

    def switch_camera(self) -> None:
        if not hasattr(self, "camera_index"):
            self.camera_index = 0

        next_index = find_available_camera(self.camera_index)
        if next_index is not None:
            self.camera_index = next_index

        if self.cap is None:
            return

        self.stop_camera()
        self.cap = open_camera(self.camera_index)
        if self.cap is not None:
            self.camera_button.setText("关闭摄像头")
            self.timer.start(30)
        else:
            QMessageBox.warning(
                self,
                "警告",
                f"无法打开摄像头{self.camera_index}!",
            )
            self.cap = None
            self.camera_button.setText("开启摄像头")

    def stop_camera(self) -> None:
        if self.cap is None:
            return
        self._release_camera()
        self.original_image_label.clear()
        self.plate_image_label.clear()
        self.plate_text_left.setText("车牌：")
        self.plate_text_right.setText("类型：")
        self.original_image_label.setStyleSheet(ORIGINAL_IMAGE_STYLE)
        self.plate_image_label.setStyleSheet(PLATE_IMAGE_STYLE)

    def _release_camera(self) -> None:
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._camera_session = None
        self._camera_session_algorithm = ""

    def update_frame(self) -> None:
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        now = time.time()
        if not self._detect_busy and now - self._last_detect_time >= self._detect_interval:
            self._detect_busy = True
            try:
                self._last_result = self.process_frame(frame)
            finally:
                self._detect_busy = False
                self._last_detect_time = time.time()

        plate_img, plate_text, plate_box, plate_color = self._last_result
        if plate_box is not None:
            frame = annotate_frame(
                frame,
                plate_box,
                plate_text,
                plate_color,
                self._current_box_color(),
            )

        self.display_frame(frame, self.original_image_label)
        if plate_img is not None:
            self.display_frame(plate_img, self.plate_image_label)

        self._update_stream_text(plate_text)
        display_text = self._display_text if self._display_text else (plate_text or "未识别到车牌")
        self.plate_text_left.setText(f"车牌：{display_text}")
        self.plate_text_right.setText(f"类型：{plate_color}" if plate_color else "类型：")

        if is_successful_plate_text(plate_text, streaming=True):
            self.speak_plate_info(plate_text)

    def _update_stream_text(self, plate_text: str) -> None:
        if plate_text and plate_text != "未识别到车牌":
            if plate_text == self._cand_text:
                self._cand_count += 1
            else:
                self._cand_text = plate_text
                self._cand_count = 1
            if self._cand_count >= 3:
                self._display_text = self._cand_text
                self._missing_frames = 0
            return

        self._missing_frames += 1
        if self._missing_frames > 15:
            self._display_text = ""
            self._cand_text = ""
            self._cand_count = 0

    def detect_plate(self) -> None:
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先加载图片!")
            return

        try:
            session = RecognitionSession(self._current_algorithm())
            result = session.recognize_image(self.image_path)
            source = read_image(self.image_path)

            if source is not None:
                annotated = source.copy()
                if result.box is not None:
                    annotated = annotate_frame(
                        annotated,
                        result.box,
                        result.text,
                        result.color,
                        self._current_box_color(),
                    )
                self.display_frame(annotated, self.original_image_label)

            plate_display = prepare_plate_image(result.plate_image)
            if plate_display is None:
                plate_display = crop_plate(source, result.box)
            self._show_plate_preview(plate_display)

            plate_color = result.color or "未知"
            self.plate_text_left.setText(f"车牌：{result.text if result.text else ''}")
            self.plate_text_right.setText(f"类型：{plate_color}")

            self.detection_count += 1
            if is_successful_plate_text(result.text):
                self.successful_detections += 1
                self.speak_plate_info(result.text)
            self.update_status_display()
        except Exception as error:
            QMessageBox.critical(
                self,
                "错误",
                f"检测过程中发生错误:\n{error}",
            )
            print(f"Error: {error}")

    def _show_plate_preview(self, plate_image) -> None:
        if plate_image is not None:
            self.display_frame(plate_image, self.plate_image_label)
        else:
            self.plate_image_label.clear()
            self.plate_image_label.setText("车牌区域预览")
        self.plate_image_label.setStyleSheet(PLATE_IMAGE_STYLE)

    def detect_video(self) -> None:
        if not self.video_path:
            QMessageBox.warning(self, "警告", "请先加载视频!")
            return

        cap = None
        try:
            session = RecognitionSession(self._current_algorithm())
            cap = cv2.VideoCapture(self.video_path)
            video_success = False
            final_plate_text = ""
            final_plate_color = ""

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_path = write_temporary_image(frame, prefix="video_frame_")
                try:
                    result = session.recognize_video_frame(frame, frame_path)
                    if result.box is not None:
                        frame = annotate_frame(
                            frame,
                            result.box,
                            result.text,
                            result.color,
                            self._current_box_color(),
                        )
                    self.display_frame(frame, self.original_image_label)
                    self._show_plate_preview(result.plate_image)
                    self.plate_text_left.setText(f"车牌：{result.text}")
                    self.plate_text_right.setText(
                        f"类型：{result.color}" if result.color else "类型："
                    )

                    if is_successful_plate_text(result.text, streaming=True):
                        video_success = True
                        final_plate_text = result.text
                        final_plate_color = result.color
                        self.speak_plate_info(result.text)
                finally:
                    remove_file(frame_path)

                QApplication.processEvents()
                cv2.waitKey(10)

            if video_success:
                self.detection_count += 1
                self.successful_detections += 1
                self.plate_text_left.setText(f"车牌：{final_plate_text}")
                self.plate_text_right.setText(f"类型：{final_plate_color}")
                self.update_status_display()
        except Exception as error:
            QMessageBox.critical(
                self,
                "错误",
                f"检测过程中发生错误:\n{error}",
            )
            print(f"Error: {error}")
        finally:
            if cap is not None:
                cap.release()

    def process_frame(self, frame):
        try:
            session = self._get_camera_session()
            frame_path = write_temporary_image(frame, prefix="camera_frame_")
            try:
                result = session.recognize_camera_frame(frame, frame_path)
            finally:
                remove_file(frame_path)
            return (
                result.plate_image,
                result.text,
                result.box,
                result.color,
            )
        except Exception as error:
            print(f"Error: {error}")
            return None, "检测失败", None, ""

    def _get_camera_session(self) -> RecognitionSession:
        algorithm = self._current_algorithm()
        if self._camera_session is None or self._camera_session_algorithm != algorithm:
            self._camera_session = RecognitionSession(algorithm)
            self._camera_session_algorithm = algorithm
        return self._camera_session


# Backwards-compatible name used by earlier imports and external scripts.
LicensePlateDetectionApp = LicensePlatePage
