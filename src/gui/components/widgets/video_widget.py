"""Canvas de OpenCV/QImage con overlays de bboxes y landmarks."""
import cv2
import numpy as np
from PyQt6.QtWidgets import QLabel
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt
import math


class VideoWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: #000000; border: 1px solid #33383e;")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def update_frame(self, frame_bgr: np.ndarray):
        rgb_image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.width(), self.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.setPixmap(pixmap)

    @staticmethod
    def draw_overlays(frame: np.ndarray, tracks: list, faces: list, attention_events: list) -> np.ndarray:
        annotated = frame.copy()
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (79, 209, 139), 2)
            cv2.putText(annotated, f"ID {track.track_id}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (79, 209, 139), 1)

        for face in faces:
            for point in [face.right_eye, face.left_eye, face.nose_tip,
                        face.right_mouth, face.left_mouth]:
                if math.isfinite(point[0]) and math.isfinite(point[1]):
                    try:
                        cv2.circle(annotated, (int(point[0]), int(point[1])), 2, (255, 200, 0), -1)
                    except (ValueError, OverflowError):
                        pass

        for event in attention_events:
            color = (0, 0, 255) if event.level.value == "critical" else (
                0, 165, 255) if event.level.value == "warning" else (79, 209, 139)
            cv2.putText(annotated, f"ID{event.track_id}: {event.attention_percentage:.0f}% atencion",
                        (10, 30 + event.track_id * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return annotated