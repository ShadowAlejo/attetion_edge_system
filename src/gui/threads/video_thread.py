"""Hilo asíncrono de captura, preprocesamiento e inferencia de video."""
import cv2
import time
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class VideoThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, dict)  # frame anotado + métricas
    error_occurred = pyqtSignal(str)

    def __init__(self, camera_index: int, pipeline, target_fps: int = 30):
        super().__init__()
        self._running = False
        self.camera_index = camera_index
        self.pipeline = pipeline  # objeto orquestador que integra core+metrics+balancer
        self.frame_interval = 1.0 / target_fps

    def run(self):
        self._running = True
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error_occurred.emit("No se pudo abrir la cámara.")
            return

        while self._running:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                self.error_occurred.emit("Fallo al leer frame de la cámara.")
                break

            try:
                annotated_frame, metrics = self.pipeline.process_frame(frame)
                self.frame_ready.emit(annotated_frame, metrics)
            except Exception as e:
                self.error_occurred.emit(f"Error en pipeline: {e}")

            elapsed = time.time() - t0
            sleep_time = max(0.0, self.frame_interval - elapsed)
            time.sleep(sleep_time)

        cap.release()

    def stop(self):
        self._running = False
        self.wait()