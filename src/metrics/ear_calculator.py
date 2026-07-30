"""Cálculo de proxy EAR mejorado, parpadeo y somnolencia."""
import numpy as np
from collections import deque
from typing import Tuple


class EarCalculator:
    def __init__(self, ear_threshold: float = 0.32, drowsy_frames: int = 15,
                 history_size: int = 60, calibration_frames: int = 30):
        self.ear_threshold = ear_threshold
        self.drowsy_frames = drowsy_frames
        self.closed_counter = 0
        self.blink_count = 0
        self.history = deque(maxlen=history_size)
        self.recent_ears = deque(maxlen=3)  # Filtro de mediana para evitar saltos por reflejo en lentes

        # Auto-calibración por persona: cada rostro tiene proporciones distintas.
        # Se calcula un baseline individual en los primeros N frames en vez de
        # usar un umbral fijo global, lo que reduce falsos positivos de somnolencia.
        self._calibration_samples = deque(maxlen=calibration_frames)
        self._baseline_ear = None
        self._is_calibrated = False

    @staticmethod
    def _euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return float(np.linalg.norm(np.array(p1) - np.array(p2)))

    def compute_ear_from_yunet(self, right_eye: Tuple[float, float],
                                left_eye: Tuple[float, float],
                                nose_tip: Tuple[float, float],
                                right_mouth: Tuple[float, float],
                                left_mouth: Tuple[float, float]) -> float:
        """
        Proxy geométrico mejorado: usa la relación entre la distancia
        inter-ocular (referencia estable de escala facial) y la distancia
        vertical ojo-boca, que varía más consistentemente al cerrar los
        párpados/inclinar la cabeza que el proxy anterior (ojo-nariz).
        """
        inter_ocular = self._euclidean(right_eye, left_eye)
        eye_mouth_r = self._euclidean(right_eye, right_mouth)
        eye_mouth_l = self._euclidean(left_eye, left_mouth)
        avg_eye_mouth = (eye_mouth_r + eye_mouth_l) / 2.0

        # Normalizado por inter_ocular para ser invariante a distancia a cámara
        ear_proxy = inter_ocular / (avg_eye_mouth + 1e-6)
        return ear_proxy

    def _calibrate(self, ear_value: float):
        self._calibration_samples.append(ear_value)
        if len(self._calibration_samples) >= self._calibration_samples.maxlen:
            self._baseline_ear = float(np.median(self._calibration_samples))
            self._is_calibrated = True

    def update(self, ear_value: float, confidence: float = 1.0,
               min_confidence: float = 0.5) -> dict:
        # Descarta lecturas de baja confianza (rostro parcialmente ocluido/borroso)
        if confidence < min_confidence:
            return {
                "ear": ear_value, "is_closed": False, "is_drowsy": False,
                "blink_count": self.blink_count, "closed_frames": self.closed_counter,
                "low_confidence": True
            }

        if not self._is_calibrated:
            self._calibrate(ear_value)

        self.recent_ears.append(ear_value)
        smoothed_ear = float(np.median(self.recent_ears))
        self.history.append(smoothed_ear)

        # Umbral relativo al baseline individual una vez calibrado
        # Desactivado temporalmente: YuNet (5 puntos) no puede medir apertura de párpados.
        # El proxy geométrico causa falsos positivos al inclinar la cabeza (ej. apoyar mentón en mano).
        is_closed = False # smoothed_ear < threshold

        if is_closed:
            self.closed_counter += 1
        else:
            if 1 <= self.closed_counter < self.drowsy_frames:
                self.blink_count += 1
            self.closed_counter = 0

        is_drowsy = self.closed_counter >= self.drowsy_frames

        return {
            "ear": ear_value, "is_closed": is_closed, "is_drowsy": is_drowsy,
            "blink_count": self.blink_count, "closed_frames": self.closed_counter,
            "low_confidence": False
        }