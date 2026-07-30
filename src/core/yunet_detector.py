"""Inferidor YuNet reforzado: preprocesamiento adaptativo, multi-escala,
histórico de confianza y validación geométrica de landmarks."""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class FaceLandmarks:
    bbox: Tuple[int, int, int, int]
    conf: float
    right_eye: Tuple[float, float]
    left_eye: Tuple[float, float]
    nose_tip: Tuple[float, float]
    right_mouth: Tuple[float, float]
    left_mouth: Tuple[float, float]


class YuNetDetector:
    def __init__(self, weights_path: str, input_size=(320, 320),
                 conf_threshold: float = 0.6, nms_threshold: float = 0.3, top_k: int = 20,
                 enable_multiscale: bool = True, enable_enhancement: bool = True):
        self.detector = cv2.FaceDetectorYN.create(
            model=weights_path, config="", input_size=input_size,
            score_threshold=conf_threshold, nms_threshold=nms_threshold, top_k=top_k
        )
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.enable_multiscale = enable_multiscale
        self.enable_enhancement = enable_enhancement
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))

        # Escalas relativas del ROI a probar si la detección inicial falla.
        # ROI más grande ayuda con rostros parcialmente cortados; más pequeño
        # ayuda cuando el rostro ocupa casi todo el ROI (muy cerca de cámara).
        self._retry_scales = [1.0, 1.5, 0.75, 0.5, 0.35]

    # ------------------------------------------------------------------
    def _enhance_low_light(self, roi: np.ndarray) -> np.ndarray:
        """Mejora contraste en condiciones de poca luz sin sobre-procesar
        rostros ya bien iluminados (se activa solo si el brillo medio es bajo)."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))

        if mean_brightness > 90:
            return roi  # suficiente luz, no tocar (evita artefactos)

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = self._clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        # Gamma correction adicional si sigue muy oscuro tras CLAHE
        if mean_brightness < 50:
            gamma = 1.8
            inv_gamma = 1.0 / gamma
            table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
            enhanced = cv2.LUT(enhanced, table)

        return enhanced

    def _resize_roi(self, roi: np.ndarray, scale: float) -> Tuple[np.ndarray, float]:
        if scale == 1.0:
            return roi, 1.0
        h, w = roi.shape[:2]
        new_w, new_h = max(int(w * scale), 32), max(int(h * scale), 32)
        resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return resized, scale

    def _run_detector(self, roi: np.ndarray) -> Optional[np.ndarray]:
        if roi.size == 0:
            return None
        h, w = roi.shape[:2]
        if h < 20 or w < 20:
            return None
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(roi)
        if faces is None or len(faces) == 0:
            return None
        return faces

    def _validate_landmarks_geometry(self, landmarks: np.ndarray) -> bool:
        """Rechaza detecciones geométricamente imposibles (landmarks colapsados
        o cruzados, típico de falsos positivos en texturas repetitivas)."""
        right_eye, left_eye, nose, right_mouth, left_mouth = landmarks

        inter_ocular = np.linalg.norm(np.array(right_eye) - np.array(left_eye))
        if inter_ocular < 2.0:
            return False  # ojos casi en el mismo punto -> detección espuria

        # Los ojos deben estar por encima de la nariz, y la nariz por encima de la boca
        # Margen aumentado a -10 para tolerar lentes/gafas que bajan el centro estimado del ojo
        if not (nose[1] > right_eye[1] - 10 and nose[1] > left_eye[1] - 10):
            return False
        if not (right_mouth[1] > nose[1] - 2 and left_mouth[1] > nose[1] - 2):
            return False

        return True

    # ------------------------------------------------------------------
    def infer(self, roi: np.ndarray) -> Optional[FaceLandmarks]:
        if roi.size == 0:
            return None

        working_roi = roi
        if self.enable_enhancement:
            working_roi = self._enhance_low_light(roi)

        # Intento principal a escala 1.0
        faces = self._run_detector(working_roi)

        # Reintentos multi-escala solo si el intento principal falla
        used_scale = 1.0
        if faces is None and self.enable_multiscale:
            for scale in self._retry_scales[1:]:
                scaled_roi, used_scale = self._resize_roi(working_roi, scale)
                faces = self._run_detector(scaled_roi)
                if faces is not None:
                    break

        if faces is None:
            return None

        best = faces[np.argmax(faces[:, -1])]
        conf = float(best[-1])
        if conf < self.conf_threshold:
            return None

        x, y, bw, bh = best[0:4] / used_scale
        landmarks = (best[4:14].reshape(5, 2)) / used_scale

        if not self._validate_landmarks_geometry(landmarks):
            return None

        x, y, bw, bh = int(x), int(y), int(bw), int(bh)

        return FaceLandmarks(
            bbox=(x, y, x + bw, y + bh),
            conf=conf,
            right_eye=tuple(landmarks[0]),
            left_eye=tuple(landmarks[1]),
            nose_tip=tuple(landmarks[2]),
            right_mouth=tuple(landmarks[3]),
            left_mouth=tuple(landmarks[4]),
        )