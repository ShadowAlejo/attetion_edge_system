"""Cálculo del Vector de Mirada v_gaze y cono focal de atención."""
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class GazeResult:
    gaze_vector: np.ndarray
    in_focal_cone: bool
    angle_deviation_deg: float


class GazeTracker:
    def __init__(self, gaze_cone_deg: float = 15.0, pitch_offset_deg: float = 15.0):
        self.gaze_cone_deg = gaze_cone_deg
        # Vector Z original
        base_vector = np.array([0.0, 0.0, 1.0])
        # Rotar el vector de referencia hacia abajo (monitor)
        rad = np.radians(pitch_offset_deg)
        rot_x = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(rad), -np.sin(rad)],
            [0.0, np.sin(rad), np.cos(rad)]
        ])
        self.reference_vector = rot_x @ base_vector

    def compute_gaze_vector(self, rotation_vector: np.ndarray) -> np.ndarray:
        """Deriva el vector de mirada a partir de la matriz de rotación de la pose de cabeza."""
        import cv2
        rmat, _ = cv2.Rodrigues(rotation_vector)
        gaze = rmat @ self.reference_vector
        return gaze / (np.linalg.norm(gaze) + 1e-6)

    def evaluate_focal_cone(self, gaze_vector: np.ndarray,
                             target_vector: np.ndarray = None) -> GazeResult:
        target = target_vector if target_vector is not None else self.reference_vector
        cos_angle = np.clip(np.dot(gaze_vector, target), -1.0, 1.0)
        angle_deg = float(np.degrees(np.arccos(cos_angle)))
        in_cone = angle_deg <= self.gaze_cone_deg
        return GazeResult(gaze_vector=gaze_vector, in_focal_cone=in_cone,
                           angle_deviation_deg=angle_deg)