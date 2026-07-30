"""Estimador de Pose de Cabeza (Pitch, Yaw, Roll) vía solvePnP."""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class HeadPose:
    pitch: float
    yaw: float
    roll: float
    rotation_vector: np.ndarray
    translation_vector: np.ndarray
    reprojection_error: float


class HeadPoseEstimator:
    def __init__(self, camera_matrix_path: str, model_points_3d: Dict[str, list]):
        try:
            self.camera_matrix = np.load(camera_matrix_path)
        except FileNotFoundError:
            self.camera_matrix = np.array([
                [800.0, 0.0, 320.0],
                [0.0, 800.0, 240.0],
                [0.0, 0.0, 1.0]
            ])
        self.dist_coeffs = np.zeros((4, 1))

        # IMPORTANTE: YuNet solo entrega 5 landmarks (ojos, nariz, boca),
        # no da la barbilla. Usamos un modelo 3D de 5 puntos consistente
        # con lo que YuNet realmente detecta.
        self.model_points = np.array([
            model_points_3d["right_eye_corner"],
            model_points_3d["left_eye_corner"],
            model_points_3d["nose_tip"],
            model_points_3d["right_mouth_corner"],
            model_points_3d["left_mouth_corner"],
        ], dtype=np.float64)

    def estimate(self, image_points: np.ndarray) -> HeadPose:
        """
        image_points debe venir EXACTAMENTE en este orden:
        [right_eye, left_eye, nose_tip, right_mouth, left_mouth]
        """
        success, rvec, tvec = cv2.solvePnP(
            self.model_points, image_points, self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )

        # Refinamiento iterativo para mejorar precisión con pocos puntos
        rvec, tvec = cv2.solvePnPRefineLM(
            self.model_points, image_points, self.camera_matrix, self.dist_coeffs, rvec, tvec
        )

        # Calcular error de reproyección como medida de confianza de la pose
        projected, _ = cv2.projectPoints(self.model_points, rvec, tvec,
                                          self.camera_matrix, self.dist_coeffs)
        error = float(np.mean(np.linalg.norm(
            projected.reshape(-1, 2) - image_points, axis=1)))

        rmat, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = self._rotation_matrix_to_euler(rmat)
        return HeadPose(pitch=pitch, yaw=yaw, roll=roll,
                         rotation_vector=rvec, translation_vector=tvec,
                         reprojection_error=error)

    @staticmethod
    def _rotation_matrix_to_euler(rmat: np.ndarray) -> Tuple[float, float, float]:
        sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        singular = sy < 1e-6
        if not singular:
            x = np.arctan2(rmat[2, 1], rmat[2, 2])
            y = np.arctan2(-rmat[2, 0], sy)
            z = np.arctan2(rmat[1, 0], rmat[0, 0])
        else:
            x = np.arctan2(-rmat[1, 2], rmat[1, 1])
            y = np.arctan2(-rmat[2, 0], sy)
            z = 0
        return np.degrees(x), np.degrees(y), np.degrees(z)