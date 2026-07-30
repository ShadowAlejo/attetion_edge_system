"""Tracker Kalman ligero para landmarks faciales, asociado al track_id de persona."""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from filterpy.kalman import KalmanFilter


@dataclass
class FaceTrackState:
    kf: KalmanFilter
    last_conf: float
    misses: int = 0


def _make_landmark_kf(initial_point: Tuple[float, float]) -> KalmanFilter:
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.x[:2] = np.array([[initial_point[0]], [initial_point[1]]])
    kf.F = np.array([[1, 0, 1, 0],
                      [0, 1, 0, 1],
                      [0, 0, 0.5, 0],
                      [0, 0, 0, 0.5]])
    kf.H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]])
    kf.P *= 5.0
    kf.R *= 2.0
    kf.Q *= 0.05
    return kf


class FaceTracker:
    """
    Mantiene un filtro de Kalman por cada landmark (5 puntos) por track_id de
    persona. Si YuNet falla en un frame (oclusión momentánea, blur), se usa
    la predicción del Kalman en vez de descartar el rostro completo.
    """
    LANDMARK_NAMES = ["right_eye", "left_eye", "nose_tip", "right_mouth", "left_mouth"]

    def __init__(self, max_misses: int = 8):
        self.max_misses = max_misses
        self._states: Dict[int, Dict[str, FaceTrackState]] = {}

    def update(self, track_id: int, face) -> Dict[str, Tuple[float, float]]:
        """face puede ser None (detección fallida) o un FaceLandmarks válido."""
        if track_id not in self._states:
            if face is None:
                return {}
            self._states[track_id] = {
                name: FaceTrackState(kf=_make_landmark_kf(getattr(face, name)), last_conf=face.conf)
                for name in self.LANDMARK_NAMES
            }
            return {name: getattr(face, name) for name in self.LANDMARK_NAMES}

        states = self._states[track_id]
        result = {}

        if face is not None:
            for name in self.LANDMARK_NAMES:
                point = getattr(face, name)
                states[name].kf.predict()
                states[name].kf.update(np.array(point))
                states[name].misses = 0
                states[name].last_conf = face.conf
                cx, cy = states[name].kf.x[:2].flatten()
                result[name] = (float(cx), float(cy))
        else:
            # Sin detección este frame: usar predicción Kalman (mantiene continuidad)
            for name in self.LANDMARK_NAMES:
                states[name].kf.predict()
                states[name].misses += 1
                cx, cy = states[name].kf.x[:2].flatten()
                result[name] = (float(cx), float(cy))

        # Elimina el estado si lleva demasiados frames sin detección real
        if all(s.misses > self.max_misses for s in states.values()):
            del self._states[track_id]
            return {}

        return result

    def get_confidence(self, track_id: int) -> float:
        states = self._states.get(track_id)
        if not states:
            return 0.0
        return min(s.last_conf for s in states.values())

    def reset_track(self, track_id: int):
        self._states.pop(track_id, None)