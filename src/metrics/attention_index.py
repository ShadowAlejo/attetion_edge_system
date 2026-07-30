"""Modelo compuesto de Índice de Atención A_i(t) con ponderación por confianza."""
from dataclasses import dataclass
from enum import Enum
import time


class AlertLevel(Enum):
    NONE = "none"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class AttentionEvent:
    timestamp: float
    track_id: int
    attention_index: float
    attention_percentage: float   # NUEVO: 0-100
    level: AlertLevel
    reason: str


class AttentionIndexModel:
    def __init__(self, w_pose: float = 0.4, w_gaze: float = 0.4, w_ear: float = 0.2,
                 alert_threshold: float = 0.4,
                 yaw_limit_deg: float = 45.0, pitch_limit_deg: float = 40.0,
                 max_reprojection_error: float = 50.0,
                 pitch_offset_deg: float = 15.0):
        self.w_pose = w_pose
        self.w_gaze = w_gaze
        self.w_ear = w_ear
        self.alert_threshold = alert_threshold
        self.yaw_limit_deg = yaw_limit_deg
        self.pitch_limit_deg = pitch_limit_deg
        self.max_reprojection_error = max_reprojection_error
        self.pitch_offset_deg = pitch_offset_deg

    def _pose_factor(self, yaw: float, pitch: float) -> float:
        yaw_score = max(0.0, 1.0 - abs(yaw) / self.yaw_limit_deg)
        adjusted_pitch = pitch - self.pitch_offset_deg
        pitch_score = max(0.0, 1.0 - abs(adjusted_pitch) / self.pitch_limit_deg)
        return min(yaw_score, pitch_score)

    def _gaze_factor(self, in_focal_cone: bool, angle_deviation_deg: float,
                      cone_limit_deg: float = 15.0) -> float:
        if in_focal_cone:
            return 1.0
        return max(0.0, 1.0 - (angle_deviation_deg - cone_limit_deg) / 90.0)

    def _ear_factor(self, is_drowsy: bool, closed_frames: int, drowsy_frames_limit: int) -> float:
        if is_drowsy:
            return 0.0
        return max(0.0, 1.0 - closed_frames / drowsy_frames_limit)

    def _pose_confidence_weight(self, reprojection_error: float) -> float:
        """Pesa menos la pose si el ajuste PnP tuvo alto error de reproyección
        (rostro en ángulo extremo, oclusión parcial, landmarks poco fiables)."""
        return max(0.2, 1.0 - reprojection_error / (self.max_reprojection_error * 2))

    def compute(self, track_id: int, yaw: float, pitch: float,
                gaze_in_cone: bool, gaze_angle_dev: float,
                is_drowsy: bool, closed_frames: int, drowsy_frames_limit: int,
                reprojection_error: float = 0.0, debounced_alert: bool = True) -> AttentionEvent:
        pose_f = self._pose_factor(yaw, pitch)
        gaze_f = self._gaze_factor(gaze_in_cone, gaze_angle_dev)
        ear_f = self._ear_factor(is_drowsy, closed_frames, drowsy_frames_limit)

        pose_conf = self._pose_confidence_weight(reprojection_error)
        # Redistribuye el peso de pose/gaze hacia EAR si la pose es poco confiable
        w_pose_eff = self.w_pose * pose_conf
        w_gaze_eff = self.w_gaze * pose_conf
        w_ear_eff = self.w_ear + (self.w_pose - w_pose_eff) + (self.w_gaze - w_gaze_eff)

        a_i = w_pose_eff * pose_f + w_gaze_eff * gaze_f + w_ear_eff * ear_f

        level = AlertLevel.NONE
        reason = "atención normal"

        # Solo se emite alerta si el debouncer confirma persistencia temporal
        if is_drowsy and debounced_alert:
            level = AlertLevel.CRITICAL
            reason = "somnolencia detectada (confirmada)"
        elif a_i < self.alert_threshold and debounced_alert:
            level = AlertLevel.WARNING
            reason = "índice de atención bajo (confirmado)"

        attention_pct = round(a_i * 100, 1)
        return AttentionEvent(timestamp=time.time(), track_id=track_id,
                            attention_index=round(a_i, 4),
                            attention_percentage=attention_pct,
                            level=level, reason=reason)