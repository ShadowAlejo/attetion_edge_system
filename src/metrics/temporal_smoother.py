"""Suavizado temporal (EMA) y debounce para estabilizar métricas ruidosas."""
from collections import deque, defaultdict
from typing import Dict


class ExponentialSmoother:
    """Suavizado exponencial por track_id para evitar jitter frame a frame."""
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._state: Dict[int, Dict[str, float]] = defaultdict(dict)

    def smooth(self, track_id: int, key: str, value: float) -> float:
        prev = self._state[track_id].get(key)
        if prev is None:
            self._state[track_id][key] = value
            return value
        smoothed = self.alpha * value + (1 - self.alpha) * prev
        self._state[track_id][key] = smoothed
        return smoothed

    def reset_track(self, track_id: int):
        self._state.pop(track_id, None)


class AlertDebouncer:
    """Exige N frames consecutivos por debajo del umbral antes de emitir alerta real."""
    def __init__(self, consecutive_frames: int = 5, history_size: int = 30):
        self.consecutive_frames = consecutive_frames
        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=history_size))

    def register(self, track_id: int, is_alert_condition: bool) -> bool:
        """Retorna True solo si la condición se mantuvo estable las últimas N frames."""
        hist = self._history[track_id]
        hist.append(is_alert_condition)
        if len(hist) < self.consecutive_frames:
            return False
        return all(list(hist)[-self.consecutive_frames:])

    def reset_track(self, track_id: int):
        self._history.pop(track_id, None)