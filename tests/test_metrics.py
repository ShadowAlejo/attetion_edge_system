import numpy as np
from src.metrics.ear_calculator import EarCalculator
from src.metrics.attention_index import AttentionIndexModel, AlertLevel


def test_ear_drowsy_detection():
    calc = EarCalculator(ear_threshold=0.5, drowsy_frames=3)
    for _ in range(3):
        state = calc.update(0.1)
    assert state["is_drowsy"] is True


def test_attention_index_critical_on_drowsy():
    model = AttentionIndexModel()
    event = model.compute(track_id=1, yaw=0, pitch=0, gaze_in_cone=True,
                           gaze_angle_dev=0, is_drowsy=True, closed_frames=20,
                           drowsy_frames_limit=15)
    assert event.level == AlertLevel.CRITICAL