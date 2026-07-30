import numpy as np
from src.core.preprocessor import Preprocessor


def test_letterbox_preserves_target_size():
    pre = Preprocessor(target_size=(640, 640))
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    canvas, scale, pad = pre.letterbox(dummy)
    assert canvas.shape[:2] == (640, 640)
    assert 0 < scale <= 1.0


def test_clahe_output_shape_matches_input():
    pre = Preprocessor()
    dummy = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    result = pre.apply_clahe_adaptive(dummy)
    assert result.shape == dummy.shape