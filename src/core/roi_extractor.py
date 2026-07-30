"""Extractor de sub-tensores (ROIs) faciales con padding dinámico alpha."""
import numpy as np
from typing import Tuple


class RoiExtractor:
    def __init__(self, alpha: float = 0.25, min_size: int = 64):
        self.alpha = alpha
        self.min_size = min_size

    def extract(self, frame: np.ndarray,
                bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Extrae el tercio superior del bbox de persona (zona de cabeza) con padding dinámico."""
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        person_h = y2 - y1
        person_w = max(x2 - x1, 1)
        aspect_ratio = person_h / person_w
        
        # Extracción dinámica para webcams (cerca = ratio bajo -> extraer más)
        if aspect_ratio <= 1.3:
            crop_ratio = 0.85
        else:
            crop_ratio = 0.50
            
        head_y2 = y1 + int(person_h * crop_ratio)

        pad_x = int((x2 - x1) * self.alpha)
        pad_y = int((head_y2 - y1) * self.alpha)

        nx1 = max(0, x1 - pad_x)
        ny1 = max(0, y1 - pad_y)
        nx2 = min(w_img, x2 + pad_x)
        ny2 = min(h_img, head_y2 + pad_y)

        if (nx2 - nx1) < self.min_size or (ny2 - ny1) < self.min_size:
            nx2 = min(w_img, nx1 + self.min_size)
            ny2 = min(h_img, ny1 + self.min_size)

        roi = frame[ny1:ny2, nx1:nx2]
        return roi, (nx1, ny1, nx2, ny2)

    def adapt_alpha(self, motion_score: float):
        """Incrementa el padding si hay alta variación de movimiento entre frames."""
        self.alpha = float(np.clip(0.15 + 0.3 * motion_score, 0.1, 0.5))