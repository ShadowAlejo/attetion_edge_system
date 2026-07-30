"""Filtro post-detección para descartar falsos positivos tipo sombra."""
import cv2
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class ShadowFilter:
    """
    Distingue sombras de personas reales comparando la región candidata
    contra el fondo inmediato, en vez de exigir umbrales absolutos de
    textura (que descartaban ropa lisa iluminada de forma pareja).
    """

    def __init__(self, min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 5.0,
                 min_score: int = 1):
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_score = min_score  # cuántas señales positivas se requieren (de 3)

    def _aspect_ratio_valid(self, bbox: Tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = bbox
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        ratio = h / w
        return self.min_aspect_ratio <= ratio <= self.max_aspect_ratio

    def _region_stats(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        x1, y1, x2, y2 = bbox
        h_img, w_img = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        texture_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / edges.size
        mean_brightness = float(np.mean(gray))
        std_brightness = float(np.std(gray))

        return texture_var, edge_density, mean_brightness, std_brightness

    def _background_brightness(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        h_img, w_img = frame.shape[:2]
        margin = int((x2 - x1) * 0.3)
        bx1, bx2 = max(0, x1 - margin), min(w_img, x2 + margin)
        by1 = max(0, y1 - margin)
        by2 = y1
        if by2 <= by1 or bx2 <= bx1:
            return 128.0
        strip = frame[by1:by2, bx1:bx2]
        return float(np.mean(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)))

    def is_valid_person(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        if not self._aspect_ratio_valid(bbox):
            x1, y1, x2, y2 = bbox
            w, h = max(x2 - x1, 1), max(y2 - y1, 1)
            logger.warning(f"[ShadowFilter] Rechazado por aspect_ratio={h/w:.2f} bbox={bbox}")
            return False

        stats = self._region_stats(frame, bbox)
        if stats is None:
            logger.warning(f"[ShadowFilter] Rechazado: región inválida bbox={bbox}")
            return False
        texture_var, edge_density, mean_brightness, std_brightness = stats
        bg_brightness = self._background_brightness(frame, bbox)

        score = 0
        if std_brightness > 12.0:
            score += 1
        if abs(mean_brightness - bg_brightness) > 8.0 or std_brightness > 15.0:
            score += 1
        if edge_density > 0.010 or texture_var > 30.0:
            score += 1

        logger.warning(
            f"[ShadowFilter] score={score}/3 | texture={texture_var:.1f} "
            f"edges={edge_density:.4f} brillo={mean_brightness:.1f} "
            f"std_brillo={std_brightness:.1f} bg={bg_brightness:.1f} bbox={bbox}"
        )

        return score >= self.min_score

    def filter_detections(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]]
                           ) -> List[Tuple[int, int, int, int]]:
        return [b for b in bboxes if self.is_valid_person(frame, b)]