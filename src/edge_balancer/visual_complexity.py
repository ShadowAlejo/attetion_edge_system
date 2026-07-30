"""Calculador del Índice de Complejidad Visual C_vis."""
import numpy as np
import cv2
from dataclasses import dataclass


@dataclass
class ComplexityResult:
    c_vis: float
    n_pers: int
    entropy: float
    flow_magnitude: float
    occlusion_ratio: float


class VisualComplexityCalculator:
    def __init__(self, w_pers: float = 0.35, w_entropy: float = 0.25,
                 w_flow: float = 0.2, w_occlusion: float = 0.2,
                 max_persons_norm: int = 15):
        self.w_pers = w_pers
        self.w_entropy = w_entropy
        self.w_flow = w_flow
        self.w_occlusion = w_occlusion
        self.max_persons_norm = max_persons_norm
        self._prev_gray = None

    def _entropy(self, gray_frame: np.ndarray) -> float:
        hist = cv2.calcHist([gray_frame], [0], None, [256], [0, 256])
        hist_norm = hist.ravel() / (hist.sum() + 1e-6)
        hist_norm = hist_norm[hist_norm > 0]
        ent = -np.sum(hist_norm * np.log2(hist_norm))
        return float(ent / 8.0)  # normalizado a [0,1] (máx teórico ~8 bits)

    def _optical_flow_magnitude(self, gray_frame: np.ndarray) -> float:
        if self._prev_gray is None:
            self._prev_gray = gray_frame
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray_frame, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        self._prev_gray = gray_frame
        return float(np.clip(np.mean(mag) / 10.0, 0.0, 1.0))

    def _occlusion_ratio(self, bboxes: list) -> float:
        """Estima solapamiento entre bboxes de personas como proxy de oclusión."""
        if len(bboxes) < 2:
            return 0.0
        overlaps = 0
        total_pairs = 0
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                total_pairs += 1
                b1, b2 = bboxes[i], bboxes[j]
                x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                if x2 > x1 and y2 > y1:
                    overlaps += 1
        return overlaps / max(total_pairs, 1)

    def compute(self, frame: np.ndarray, person_bboxes: list) -> ComplexityResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        n_pers = len(person_bboxes)
        n_pers_norm = min(n_pers / self.max_persons_norm, 1.0)
        entropy = self._entropy(gray)
        flow_mag = self._optical_flow_magnitude(gray)
        occlusion = self._occlusion_ratio(person_bboxes)

        c_vis = (self.w_pers * n_pers_norm + self.w_entropy * entropy +
                  self.w_flow * flow_mag + self.w_occlusion * occlusion)

        return ComplexityResult(c_vis=round(float(c_vis), 4), n_pers=n_pers,
                                 entropy=entropy, flow_magnitude=flow_mag,
                                 occlusion_ratio=occlusion)