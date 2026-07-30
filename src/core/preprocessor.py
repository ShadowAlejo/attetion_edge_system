"""Letterboxing, conversión de espacio de color, CLAHE adaptativo y filtro Gaussiano."""
import cv2
import numpy as np
from typing import Tuple


class Preprocessor:
    def __init__(self, target_size: Tuple[int, int] = (640, 640),
                 use_clahe: bool = True, gaussian_kernel: Tuple[int, int] = (3, 3)):
        self.target_size = target_size
        self.use_clahe = use_clahe
        self.gaussian_kernel = gaussian_kernel
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def letterbox(self, image: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Redimensiona manteniendo aspect ratio y rellena con padding gris."""
        h, w = image.shape[:2]
        tw, th = self.target_size
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        return canvas, scale, (pad_x, pad_y)

    def to_lab(self, image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    def to_yuv(self, image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2YUV)

    def apply_clahe_adaptive(self, image: np.ndarray) -> np.ndarray:
        """Aplica CLAHE sobre el canal de luminancia (L en LAB)."""
        lab = self.to_lab(image)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_eq = self._clahe.apply(l_channel)
        merged = cv2.merge((l_eq, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def apply_gaussian(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, self.gaussian_kernel, 0)

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """Pipeline completo: CLAHE -> Gaussian -> Letterbox."""
        if self.use_clahe:
            frame = self.apply_clahe_adaptive(frame)
        frame = self.apply_gaussian(frame)
        return self.letterbox(frame)