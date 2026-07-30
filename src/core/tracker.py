"""ByteTrack simplificado + Filtro de Kalman + Stride dinámico K."""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from filterpy.kalman import KalmanFilter


def iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (area1 + area2 - inter + 1e-6)


@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    kf: KalmanFilter
    age: int = 0
    hits: int = 1
    time_since_update: int = 0
    stride_k: int = 3
    frames_since_infer: int = 0

    def predict(self):
        self.kf.predict()
        cx, cy, w, h = self.kf.x[:4].flatten()
        self.bbox = (int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
        self.time_since_update += 1

    def update(self, bbox: Tuple[int, int, int, int]):
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        self.kf.update(np.array([cx, cy, w, h]))
        self.bbox = bbox
        self.hits += 1
        self.time_since_update = 0


def _make_kf(bbox: Tuple[int, int, int, int]) -> KalmanFilter:
    kf = KalmanFilter(dim_x=8, dim_z=4)
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    kf.x[:4] = np.array([[cx], [cy], [w], [h]])
    kf.F = np.eye(8)
    for i in range(4):
        kf.F[i, i + 4] = 1.0
    kf.H = np.zeros((4, 8))
    kf.H[:4, :4] = np.eye(4)
    kf.P *= 10.0
    kf.R *= 5.0
    kf.Q *= 0.01
    return kf


class ByteTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30,
                 min_stride: int = 1, max_stride: int = 8, base_stride: int = 3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_stride = min_stride
        self.max_stride = max_stride
        self.base_stride = base_stride
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def _adjust_stride(self, track: Track, matched: bool):
        """Ajusta el stride dinámico K según la estabilidad del track (movimiento/oclusión)."""
        if matched:
            track.stride_k = min(track.stride_k + 1, self.max_stride)
        else:
            track.stride_k = max(track.stride_k - 1, self.min_stride)

    def update(self, detections: List[Tuple[int, int, int, int]]) -> List[Track]:
        for t in self.tracks.values():
            t.predict()

        unmatched_dets = list(range(len(detections)))
        matched_ids = set()

        for tid, track in list(self.tracks.items()):
            best_iou, best_idx = 0.0, -1
            for di in unmatched_dets:
                score = iou(track.bbox, detections[di])
                if score > best_iou:
                    best_iou, best_idx = score, di
            if best_iou >= self.iou_threshold:
                track.update(detections[best_idx])
                unmatched_dets.remove(best_idx)
                matched_ids.add(tid)
                self._adjust_stride(track, matched=True)
            else:
                self._adjust_stride(track, matched=False)

        for di in unmatched_dets:
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = Track(track_id=tid, bbox=detections[di],
                                      kf=_make_kf(detections[di]), stride_k=self.base_stride)

        to_remove = [tid for tid, t in self.tracks.items() if t.time_since_update > self.max_age]
        for tid in to_remove:
            del self.tracks[tid]

        return list(self.tracks.values())

    def should_infer_face(self, track: Track) -> bool:
        """Determina si en este frame corresponde re-inferir rostro según stride K."""
        track.frames_since_infer += 1
        if track.frames_since_infer >= track.stride_k:
            track.frames_since_infer = 0
            return True
        return False