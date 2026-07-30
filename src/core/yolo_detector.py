"""Inferidor YOLO vía ONNXRuntime, filtrando únicamente Class ID 0 (Persona)."""
import numpy as np
import onnxruntime as ort
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    conf: float
    class_id: int


class YoloDetector:
    def __init__(self, weights_path: str, input_size=(640, 640),
                 conf_threshold: float = 0.45, iou_threshold: float = 0.5,
                 target_class_id: int = 0, use_gpu: bool = True):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(weights_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_class_id = target_class_id

    def _preprocess(self, letterboxed_bgr: np.ndarray) -> np.ndarray:
        img = letterboxed_bgr[:, :, ::-1].astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(img)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        idxs = scores.argsort()[::-1]
        keep = []
        while idxs.size > 0:
            i = idxs[0]
            keep.append(i)
            if idxs.size == 1:
                break
            xx1 = np.maximum(boxes[i, 0], boxes[idxs[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[idxs[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[idxs[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[idxs[1:], 3])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_o = (boxes[idxs[1:], 2] - boxes[idxs[1:], 0]) * (boxes[idxs[1:], 3] - boxes[idxs[1:], 1])
            iou = inter / (area_i + area_o - inter + 1e-6)
            idxs = idxs[1:][iou <= self.iou_threshold]
        return keep

    def infer(self, letterboxed_bgr: np.ndarray) -> List[Detection]:
        tensor = self._preprocess(letterboxed_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})[0]  # (1, 84, 8400) típico YOLO11
        preds = outputs[0].T  # (8400, 84)

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = np.max(class_scores, axis=1)

        mask = (confs >= self.conf_threshold) & (class_ids == self.target_class_id)
        boxes_xywh, confs = boxes_xywh[mask], confs[mask]
        if boxes_xywh.shape[0] == 0:
            return []

        x, y, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        boxes_xyxy = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)

        keep = self._nms(boxes_xyxy, confs)
        results = []
        for k in keep:
            x1, y1, x2, y2 = boxes_xyxy[k].astype(int)
            results.append(Detection(bbox=(x1, y1, x2, y2), conf=float(confs[k]),
                                      class_id=self.target_class_id))
        return results