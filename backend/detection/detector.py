"""Person detection.

Backends
--------
* ``nanodet``  – NanoDet-Plus (COCO, 416x416) ONNX from OpenCV Zoo. ~17 ms/frame on 2 CPU cores.
* ``yolox``    – YOLOX-S (COCO, 640x640) ONNX from OpenCV Zoo. More accurate, ~130 ms/frame on CPU.
* ``ultralytics`` – YOLOv8/YOLO11 via the ``ultralytics`` package, if installed (optional, GPU friendly).

All backends return an (N, 5) float32 array ``[x1, y1, x2, y2, score]`` in original image pixels,
person class only. No face recognition or identity inference is performed anywhere in this project.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from backend import config
from backend.runtime import make_session

log = logging.getLogger("had.detector")
PERSON_CLASS = 0  # COCO index of "person"


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou_thr)
    return np.array(idx, dtype=int).reshape(-1)


class NanoDetPerson:
    name = "nanodet"
    size = 416

    def __init__(self, path=config.DETECTOR_NANODET, conf=config.PERSON_CONF, iou=0.45, threads=None):
        self.sess = make_session(path, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.conf, self.iou = conf, iou
        self.mean = np.array([103.53, 116.28, 123.675], np.float32)
        self.std = np.array([57.375, 57.12, 58.395], np.float32)
        self.strides = (8, 16, 32)
        self.reg_max = 7
        self.project = np.arange(self.reg_max + 1, dtype=np.float32)
        self.anchors = []
        for s in self.strides:
            n = self.size // s
            xv, yv = np.meshgrid(np.arange(n) * s, np.arange(n) * s)
            self.anchors.append(np.column_stack([xv.ravel() + 0.5 * (s - 1), yv.ravel() + 0.5 * (s - 1)]).astype(np.float32))

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        return canvas, r, top, left

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        canvas, r, top, left = self._letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        x = ((canvas.astype(np.float32) - self.mean) / self.std).transpose(2, 0, 1)[None]
        outs = self.sess.run(None, {self.inp: x})
        cls_out, box_out = outs[:3], outs[3:]
        all_boxes, all_scores = [], []
        for stride, cls, reg, anc in zip(self.strides, cls_out, box_out, self.anchors):
            sc = cls[0][:, PERSON_CLASS]
            keep = sc > self.conf
            if not keep.any():
                continue
            reg = reg[0][keep].reshape(-1, self.reg_max + 1)
            reg = np.exp(reg - reg.max(1, keepdims=True))
            reg = (reg / reg.sum(1, keepdims=True)) @ self.project
            d = reg.reshape(-1, 4) * stride
            a = anc[keep]
            b = np.column_stack([a[:, 0] - d[:, 0], a[:, 1] - d[:, 1], a[:, 0] + d[:, 2], a[:, 1] + d[:, 3]])
            all_boxes.append(b)
            all_scores.append(sc[keep])
        if not all_boxes:
            return np.zeros((0, 5), np.float32)
        boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
        k = _nms(boxes, scores, self.iou)
        boxes, scores = boxes[k], scores[k]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
        h, w = bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        return np.column_stack([boxes, scores]).astype(np.float32)


class YoloXPerson:
    name = "yolox"
    size = 640

    def __init__(self, path=config.DETECTOR_YOLOX, conf=config.PERSON_CONF, iou=0.5, threads=None):
        self.sess = make_session(path, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.conf, self.iou = conf, iou
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack([xv, yv], 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        canvas = np.full((self.size, self.size, 3), 114.0, np.float32)
        canvas[:int(h * r), :int(w * r)] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (int(w * r), int(h * r)))
        out = self.sess.run(None, {self.inp: canvas.transpose(2, 0, 1)[None]})[0][0]
        score = out[:, 4] * out[:, 5 + PERSON_CLASS]
        keep = score > self.conf
        if not keep.any():
            return np.zeros((0, 5), np.float32)
        o = out[keep]
        xy = (o[:, :2] + self.grids[keep]) * self.strides[keep]
        wh = np.exp(o[:, 2:4]) * self.strides[keep]
        boxes = np.column_stack([xy - wh / 2, xy + wh / 2]) / r
        sc = score[keep]
        k = _nms(boxes, sc, self.iou)
        boxes = boxes[k]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        return np.column_stack([boxes, sc[k]]).astype(np.float32)


class UltralyticsPerson:  # optional backend, only used if the package is installed
    name = "ultralytics"

    def __init__(self, weights="yolov8n.pt", conf=config.PERSON_CONF):
        from ultralytics import YOLO  # noqa: import inside so the dependency stays optional
        self.model = YOLO(weights)
        self.conf = conf

    def __call__(self, bgr):
        res = self.model.predict(bgr, classes=[0], conf=self.conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 5), np.float32)
        b = res.boxes.xyxy.cpu().numpy()
        s = res.boxes.conf.cpu().numpy()
        return np.column_stack([b, s]).astype(np.float32)


def build_detector(name: str | None = None, threads=None):
    name = (name or config.DETECTOR_NAME).lower()
    if name == "ultralytics":
        try:
            return UltralyticsPerson()
        except Exception as exc:
            log.warning("ultralytics backend unavailable (%s); using nanodet", exc)
            name = "nanodet"
    if name == "yolox":
        return YoloXPerson(threads=threads)
    return NanoDetPerson(threads=threads)
