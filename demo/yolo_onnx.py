"""YOLO on ONNX Runtime, without the training framework.

The whole on-device pipeline in one file: resize the frame to the network
input, run the network, turn its raw output into boxes (and body keypoints).

Reads Ultralytics ONNX exports of detect and pose models:
  - end-to-end heads (YOLO26):  output [1, N, 6 + keypoints], no NMS needed
  - classic heads (YOLOv8/11):  output [1, 4 + classes + keypoints, anchors], needs NMS
"""
import ast
import time
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

STRIDE = 32
FLOOR = 0.05  # boxes scored below this are dropped right away


@dataclass
class Result:
    boxes: np.ndarray             # [n, 4] x1, y1, x2, y2 in frame pixels, best first
    scores: np.ndarray            # [n]
    classes: np.ndarray           # [n] class index
    keypoints: np.ndarray | None  # [n, k, 3] x, y, confidence (pose models only)
    candidates: int               # how many boxes the network proposed
    net_input: np.ndarray         # the image the network actually saw (BGR)
    net_ms: float                 # time spent inside the network


class Yolo:
    def __init__(self, path, imgsz=640):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta.get("names", "{}"))
        self.kpt_shape = tuple(ast.literal_eval(meta.get("kpt_shape", "(0, 0)")))
        h, w = inp.shape[2], inp.shape[3]
        # A model exported with a fixed input keeps it; a dynamic one takes imgsz.
        self.fixed = (h, w) if isinstance(h, int) and isinstance(w, int) else None
        self.imgsz = imgsz

    def _letterbox(self, frame):
        """Shrink the frame to the network input, keeping proportions; pad with grey."""
        h, w = frame.shape[:2]
        if self.fixed:
            th, tw = self.fixed
            r = min(th / h, tw / w)
            nh, nw = round(h * r), round(w * r)
        else:
            r = self.imgsz / max(h, w)
            nh, nw = round(h * r), round(w * r)
            th, tw = -(-nh // STRIDE) * STRIDE, -(-nw // STRIDE) * STRIDE
        top, left = (th - nh) // 2, (tw - nw) // 2
        canvas = np.full((th, tw, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        return canvas, r, left, top

    def __call__(self, frame, iou=0.5):
        net_input, r, left, top = self._letterbox(frame)
        # BGR uint8 HxWx3 -> RGB float 1x3xHxW in 0..1
        blob = np.ascontiguousarray(net_input[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255

        t = time.perf_counter()
        out = self.session.run(None, {self.input_name: blob})[0][0]
        net_ms = (time.perf_counter() - t) * 1000

        nk = self.kpt_shape[0] * self.kpt_shape[1]
        if out.shape[0] > out.shape[1]:
            # End-to-end head: every row is already one box, x1 y1 x2 y2 score class.
            boxes, scores, classes, kpts = out[:, :4], out[:, 4], out[:, 5], out[:, 6:6 + nk]
            keep = scores >= FLOOR
        else:
            # Classic head: one column per anchor, cx cy w h + a score for every class.
            out = out.T
            nc = out.shape[1] - 4 - nk
            scores, classes = out[:, 4:4 + nc].max(1), out[:, 4:4 + nc].argmax(1)
            cx, cy, w, h = out[:, :4].T
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
            kpts = out[:, 4 + nc:]
            # Many anchors fire on the same object; NMS keeps the best box of each pile.
            xywh = np.stack([boxes[:, 0], boxes[:, 1], w, h], 1)
            keep = np.asarray(
                cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), classes.tolist(), FLOOR, iou), int
            ).reshape(-1)
        candidates = len(out)

        boxes, scores, classes, kpts = boxes[keep], scores[keep], classes[keep].astype(int), kpts[keep]
        order = scores.argsort()[::-1]
        boxes, scores, classes, kpts = boxes[order], scores[order], classes[order], kpts[order]

        # Back from network-input pixels to frame pixels.
        fh, fw = frame.shape[:2]
        boxes = (boxes - [left, top, left, top]) / r
        boxes = boxes.clip(0, [fw, fh, fw, fh])
        if nk:
            kpts = kpts.reshape(-1, *self.kpt_shape).copy()
            kpts[..., 0] = (kpts[..., 0] - left) / r
            kpts[..., 1] = (kpts[..., 1] - top) / r
        else:
            kpts = None
        return Result(boxes, scores, classes, kpts, candidates, net_input, net_ms)
