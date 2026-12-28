"""Replaceable aircraft detectors.

* ``OnnxYoloDetector`` -- runs a user-supplied YOLO-format ONNX model (e.g. a
  YOLOv8/YOLO11 export trained on aircraft). No model ships with KAGE LIVE; see
  ``models/README.md``.
* ``ContrastBlobDetector`` -- a classical heuristic that finds small compact
  objects contrasting with their local background (aircraft against sky). It is
  NOT a trained model: it has no notion of "aircraft" and will also fire on
  birds, flak, HUD markers, terrain detail and cloud edges. Its confidences are
  capped low to reflect that.
* ``NullDetector`` -- detection disabled.

Detectors never assign identity or affiliation: every detection is an
"aircraft-like object" of unknown side.
"""
from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from app.common.models import Detection

log = logging.getLogger(__name__)

HEURISTIC_MAX_CONFIDENCE = 0.6


class Detector(ABC):
    name: str = "detector"
    kind: str = "none"           # trained-model | heuristic | none
    available: bool = True
    status_message: str = ""
    last_inference_ms: float = 0.0

    @abstractmethod
    def detect(self, image: np.ndarray, timestamp: float,
               mask_rects: Sequence[tuple[int, int, int, int]] = ()) -> list[Detection]:
        ...


class NullDetector(Detector):
    name = "none"
    kind = "none"

    def __init__(self, reason: str = "detection disabled") -> None:
        self.status_message = reason

    def detect(self, image, timestamp, mask_rects=()):
        return []


class ContrastBlobDetector(Detector):
    name = "heuristic-contrast"
    kind = "heuristic"

    def __init__(self, conf_threshold: float = 0.2, min_area: int = 5, max_frac: float = 0.22,
                 background_kernel: int = 31) -> None:
        self.conf_threshold = conf_threshold
        self.min_area = min_area
        self.max_frac = max_frac
        self.k = background_kernel | 1
        self.status_message = ("heuristic contrast detector (not a trained model; "
                               "expect false positives on clutter)")

    def detect(self, image, timestamp, mask_rects=()):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape
        bg = cv2.blur(gray, (self.k, self.k))
        diff = cv2.absdiff(gray, bg)
        # Adaptive threshold above the frame's own noise floor.
        noise = float(np.median(diff)) * 1.5 + 6.0
        thr = max(18.0, noise * 2.5)
        _, binary = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
        for (x, y, rw, rh) in mask_rects:
            binary[max(0, y):max(0, y + rh), max(0, x):max(0, x + rw)] = 0
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        binary = cv2.dilate(binary, np.ones((3, 3), np.uint8))
        n, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        out: list[Detection] = []
        max_dim = self.max_frac * w
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < self.min_area or bw > max_dim or bh > max_dim:
                continue
            fill = area / float(bw * bh)
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if fill < 0.12 or aspect > 8.0:
                continue
            patch = diff[y:y + bh, x:x + bw]
            contrast = float(patch.max())
            size_q = min(1.0, area / 40.0)
            conf = HEURISTIC_MAX_CONFIDENCE * min(1.0, contrast / 70.0) * (0.5 + 0.5 * size_q)
            if conf < self.conf_threshold:
                continue
            out.append(Detection((float(x), float(y), float(bw), float(bh)), conf, timestamp,
                                 "aircraft-like object", self.name))
        out.sort(key=lambda d: -d.confidence)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return out[:12]


class OnnxYoloDetector(Detector):
    """YOLOv8-style ONNX export: output (1, 4 + num_classes, N) with cx, cy, w, h."""

    name = "onnx-yolo"
    kind = "trained-model"

    def __init__(self, model_path: str | Path, conf_threshold: float = 0.35, use_gpu: bool = True,
                 class_ids: Optional[Sequence[int]] = None, nms_iou: float = 0.45) -> None:
        import onnxruntime as ort  # optional dependency
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        providers = ["CPUExecutionProvider"]
        if use_gpu:
            avail = ort.get_available_providers()
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if p in avail:
                    providers.insert(0, p)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")  # don't starve other threads
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_size = (int(shape[3]) if isinstance(shape[3], int) else 640,
                           int(shape[2]) if isinstance(shape[2], int) else 640)
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou
        self.class_ids = set(class_ids) if class_ids else None
        self.provider = self.session.get_providers()[0]
        self.status_message = f"ONNX model {self.model_path.name} on {self.provider}"

    def _letterbox(self, img: np.ndarray):
        tw, th = self.input_size
        h, w = img.shape[:2]
        r = min(tw / w, th / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((th, tw, 3), 114, np.uint8)
        px, py = (tw - nw) // 2, (th - nh) // 2
        canvas[py:py + nh, px:px + nw] = resized
        return canvas, r, px, py

    def detect(self, image, timestamp, mask_rects=()):
        t0 = time.perf_counter()
        canvas, r, px, py = self._letterbox(image)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        pred = self.session.run(None, {self.input_name: blob})[0]
        pred = np.squeeze(pred, 0)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> (N, 4 + nc)
        boxes, scores = pred[:, :4], pred[:, 4:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = conf >= self.conf_threshold
        if self.class_ids is not None:
            keep &= np.isin(cls, list(self.class_ids))
        boxes, conf = boxes[keep], conf[keep]
        out: list[Detection] = []
        if len(boxes):
            xywh = np.stack([(boxes[:, 0] - boxes[:, 2] / 2 - px) / r, (boxes[:, 1] - boxes[:, 3] / 2 - py) / r,
                             boxes[:, 2] / r, boxes[:, 3] / r], 1)
            idx = cv2.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), self.conf_threshold, self.nms_iou)
            for i in np.array(idx).flatten():
                x, y, w, h = (float(v) for v in xywh[i])
                cx, cy = x + w / 2, y + h / 2
                if any(mx <= cx <= mx + mw and my <= cy <= my + mh for mx, my, mw, mh in mask_rects):
                    continue
                out.append(Detection((x, y, w, h), float(conf[i]), timestamp, "aircraft", self.name))
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return out


def create_detector(choice: str, model_path: str, conf_threshold: float, use_gpu: bool,
                    base_dir: Optional[Path] = None) -> Detector:
    """Build the configured detector, falling back gracefully and recording why."""
    path = Path(model_path)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if choice == "none":
        return NullDetector("detection disabled in settings")
    if choice in ("auto", "onnx"):
        try:
            det = OnnxYoloDetector(path, conf_threshold, use_gpu)
            log.info("Detector: %s", det.status_message)
            return det
        except FileNotFoundError as exc:
            reason = str(exc)
        except ImportError:
            reason = "onnxruntime is not installed"
        except Exception as exc:  # noqa: BLE001 - corrupt/incompatible model
            reason = f"failed to load ONNX model: {exc}"
        log.warning("ONNX detector unavailable: %s", reason)
        if choice == "onnx":
            return NullDetector(f"ONNX detector unavailable: {reason}")
        det = ContrastBlobDetector()
        det.status_message = f"{det.status_message} -- fallback because {reason}"
        return det
    return ContrastBlobDetector()
