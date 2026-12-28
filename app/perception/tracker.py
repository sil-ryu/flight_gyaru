"""Multi-object tracker in image space.

Each track runs an alpha-beta (constant-velocity) filter on its bounding-box
centre. Detections are associated to tracks greedily by a gated cost combining
distance-to-prediction and IoU. All motion estimates are *image-space* and
labelled INFERRED downstream: on-screen motion mixes target motion with the
user's own rotation and says nothing reliable about 3-D velocity or range.
"""
from __future__ import annotations

import itertools
import math
from collections import deque
from typing import Optional

from app.common.mathutil import iou
from app.common.models import Detection, TrackSnapshot


class _Track:
    def __init__(self, tid: int, det: Detection) -> None:
        self.id = tid
        x, y, w, h = det.bbox
        self.cx, self.cy = x + w / 2, y + h / 2
        self.w, self.h = w, h
        self.vx = self.vy = 0.0
        self.first_seen = self.last_seen = self.last_t = det.timestamp
        self.hits = 1
        self.misses = 0
        self.det_conf = det.confidence
        self.resid = 0.0
        self.history: deque = deque([(det.timestamp, self.cx, self.cy, math.sqrt(w * h))], maxlen=90)

    def predict(self, t: float) -> tuple[float, float]:
        dt = max(0.0, t - self.last_t)
        return self.cx + self.vx * dt, self.cy + self.vy * dt

    def update(self, det: Detection, alpha: float, beta: float) -> None:
        t = det.timestamp
        dt = t - self.last_t
        x, y, w, h = det.bbox
        zx, zy = x + w / 2, y + h / 2
        if dt <= 1e-6:
            self.cx, self.cy = zx, zy
        elif self.hits == 1:
            self.vx, self.vy = (zx - self.cx) / dt, (zy - self.cy) / dt
            self.cx, self.cy = zx, zy
        else:
            px, py = self.predict(t)
            rx, ry = zx - px, zy - py
            self.cx, self.cy = px + alpha * rx, py + alpha * ry
            self.vx += beta * rx / dt
            self.vy += beta * ry / dt
            self.resid = 0.7 * self.resid + 0.3 * math.hypot(rx, ry)
        self.w = 0.6 * self.w + 0.4 * w
        self.h = 0.6 * self.h + 0.4 * h
        self.last_t = self.last_seen = t
        self.hits += 1
        self.misses = 0
        self.det_conf = 0.7 * self.det_conf + 0.3 * det.confidence
        self.history.append((t, self.cx, self.cy, math.sqrt(max(1.0, w * h))))

    def mark_missed(self) -> None:
        self.misses += 1

    def size(self) -> float:
        return math.sqrt(max(1.0, self.w * self.h))


class Tracker:
    def __init__(self, min_hits: int = 3, max_coast_s: float = 0.8, alpha: float = 0.6, beta: float = 0.25,
                 gate_px: float = 60.0) -> None:
        self.min_hits = min_hits
        self.max_coast_s = max_coast_s
        self.alpha = alpha
        self.beta = beta
        self.gate_px = gate_px
        self._tracks: list[_Track] = []
        self._ids = itertools.count(1)
        self.deleted: list[int] = []   # ids removed during the last update

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, detections: list[Detection], t: float) -> list[TrackSnapshot]:
        self.deleted = []
        pairs = []
        for ti, tr in enumerate(self._tracks):
            px, py = tr.predict(t)
            coast = max(0.0, t - tr.last_seen)
            gate = max(self.gate_px, 3.0 * tr.size()) * (1.0 + coast * 2.0)
            pred_box = (px - tr.w / 2, py - tr.h / 2, tr.w, tr.h)
            for di, d in enumerate(detections):
                dcx, dcy = d.center
                dist = math.hypot(dcx - px, dcy - py)
                if dist > gate:
                    continue
                cost = dist / gate + (1.0 - iou(pred_box, d.bbox)) * 0.5
                pairs.append((cost, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for _cost, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._tracks[ti].update(detections[di], self.alpha, self.beta)
        for ti, tr in enumerate(self._tracks):
            if ti not in used_t:
                tr.mark_missed()
        for di, d in enumerate(detections):
            if di not in used_d:
                self._tracks.append(_Track(next(self._ids), d))
        alive = []
        for tr in self._tracks:
            if t - tr.last_seen > self.max_coast_s:
                self.deleted.append(tr.id)
            else:
                alive.append(tr)
        self._tracks = alive
        return [self._snapshot(tr, t) for tr in self._tracks]

    def _snapshot(self, tr: _Track, t: float) -> TrackSnapshot:
        cx, cy = tr.predict(t) if tr.misses else (tr.cx, tr.cy)
        confirmed = tr.hits >= self.min_hits
        size = tr.size()
        fit = 1.0 / (1.0 + tr.resid / (0.5 * size + 3.0))
        vconf = min(1.0, max(0, tr.hits - 1) / 5.0) * fit * (0.6 ** tr.misses)
        # Persistence is evidence that the object is real (not that it is an aircraft), so it can lift
        # confidence by at most 25 % above the detector's own score.
        persistence = min(1.0, tr.hits / 10.0)
        conf = min(1.0, tr.det_conf * (1.0 + 0.25 * persistence)) * min(1.0, tr.hits / float(self.min_hits)) \
            * (0.7 ** tr.misses)
        return TrackSnapshot(
            track_id=tr.id, bbox=(cx - tr.w / 2, cy - tr.h / 2, tr.w, tr.h), center=(cx, cy),
            velocity=(tr.vx, tr.vy), velocity_confidence=vconf, confidence=conf,
            detection_confidence=tr.det_conf, first_seen=tr.first_seen, last_seen=tr.last_seen,
            hits=tr.hits, misses=tr.misses, confirmed=confirmed, history=tuple(tr.history))

    def get(self, track_id: int) -> Optional[_Track]:
        for tr in self._tracks:
            if tr.id == track_id:
                return tr
        return None
