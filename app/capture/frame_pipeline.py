"""The processing pipeline (Qt-free).

    frame source -> latest-frame slot -> preprocessing -> HUD OCR (async) -> detection
    -> tracking -> state estimation -> confidence -> maneuver engine + rules -> result

Runs on its own thread at the configured processing rate. When it falls behind,
intermediate frames are discarded by the slot (latest-frame strategy). Results
are published as immutable ``PipelineResult`` objects that the UI polls.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from app.capture.frame_source import FrameSource, LatestFrameSlot, SourceState, SourceStatus
from app.common.mathutil import iou
from app.common.models import Detection, Frame, ObservedState, ObservedValue, Provenance, Recommendation, SourceKind
from app.perception.detector import Detector, create_detector
from app.perception.hud_reader import HudReader, region_pixels
from app.perception.state_estimator import StateEstimator
from app.perception.tracker import Tracker
from app.storage.session_store import RECORDED_FACTS, SessionRecorder, SessionStore
from app.storage.settings import HudRegion, Settings
from app.tactics.confidence import ConfidenceReport, assess
from app.tactics.explainer import explain
from app.tactics.maneuver_engine import (ManeuverDef, ManeuverEngine, ManeuverState, ManeuverStatus,
                                         load_definitions, recognize)
from app.tactics.tactical_rules import RecommendationStabilizer, RuleContext, evaluate_rules, situation_summary

log = logging.getLogger(__name__)

PREVIEW_MAX_WIDTH = 960
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PipelineResult:
    seq: int
    frame_id: int
    source_kind: SourceKind
    timestamp: float
    frame_size: tuple[int, int]
    preview: Optional[np.ndarray]           # RGB, at most PREVIEW_MAX_WIDTH wide
    preview_scale: float
    detections: list[Detection]
    state: ObservedState
    confidence: ConfidenceReport
    maneuver: ManeuverStatus
    recommendations: list[Recommendation]
    suggestions: list[str]
    situation: list[str]
    explanation: str
    timings: dict[str, float]
    hud_regions: list[HudRegion]
    truth: object = None
    tracking_eval: Optional[dict] = None
    stale: bool = False


@dataclass
class PipelineStats:
    processed: int = 0
    stale_updates: int = 0
    fps: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)


class InstructorPipeline:
    def __init__(self, settings: Settings, definitions: Optional[dict[str, ManeuverDef]] = None,
                 store: Optional[SessionStore] = None) -> None:
        self.settings = settings
        self.defs = definitions or load_definitions()
        self.store = store
        self.slot = LatestFrameSlot()
        self.source: Optional[FrameSource] = None
        self.detector: Detector = self._build_detector()
        self.tracker = Tracker()
        p = settings.processing
        self.hud = HudReader(p.ocr_rate_hz, p.ocr_min_confidence, settings.hud.speed_unit, settings.hud.altitude_unit,
                             p.ocr_enabled)
        t = settings.training
        self.estimator = StateEstimator(t.min_safe_speed_kmh, t.speed_loss_threshold_kmhps, p.aim_reference)
        mid = t.selected_maneuver if t.selected_maneuver in self.defs else next(iter(self.defs))
        self.engine = ManeuverEngine(self.defs[mid])
        self.stabilizer = RecommendationStabilizer()
        self.recorder: Optional[SessionRecorder] = None
        self.session_id: Optional[int] = None
        self.stats = PipelineStats()
        self._lock = threading.Lock()
        self._latest: Optional[PipelineResult] = None
        self._seq = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_frame_wall: Optional[float] = None
        self._last_state: Optional[ObservedState] = None
        self._last_size: Optional[tuple[int, int]] = None
        self._last_t = 0.0
        self.last_image: Optional[np.ndarray] = None   # latest processed frame (for calibration "Test OCR")
        self.last_timestamp = 0.0
        # Overlay panel rect (normalised) masked from detection when the OS cannot hide it from capture.
        self.overlay_exclude: Optional[tuple[float, float, float, float]] = None
        self._suggest_since: dict[str, float] = {}
        self._last_status_state: Optional[str] = None
        self._last_top_rec: Optional[str] = None
        self._fps_t0 = time.monotonic()
        self._fps_n = 0
        self.on_result: Optional[Callable[[PipelineResult], None]] = None

    # ---- construction helpers ----------------------------------------------------
    def _build_detector(self) -> Detector:
        p = self.settings.processing
        return create_detector(p.detector, p.onnx_model_path, p.detector_conf_threshold, p.onnx_use_gpu, PROJECT_ROOT)

    # ---- lifecycle ---------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.hud.start()
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self.stop_recording()
        self.set_source(None)
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(3.0)
        self.hud.stop()

    def set_source(self, source: Optional[FrameSource]) -> None:
        old = self.source
        self.source = None
        if old is not None:
            old.stop()
        self.slot.clear()
        self.tracker.reset()
        self.estimator.reset()
        self.hud.reset()
        self.engine.reset()
        self.stabilizer.reset()
        self._last_frame_wall = None
        self._last_state = None
        self._last_size = None
        with self._lock:
            self._latest = None
        if source is not None:
            self._apply_reference(source)
            self.source = source
            source.start(self.slot)

    def source_status(self) -> Optional[SourceStatus]:
        return self.source.status() if self.source else None

    def pause(self) -> None:
        if self.source:
            self.source.pause()

    def resume(self) -> None:
        if self.source:
            self.source.resume()

    def step(self) -> None:
        if self.source:
            self.source.step()

    # ---- training controls -------------------------------------------------------
    def select_maneuver(self, maneuver_id: str) -> None:
        if maneuver_id not in self.defs:
            raise KeyError(maneuver_id)
        self.engine = ManeuverEngine(self.defs[maneuver_id])
        self.settings.training.selected_maneuver = maneuver_id
        if self.source is not None:
            self._apply_reference(self.source)
        if self.recorder:
            self.recorder.event(self._last_t, "maneuver_selected", {"maneuver": maneuver_id})

    def _apply_reference(self, source: FrameSource) -> None:
        setter = getattr(source, "set_reference", None)
        if setter:
            d = self.engine.d
            setter(d.id, d.sim_reference)

    def force_start_maneuver(self) -> None:
        self.engine.start(self._last_t, forced=True)

    def reset_maneuver(self) -> None:
        self.engine.reset()

    def declare(self, name: str, value: bool) -> None:
        self.estimator.declare(name, value, self._last_t)
        if self.recorder:
            self.recorder.event(self._last_t, "declaration", {name: value})

    def mark(self, kind: str, note: str = "") -> None:
        """User marker, e.g. 'burst' for gunnery review."""
        if self.recorder:
            res = self.latest()
            payload = {"note": note}
            if res is not None:
                pt = res.state.primary_track
                payload.update({"aim": res.state.aim_reference, "frame_size": res.frame_size,
                                "target": pt.center if pt else None,
                                "target_velocity": pt.velocity if pt else None,
                                "track_conf": pt.confidence if pt else 0.0})
            self.recorder.event(self._last_t, kind, payload)

    def lock_track(self, track_id: Optional[int]) -> None:
        self.estimator.locked_track_id = track_id

    def apply_settings(self, settings: Settings) -> None:
        old = self.settings
        self.settings = settings
        p, t = settings.processing, settings.training
        if (old.processing.detector, old.processing.onnx_model_path, old.processing.detector_conf_threshold,
                old.processing.onnx_use_gpu) != (p.detector, p.onnx_model_path, p.detector_conf_threshold, p.onnx_use_gpu):
            self.detector = self._build_detector()
            self.tracker.reset()
        self.hud.rate_hz = p.ocr_rate_hz
        self.hud.min_conf = p.ocr_min_confidence
        self.hud.default_units = {"airspeed": settings.hud.speed_unit, "altitude": settings.hud.altitude_unit}
        self.estimator.aim_norm = p.aim_reference
        self.estimator.min_safe_speed = t.min_safe_speed_kmh
        self.estimator.speed_loss_thr = t.speed_loss_threshold_kmhps
        if hasattr(self.source, "set_rate"):
            self.source.set_rate(settings.capture.capture_fps)

    # ---- recording ---------------------------------------------------------------------
    def start_recording(self, scenario: str = "") -> Optional[int]:
        if self.store is None or self.recorder is not None:
            return self.session_id
        kind = self.source.kind.value if self.source else "none"
        sid = self.store.create_session(kind, scenario, self.engine.d.id)
        s = self.store.get_session(sid)
        r = self.settings.recording
        self.recorder = SessionRecorder(self.store, sid, Path(s["frames_dir"]), r.record_frames, r.frame_fps,
                                        r.frame_width, r.jpeg_quality, r.observation_hz)
        self.session_id = sid
        self.recorder.event(self._last_t, "recording_started", {"maneuver": self.engine.d.id, "source": kind})
        log.info("Recording session %d", sid)
        return sid

    def stop_recording(self) -> Optional[int]:
        rec, sid = self.recorder, self.session_id
        if rec is None:
            return None
        self.recorder = None
        self.session_id = None
        rec.event(self._last_t, "recording_stopped", {"dropped": rec.dropped})
        rec.close()
        from app.training.session_review import summarize_session
        try:
            summary = summarize_session(self.store, sid)
            self.store.end_session(sid, summary)
        except Exception:  # noqa: BLE001
            log.exception("Failed to summarise session %s", sid)
            self.store.end_session(sid, None)
        return sid

    # ---- results -----------------------------------------------------------------------
    def latest(self) -> Optional[PipelineResult]:
        with self._lock:
            return self._latest

    def _publish(self, res: PipelineResult) -> None:
        with self._lock:
            self._latest = res
        if self.on_result:
            try:
                self.on_result(res)
            except Exception:  # noqa: BLE001
                log.exception("on_result callback failed")

    # ---- processing loop -------------------------------------------------------------
    def _loop(self) -> None:
        last_proc = 0.0
        last_stale_pub = 0.0
        while not self._stop.is_set():
            period = 1.0 / max(1.0, self.settings.processing.processing_fps)
            now = time.monotonic()
            wait = last_proc + period - now
            if wait > 0:
                time.sleep(min(wait, 0.05))
                continue
            frame = self.slot.take(timeout=0.25)
            now = time.monotonic()
            if frame is None:
                src = self.source
                if (src is not None and src.is_live and not src.paused and self._last_frame_wall is not None
                        and now - self._last_frame_wall > self.settings.processing.stale_after_s
                        and now - last_stale_pub > 0.25):
                    last_stale_pub = now
                    self._process_stale(now - self._last_frame_wall)
                continue
            last_proc = now
            try:
                self._process(frame)
            except Exception:  # noqa: BLE001 - one bad frame must not kill the pipeline
                log.exception("Frame %s processing failed", frame.frame_id)

    def _process_stale(self, staleness: float) -> None:
        t = self._last_t + staleness
        state = self.estimator.stale_state(t, self._last_state, staleness)
        self.stats.stale_updates += 1
        self._finish(state, None, [], {}, None, t, stale=True)

    def _process(self, frame: Frame) -> None:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        t = frame.timestamp
        if t < self._last_t - 1.0 and self._last_t > 0:
            # Source clock jumped backwards (scenario restart / replay seek): reset temporal state.
            self.tracker.reset()
            self.estimator.reset()
            self.hud.reset()
            self.engine.reset()
            self.stabilizer.reset()
        self._last_t = t
        self._last_frame_wall = time.monotonic()
        img = frame.image
        self.last_image, self.last_timestamp = img, t
        size = frame.size
        if self._last_size is not None and size != self._last_size:
            log.info("Frame size changed %s -> %s; resetting tracker", self._last_size, size)
            self.tracker.reset()
        self._last_size = size
        w, h = size
        regions: list[HudRegion] = frame.hud_regions if frame.hud_regions is not None else self.settings.hud.regions
        masks = [region_pixels(r.rect, w, h) for r in regions if r.enabled]
        if frame.mask_rects:
            masks += list(frame.mask_rects)
        if frame.truth is None:   # user exclusion zones apply to real footage, not to the simulator's camera
            masks += [region_pixels(r, w, h) for r in self.settings.processing.exclude_rects]
            if self.overlay_exclude is not None and frame.source_kind is SourceKind.LIVE:
                masks.append(region_pixels(self.overlay_exclude, w, h))

        # HUD: simulator telemetry (explicitly SIMULATED) or OCR (asynchronous).
        truth = frame.truth
        use_sim_tel = (truth is not None and self.settings.synthetic.telemetry == "simulator") or \
                      (truth is not None and not self.hud.enabled)
        if use_sim_tel:
            hud = {k: ObservedValue(float(v), 1.0, t, Provenance.SIMULATED, "simulator",
                                    {"airspeed": "km/h", "altitude": "m", "heading": "deg"}[k])
                   for k, v in truth.telemetry.items()}
        else:
            ts = time.perf_counter()
            self.hud.submit(img, regions, t)
            timings["hud_submit_ms"] = (time.perf_counter() - ts) * 1000
            hud = self.hud.latest()
        timings["ocr_ms"] = self.hud.last_ocr_ms

        ts = time.perf_counter()
        dets = self.detector.detect(img, t, masks)
        timings["detect_ms"] = (time.perf_counter() - ts) * 1000
        ts = time.perf_counter()
        tracks = self.tracker.update(dets, t)
        timings["track_ms"] = (time.perf_counter() - ts) * 1000

        extra = None
        if truth is not None:
            extra = {k: ObservedValue(bool(v), 0.95, t, Provenance.SIMULATED, "simulator",
                                      note="simulated stand-in for a user declaration")
                     for k, v in truth.declared.items()}
        ts = time.perf_counter()
        state = self.estimator.update(t, size, frame.source_kind, tracks, hud, self.tracker.deleted, extra)
        timings["estimate_ms"] = (time.perf_counter() - ts) * 1000
        self._last_state = state

        tracking_eval = None
        if truth is not None:
            tracking_eval = self._evaluate_tracking(truth, dets, state)

        timings["perception_ms"] = (time.perf_counter() - t0) * 1000
        self._finish(state, frame, dets, timings, tracking_eval, t, stale=False, t_start=t0, regions=regions)

    def _finish(self, state: ObservedState, frame: Optional[Frame], dets, timings, tracking_eval, t: float,
                stale: bool, t_start: Optional[float] = None, regions: Optional[list[HudRegion]] = None) -> None:
        ts = time.perf_counter()
        conf = assess(state)
        status = self.engine.update(state.facts, t)
        mid = self.engine.d.id
        ctx = RuleContext(state, mid, status.state.value, mid, self.settings.training.min_safe_speed_kmh)
        recs = self.stabilizer.update(evaluate_rules(ctx, limit=6), t)
        suggestions = self._suggestions(state, t)
        expl = explain(status, self.engine.d, recs, self.settings.training.learning_mode)
        timings["tactics_ms"] = (time.perf_counter() - ts) * 1000

        preview, scale = None, 1.0
        if frame is not None:
            ts = time.perf_counter()
            img = frame.image
            w = img.shape[1]
            if w > PREVIEW_MAX_WIDTH:
                scale = PREVIEW_MAX_WIDTH / w
                img = cv2.resize(img, (PREVIEW_MAX_WIDTH, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            preview = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            timings["preview_ms"] = (time.perf_counter() - ts) * 1000
        if t_start is not None:
            timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        if frame is not None:
            timings["latency_ms"] = (time.monotonic() - frame.captured_at) * 1000
            timings["inference_ms"] = timings.get("detect_ms", 0.0)

        self._seq += 1
        self.stats.processed += 1
        self._fps_n += 1
        now = time.monotonic()
        if now - self._fps_t0 >= 1.0:
            self.stats.fps = self._fps_n / (now - self._fps_t0)
            self._fps_t0, self._fps_n = now, 0
        self.stats.timings = timings
        res = PipelineResult(
            self._seq, frame.frame_id if frame else -1, state.source_kind, t, state.frame_size, preview, scale,
            list(dets), state, conf, status, recs, suggestions, situation_summary(state), expl, timings,
            regions or [], frame.truth if frame else None, tracking_eval, stale)
        self._record(res, frame)
        self._publish(res)

    def _suggestions(self, state: ObservedState, t: float) -> list[str]:
        current = self.engine.d.id
        now_ids = set(recognize(self.defs, state.facts, exclude=current))
        for k in list(self._suggest_since):
            if k not in now_ids:
                del self._suggest_since[k]
        for k in now_ids:
            self._suggest_since.setdefault(k, t)
        stable = [k for k, since in self._suggest_since.items() if t - since >= 1.0]
        if (stable and self.settings.training.auto_switch_maneuver
                and self.engine.state in (ManeuverState.READY, ManeuverState.COMPLETE)):
            log.info("Auto-switching maneuver %s -> %s", current, stable[0])
            self.select_maneuver(stable[0])
        return stable

    def _evaluate_tracking(self, truth, dets: list[Detection], state: ObservedState) -> dict:
        tb = truth.target_bbox
        ev = {"target_visible": tb is not None, "detected": False, "tracked": False, "iou": None,
              "center_err_px": None, "false_detections": 0, "range_m": truth.range_m}
        if tb is None:
            ev["false_detections"] = len(dets)
            return ev
        tcx, tcy = tb[0] + tb[2] / 2, tb[1] + tb[3] / 2
        gate = max(10.0, 0.6 * max(tb[2], tb[3]))

        def matches(b) -> bool:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            return iou(b, tb) > 0.1 or (abs(cx - tcx) < gate and abs(cy - tcy) < gate)

        hits = [d for d in dets if matches(d.bbox)]
        ev["detected"] = bool(hits)
        ev["false_detections"] = len(dets) - min(1, len(hits))
        pt = state.primary_track
        if pt is not None and matches(pt.bbox):
            ev["tracked"] = True
            ev["iou"] = iou(pt.bbox, tb)
            ev["center_err_px"] = float(np.hypot(pt.center[0] - tcx, pt.center[1] - tcy))
        return ev

    def _record(self, res: PipelineResult, frame: Optional[Frame]) -> None:
        rec = self.recorder
        if rec is None:
            return
        st = res.maneuver.state.value
        if st != self._last_status_state:
            rec.event(res.timestamp, "maneuver_state", {"maneuver": res.maneuver.maneuver_id, "state": st,
                                                        "phase": res.maneuver.phase_id, "reason": res.maneuver.reason})
            self._last_status_state = st
        top = res.recommendations[0].rule_id if res.recommendations else None
        if top != self._last_top_rec:
            if top is not None:
                rec.event(res.timestamp, "recommendation", res.recommendations[0].to_dict())
            self._last_top_rec = top
        facts = {k: res.state.facts[k].to_dict() for k in RECORDED_FACTS if k in res.state.facts}
        row = {"maneuver": res.maneuver.maneuver_id, "state": st, "phase": res.maneuver.phase_id,
               "primary_track": res.state.primary_track_id, "overall_conf": res.confidence.overall,
               "latency_ms": res.timings.get("latency_ms"), "facts": facts, "top_rec": top,
               "eval": res.tracking_eval}
        rec.observe(res.timestamp, row, frame.image if frame is not None else None,
                    frame.frame_id if frame is not None else 0)
