"""Component benchmarks: capture, perception (detector / tracker / OCR / estimator / tactics), rendering.

    python -m app.benchmark [--json]

Each component is timed separately on this machine. Screen capture is measured
on the primary monitor; perception and tactics on synthetic frames; rendering of
the maneuver view on an offscreen image.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Callable

import numpy as np


def _time(fn: Callable[[], object], n: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2),
            "n": n}


def bench_capture(results: dict) -> None:
    from app.capture.screen_capture import _mss_factory, downscale
    try:
        with _mss_factory() as sct:
            mon = sct.monitors[1]
            results["capture_full_grab"] = _time(lambda: np.asarray(sct.grab(mon)), 20)
            results["capture_full_grab"]["resolution"] = f"{mon['width']}x{mon['height']}"
            results["capture_grab_and_downscale_1280"] = _time(
                lambda: downscale(np.asarray(sct.grab(mon))[:, :, :3], 1280), 20)
    except Exception as exc:  # noqa: BLE001
        results["capture_full_grab"] = {"error": str(exc)}


def bench_perception(results: dict) -> None:
    from app.common.models import SourceKind
    from app.perception.detector import ContrastBlobDetector
    from app.perception.hud_reader import HudReader
    from app.perception.state_estimator import StateEstimator
    from app.perception.tracker import Tracker
    from app.tactics.maneuver_engine import ManeuverEngine, load_definitions
    from app.tactics.tactical_rules import RuleContext, evaluate_rules
    from app.training.scenario_generator import SCENARIOS, SyntheticWorld

    world = SyntheticWorld(SCENARIOS["lead_pursuit"])
    frames = []
    for _ in range(40):
        world.step(1 / 15)
        img, truth = world.render()
        frames.append((world.t, img))
    results["synthetic_render_1280x720"] = _time(lambda: world.render(), 20)
    det = ContrastBlobDetector()
    masks = world.renderer.mask_rects()
    i = [0]

    def run_det():
        t, img = frames[i[0] % len(frames)]
        i[0] += 1
        return det.detect(img, t, masks)

    results["detector_heuristic_1280x720"] = _time(run_det, 40)
    tracker = Tracker()
    dets = [det.detect(img, t, masks) for t, img in frames]
    k = [0]

    def run_track():
        j = k[0] % len(frames)
        k[0] += 1
        if j == 0:
            tracker.reset()
        return tracker.update(dets[j], frames[j][0])

    results["tracker_update"] = _time(run_track, 40)
    est = StateEstimator()
    snaps = tracker.update(dets[-1], frames[-1][0] + 0.07)
    results["state_estimator"] = _time(lambda: est.update(frames[-1][0] + 0.1, (1280, 720), SourceKind.SIMULATION,
                                                          snaps, {}), 40)
    defs = load_definitions()
    eng = ManeuverEngine(defs["lead_pursuit"])
    state = est.update(frames[-1][0] + 0.2, (1280, 720), SourceKind.SIMULATION, snaps, {})
    results["maneuver_engine_update"] = _time(lambda: eng.update(state.facts, state.timestamp), 200)
    ctx = RuleContext(state, "lead_pursuit", "EXECUTION", "lead_pursuit", 280.0)
    results["tactical_rules"] = _time(lambda: evaluate_rules(ctx), 200)
    hud = HudReader()
    regions = world.renderer.hud_regions()
    t0 = time.perf_counter()
    ok = hud._ensure_engine()
    results["ocr_engine_load_s"] = round(time.perf_counter() - t0, 2)
    if ok:
        img = frames[-1][1]
        results["ocr_3_fields"] = _time(lambda: hud.read_sync(img, regions, 0.0), 10)
        results["ocr_sample"] = {k: (v.value if v.available else None) for k, v in
                                 hud.read_sync(img, regions, 0.0).items()}
        results["ocr_truth"] = {k: round(v) for k, v in world.telemetry().items()}
    else:
        results["ocr_3_fields"] = {"error": hud.engine_status}


def bench_rendering(results: dict) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from app.capture.frame_pipeline import InstructorPipeline
    from app.storage.settings import Settings
    from app.training.scenario_generator import SyntheticSource
    from app.ui.maneuver_view import ManeuverView

    app = QApplication.instance() or QApplication(sys.argv[:1])
    s = Settings()
    s.synthetic.telemetry = "simulator"
    p = InstructorPipeline(s)
    p.start()
    p.set_source(SyntheticSource("lead_pursuit", 15, 2.0, True))
    deadline = time.monotonic() + 8
    res = None
    while time.monotonic() < deadline:
        res = p.latest()
        if res is not None and res.maneuver.state.value not in ("READY",):
            break
        time.sleep(0.05)
    p.shutdown()
    if res is None:
        results["maneuver_view_render"] = {"error": "no pipeline result"}
        return
    view = ManeuverView()
    view.resize(1100, 720)
    view.set_result(res, p.defs[res.maneuver.maneuver_id], 0.5, 280)
    img = QImage(1100, 720, QImage.Format.Format_ARGB32)

    def paint():
        view.render(img)

    results["maneuver_view_render_1100x720"] = _time(paint, 20)
    app.processEvents()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--skip-capture", action="store_true")
    args = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.ERROR)
    results: dict = {}
    if not args.skip_capture:
        bench_capture(results)
    bench_perception(results)
    bench_rendering(results)
    if args.json:
        print(json.dumps(results, indent=1))
    else:
        print("KAGE LIVE component benchmark")
        for k, v in results.items():
            print(f"  {k:36s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
