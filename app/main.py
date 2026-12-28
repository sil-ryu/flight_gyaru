"""KAGE LIVE entry point.

    python -m app.main                       # normal start
    python -m app.main --demo lead_pursuit   # start a synthetic scenario immediately
    python -m app.main --smoke-test 20 --screenshot out.png   # automated launch check
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication, QMessageBox

from app.capture.frame_pipeline import InstructorPipeline
from app.common.logging_config import configure_logging
from app.storage.session_store import SessionStore
from app.storage.settings import SettingsStore
from app.tactics.maneuver_engine import load_definitions
from app.training.scenario_generator import SCENARIOS

log = logging.getLogger("kage")


def _icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(QColor("#060d09"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#3dff8c"), 4))
    p.drawPolyline(QPolygonF([QPointF(12, 46), QPointF(32, 14), QPointF(52, 46)]))
    p.drawEllipse(QPointF(32, 40), 5, 5)
    p.end()
    return QIcon(pm)


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="kage-live", description="KAGE LIVE flight combat instructor")
    ap.add_argument("--demo", metavar="SCENARIO", choices=sorted(SCENARIOS), help="start a synthetic scenario")
    ap.add_argument("--live", action="store_true", help="start live screen capture with the saved settings")
    ap.add_argument("--overlay", action="store_true", help="show the coaching overlay over the game")
    ap.add_argument("--guidance", action="store_true", help="open the separate guidance window")
    ap.add_argument("--tab", type=int, default=0, help="initial tab index")
    ap.add_argument("--learning", action="store_true", help="enable learning mode")
    ap.add_argument("--record", action="store_true", help="record the session (with --demo)")
    ap.add_argument("--smoke-test", type=float, metavar="SECONDS", help="run, report and exit (for testing)")
    ap.add_argument("--screenshot", metavar="PATH", help="with --smoke-test: save a window screenshot")
    ap.add_argument("--debug", action="store_true", help="debug logging")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("KAGE LIVE")
    app.setStyle("Fusion")
    from app.ui import theme
    from app.ui.main_window import MainWindow
    app.setStyleSheet(theme.STYLESHEET)
    app.setWindowIcon(_icon())

    settings_store = SettingsStore()
    settings = settings_store.load()
    if args.learning:
        settings.training.learning_mode = True
    defs = load_definitions()
    if not defs:
        QMessageBox.critical(None, "KAGE LIVE", "No maneuver definitions could be loaded. See the log file.")
        return 2
    try:
        store = SessionStore()
    except Exception as exc:  # noqa: BLE001 - app still works without recording
        log.exception("Session store unavailable")
        QMessageBox.warning(None, "KAGE LIVE", f"Session storage unavailable ({exc}); recording is disabled.")
        store = None
    pipeline = InstructorPipeline(settings, defs, store)
    pipeline.start()
    win = MainWindow(settings_store, settings, defs, store, pipeline)
    win.setWindowIcon(_icon())
    win.show()
    if args.guidance:
        win.toggle_guidance(True)
    if args.overlay:
        win.toggle_overlay(True)
    win.tabs.setCurrentIndex(max(0, min(args.tab, win.tabs.count() - 1)))
    if args.learning:
        win.learning.setChecked(True)
    if args.demo:
        win.source_combo.setCurrentIndex(0)
        win.scenario_combo.setCurrentIndex(win.scenario_combo.findData(args.demo))
        win.start_observation()
        if args.record:
            win.rec_btn.setChecked(True)
    elif args.live:
        win.source_combo.setCurrentIndex(1)
        win.start_observation()

    if args.smoke_test:
        t_start = time.monotonic()
        max_gap = [0.0]
        gaps: list[float] = []
        last = [time.monotonic()]

        def heartbeat():
            # Event-loop responsiveness: gap between 50 ms timer ticks (steady state after 5 s warm-up).
            now = time.monotonic()
            gap = now - last[0]
            max_gap[0] = max(max_gap[0], gap)
            if now - t_start > 5.0:
                gaps.append(gap)
            last[0] = now

        hb = QTimer()
        hb.timeout.connect(heartbeat)
        hb.start(50)

        def finish():
            if args.record and win.rec_btn.isChecked():
                win.rec_btn.setChecked(False)
            if args.screenshot:
                win.grab().save(args.screenshot)
                if win.guidance is not None:
                    win.guidance.grab().save(args.screenshot.replace(".png", "_guidance.png"))
                if win.overlay is not None:
                    win.overlay.grab().save(args.screenshot.replace(".png", "_overlay.png"))
            report = win.dump_report()
            print(report)
            g = sorted(gaps) or [0.0]
            print(f'{{"ui_max_event_gap_ms": {max_gap[0] * 1000:.0f}, '
                  f'"ui_steady_p99_gap_ms": {g[int(0.99 * (len(g) - 1))] * 1000:.0f}, '
                  f'"ui_steady_max_gap_ms": {g[-1] * 1000:.0f}, "elapsed_s": {time.monotonic() - t_start:.1f}}}')
            sys.stdout.flush()
            win.close()

        QTimer.singleShot(int(args.smoke_test * 1000), finish)
    code = app.exec()
    return code


if __name__ == "__main__":
    sys.exit(main())
