"""Main application window."""
from __future__ import annotations

import concurrent.futures
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QByteArray, QProcess, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDockWidget, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QStackedWidget,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from app.capture.frame_pipeline import PROJECT_ROOT, InstructorPipeline, PipelineResult
from app.capture.frame_source import SourceState
from app.capture.screen_capture import ScreenCaptureSource
from app.common.logging_config import data_dir, log_path
from app.storage.session_store import SessionStore
from app.storage.settings import HudRegion, Settings, SettingsStore
from app.tactics.explainer import LocalLlmRephraser
from app.tactics.maneuver_engine import ManeuverDef, ordered_ids
from app.training.replay_player import SessionReplaySource, VideoFileSource
from app.training.scenario_generator import SCENARIOS, TARGET_BEHAVIORS, SyntheticSource
from app.ui import theme
from app.ui.guidance_window import GuidanceWindow
from app.ui.hotkeys import GlobalHotkeys
from app.ui.overlay import CoachingOverlay
from app.ui.gunnery_view import GunneryView
from app.ui.maneuver_view import ManeuverView
from app.ui.panels import CoachPanel, ExplanationPanel, ListPanel, TelemetryPanel
from app.ui.review_view import ReviewView
from app.ui.settings_dialog import SettingsDialog, _dspin
from app.ui.tactical_display import LivePreview

log = logging.getLogger(__name__)

SOURCES = [("synthetic", "Synthetic training scenario (SIMULATION)"), ("screen", "Live screen capture"),
           ("replay", "Replay a recorded session"), ("video", "Analyse a video file")]


class MainWindow(QMainWindow):
    def __init__(self, settings_store: SettingsStore, settings: Settings, defs: dict[str, ManeuverDef],
                 store: Optional[SessionStore], pipeline: InstructorPipeline) -> None:
        super().__init__()
        self.settings_store = settings_store
        self.settings = settings
        self.defs = defs
        self.store = store
        self.pipeline = pipeline
        self.guidance: Optional[GuidanceWindow] = None
        self.overlay: Optional[CoachingOverlay] = None
        self.llm: Optional[LocalLlmRephraser] = None
        self._last_seq = -1
        self._last_tick = time.monotonic()
        self._last_llm = 0.0
        self._executor = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="ui-bg")
        self._ocr_future: Optional[concurrent.futures.Future] = None
        self._bench: Optional[QProcess] = None
        self.video_path: Optional[str] = None

        self.setWindowTitle("KAGE LIVE — Flight Combat Instructor")
        self.setObjectName("root")
        self.setDockOptions(QMainWindow.DockOption.AllowTabbedDocks | QMainWindow.DockOption.AnimatedDocks)
        self._build_central()
        self._build_docks()
        self._build_toolbar()
        self._build_statusbar()
        self._shortcuts()
        self._restore_layout()
        self._configure_llm()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.diag_timer = QTimer(self)
        self.diag_timer.timeout.connect(self._update_diagnostics)
        self.diag_timer.start(500)
        self.overlay_timer = QTimer(self)
        self.overlay_timer.timeout.connect(self._update_overlay_area)
        self.hotkeys = GlobalHotkeys(self)
        for keys, fn in (("K", lambda: self.ov_act.toggle()), ("P", lambda: self.pause_btn.toggle()),
                         ("B", self.mark_burst), ("RE", lambda: self.rec_btn.toggle()),
                         ("T", lambda: self.decl_threat.toggle())):
            self.hotkeys.register(keys[0], fn, *keys[1:])
        if settings.ui.guidance_window:
            self.toggle_guidance(True)
        if settings.overlay.enabled:
            self.ov_act.setChecked(True)

    # ------------------------------------------------------------------ construction
    def _build_central(self) -> None:
        self.tabs = QTabWidget()
        self.view = ManeuverView()
        self.gunnery = GunneryView(self.store)
        self.review = ReviewView(self.store)
        self.review.replayRequested.connect(self._replay_session)
        self.diag = QPlainTextEdit()
        self.diag.setReadOnly(True)
        diag_w = QWidget()
        dl = QVBoxLayout(diag_w)
        row = QHBoxLayout()
        self.bench_btn = QPushButton("Run benchmark (capture / perception / rendering)")
        self.bench_btn.clicked.connect(self._run_benchmark)
        open_log = QPushButton("Show log file location")
        open_log.clicked.connect(lambda: QMessageBox.information(self, "Logs", str(log_path())))
        row.addWidget(self.bench_btn)
        row.addWidget(open_log)
        row.addStretch(1)
        self.bench_out = QPlainTextEdit()
        self.bench_out.setReadOnly(True)
        self.bench_out.setPlaceholderText("Benchmark results appear here. Stop observation first for clean numbers.")
        dl.addLayout(row)
        dl.addWidget(self.diag, 2)
        dl.addWidget(self.bench_out, 1)
        self.tabs.addTab(self.view, "Instructor")
        self.tabs.addTab(self.gunnery, "Gunnery coach")
        self.tabs.addTab(self.review, "Session review")
        self.tabs.addTab(diag_w, "Diagnostics")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.setCentralWidget(self.tabs)

    def _dock(self, title: str, widget: QWidget, area, name: str) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                      | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self) -> None:
        L, R = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea
        # Live preview + calibration
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(2, 2, 2, 2)
        self.preview = LivePreview()
        self.preview.regionDrawn.connect(self._region_drawn)
        self.preview.trackClicked.connect(self._track_clicked)
        self.preview.exclude_rects = self.settings.processing.exclude_rects
        cal = QHBoxLayout()
        self.cal_btn = QPushButton("Calibrate HUD")
        self.cal_btn.setCheckable(True)
        self.cal_btn.toggled.connect(self._toggle_calibration)
        self.cal_field = QComboBox()
        self.cal_field.addItems(["airspeed", "altitude", "heading", "throttle", "exclude zone"])
        self.cal_field.setToolTip("HUD fields are read with OCR. 'exclude zone' masks an area from the detector "
                                  "(your own aircraft in third-person view, minimap, kill feed).")
        self.cal_field.currentTextChanged.connect(lambda f: setattr(self.preview, "calibration_field", f))
        test = QPushButton("Test OCR")
        test.clicked.connect(self._test_ocr)
        clr = QPushButton("Clear field")
        clr.clicked.connect(self._clear_region)
        for w in (self.cal_btn, self.cal_field, test, clr):
            cal.addWidget(w)
        self.overlay_chk = QCheckBox("overlays")
        self.overlay_chk.setChecked(self.settings.ui.show_overlays)
        self.overlay_chk.toggled.connect(self._toggle_overlays)
        cal.addWidget(self.overlay_chk)
        cal.addStretch(1)
        self.cal_note = QLabel("")
        self.cal_note.setObjectName("dim")
        self.cal_note.setWordWrap(True)
        pl.addWidget(self.preview, 1)
        pl.addLayout(cal)
        pl.addWidget(self.cal_note)
        self.preview_dock = self._dock("Live preview", pw, L, "dock_preview")
        self.telemetry = TelemetryPanel()
        self.tele_dock = self._dock("Telemetry · confidence · provenance", self.telemetry, L, "dock_telemetry")

        self.control_dock = self._dock("Training control", self._build_controls(), R, "dock_control")
        self.coach = CoachPanel()
        self.coach_dock = self._dock("Recommended next action", self.coach, R, "dock_coach")
        self.situation = ListPanel()
        self.sit_dock = self._dock("Current situation (observed)", self.situation, R, "dock_situation")
        self.explanation = ExplanationPanel()
        self.expl_dock = self._dock("Explanation", self.explanation, R, "dock_explanation")
        self.tabifyDockWidget(self.sit_dock, self.expl_dock)
        self.sit_dock.raise_()
        self.resizeDocks([self.preview_dock, self.control_dock], [430, 400], Qt.Orientation.Horizontal)
        self.resizeDocks([self.preview_dock, self.tele_dock], [330, 330], Qt.Orientation.Vertical)

    def _build_controls(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        src_box = QGroupBox("Observation source")
        sl = QVBoxLayout(src_box)
        self.source_combo = QComboBox()
        for key, label in SOURCES:
            self.source_combo.addItem(label, key)
        self.source_stack = QStackedWidget()
        # synthetic options
        syn = QWidget()
        sf = QFormLayout(syn)
        sf.setContentsMargins(0, 0, 0, 0)
        self.scenario_combo = QComboBox()
        for sid, spec in SCENARIOS.items():
            self.scenario_combo.addItem(spec.title, sid)
        self.scenario_combo.setCurrentIndex(max(0, self.scenario_combo.findData(self.settings.synthetic.scenario)))
        self.scenario_combo.currentIndexChanged.connect(self._scenario_changed)
        self.target_beh = QComboBox()
        self.target_beh.addItem("scenario default", "scenario")
        for k in TARGET_BEHAVIORS:
            self.target_beh.addItem(k.replace("_", " "), k)
        self.target_beh.setCurrentIndex(max(0, self.target_beh.findData(self.settings.synthetic.target_behavior)))
        self.t_speed = _dspin(0, 900, self.settings.synthetic.target_speed_kmh, 10, 0)
        self.t_speed.setSpecialValueText("default")
        self.t_g = _dspin(0, 8, self.settings.synthetic.target_turn_g, 0.5, 1)
        self.t_g.setSpecialValueText("default")
        self.s_err = _dspin(0, 1, self.settings.synthetic.student_error, 0.05, 2)
        self.s_speed = _dspin(0.1, 4, self.settings.synthetic.speed, 0.25, 2)
        self.tele_mode = QComboBox()
        self.tele_mode.addItem("read rendered HUD with OCR", "ocr")
        self.tele_mode.addItem("simulator telemetry (bypass OCR)", "simulator")
        self.tele_mode.setCurrentIndex(max(0, self.tele_mode.findData(self.settings.synthetic.telemetry)))
        sf.addRow("Scenario", self.scenario_combo)
        sf.addRow("Target movement", self.target_beh)
        sf.addRow("Target speed km/h", self.t_speed)
        sf.addRow("Target turn g", self.t_g)
        sf.addRow("Student error", self.s_err)
        sf.addRow("Playback speed", self.s_speed)
        sf.addRow("HUD values", self.tele_mode)
        self.scenario_desc = QLabel()
        self.scenario_desc.setWordWrap(True)
        self.scenario_desc.setObjectName("dim")
        sf.addRow(self.scenario_desc)
        self.source_stack.addWidget(syn)
        # screen options
        scr = QWidget()
        scl = QVBoxLayout(scr)
        scl.setContentsMargins(0, 0, 0, 0)
        self.screen_desc = QLabel()
        self.screen_desc.setWordWrap(True)
        sb = QPushButton("Capture settings…")
        sb.clicked.connect(self.open_settings)
        scl.addWidget(self.screen_desc)
        scl.addWidget(sb)
        self.source_stack.addWidget(scr)
        # replay options
        rep = QWidget()
        rl = QFormLayout(rep)
        rl.setContentsMargins(0, 0, 0, 0)
        self.replay_combo = QComboBox()
        rr = QPushButton("Refresh")
        rr.clicked.connect(self._refresh_replays)
        rl.addRow("Session", self.replay_combo)
        rl.addRow("", rr)
        self.source_stack.addWidget(rep)
        # video options
        vid = QWidget()
        vl = QVBoxLayout(vid)
        vl.setContentsMargins(0, 0, 0, 0)
        self.video_label = QLabel("No file selected")
        self.video_label.setWordWrap(True)
        vb = QPushButton("Choose video…")
        vb.clicked.connect(self._choose_video)
        vl.addWidget(self.video_label)
        vl.addWidget(vb)
        self.source_stack.addWidget(vid)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        sl.addWidget(self.source_combo)
        sl.addWidget(self.source_stack)
        run = QHBoxLayout()
        self.start_btn = QPushButton("▶ Start")
        self.start_btn.clicked.connect(self.start_observation)
        self.pause_btn = QPushButton("❚❚ Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._pause_toggled)
        self.step_btn = QPushButton("Step")
        self.step_btn.clicked.connect(self.pipeline.step)
        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.clicked.connect(self.stop_observation)
        for b in (self.start_btn, self.pause_btn, self.step_btn, self.stop_btn):
            run.addWidget(b)
        sl.addLayout(run)
        lay.addWidget(src_box)

        man = QGroupBox("Maneuver / training objective")
        ml = QVBoxLayout(man)
        self.maneuver_combo = QComboBox()
        for mid in ordered_ids(self.defs):
            self.maneuver_combo.addItem(self.defs[mid].name, mid)
        self.maneuver_combo.setCurrentIndex(max(0, self.maneuver_combo.findData(self.settings.training.selected_maneuver)))
        self.maneuver_combo.currentIndexChanged.connect(self._maneuver_changed)
        mrow = QHBoxLayout()
        restart = QPushButton("Restart")
        restart.clicked.connect(self.pipeline.reset_maneuver)
        force = QPushButton("Start now")
        force.setToolTip("Start the maneuver even if its preconditions are not observed (practice)")
        force.clicked.connect(self.pipeline.force_start_maneuver)
        self.learning = QCheckBox("Learning mode (detailed explanations)")
        self.learning.setChecked(self.settings.training.learning_mode)
        self.learning.toggled.connect(self._learning_toggled)
        mrow.addWidget(restart)
        mrow.addWidget(force)
        ml.addWidget(self.maneuver_combo)
        ml.addLayout(mrow)
        ml.addWidget(self.learning)
        drow = QHBoxLayout()
        self.decl_threat = QPushButton("Threat behind me")
        self.decl_threat.setCheckable(True)
        self.decl_threat.setObjectName("danger")
        self.decl_threat.toggled.connect(lambda v: self.pipeline.declare("declared_threat_behind", v))
        self.decl_alt = QPushButton("I have altitude advantage")
        self.decl_alt.setCheckable(True)
        self.decl_alt.toggled.connect(lambda v: self.pipeline.declare("declared_altitude_advantage", v))
        drow.addWidget(self.decl_threat)
        drow.addWidget(self.decl_alt)
        ml.addWidget(QLabel("Declare what the forward view cannot see:"))
        ml.addLayout(drow)
        lay.addWidget(man)

        rec = QGroupBox("Session")
        rl2 = QHBoxLayout(rec)
        self.rec_btn = QPushButton("● Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self._record_toggled)
        burst = QPushButton("Mark burst (B)")
        burst.clicked.connect(self.mark_burst)
        unlock = QPushButton("Unlock target")
        unlock.clicked.connect(lambda: self._track_clicked(None))
        rl2.addWidget(self.rec_btn)
        rl2.addWidget(burst)
        rl2.addWidget(unlock)
        lay.addWidget(rec)
        lay.addStretch(1)
        self._scenario_changed()
        self._source_changed()
        return w

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        tb.setObjectName("toolbar_main")
        tb.setMovable(False)
        self.addToolBar(tb)
        title = QLabel("  KAGE LIVE  ")
        title.setObjectName("title")
        tb.addWidget(title)
        for text, fn in (("Start", self.start_observation), ("Pause/Resume", lambda: self.pause_btn.toggle()),
                         ("Stop", self.stop_observation)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            tb.addAction(a)
        tb.addSeparator()
        self.guid_act = QAction("Guidance window", self)
        self.guid_act.setCheckable(True)
        self.guid_act.toggled.connect(self.toggle_guidance)
        tb.addAction(self.guid_act)
        self.ov_act = QAction("Game overlay", self)
        self.ov_act.setCheckable(True)
        self.ov_act.setToolTip("Coaching panel over the game (click-through, excluded from capture). Ctrl+Alt+K")
        self.ov_act.toggled.connect(self.toggle_overlay)
        tb.addAction(self.ov_act)
        a = QAction("Settings", self)
        a.triggered.connect(self.open_settings)
        tb.addAction(a)
        a = QAction("Reset layout", self)
        a.triggered.connect(self._reset_layout)
        tb.addAction(a)
        view_menu = self.menuBar().addMenu("&View")
        for d in (self.preview_dock, self.tele_dock, self.control_dock, self.coach_dock, self.sit_dock, self.expl_dock):
            view_menu.addAction(d.toggleViewAction())
        self.menuBar().setVisible(True)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        self.st_src = QLabel("SRC idle")
        self.st_proc = QLabel("PROC —")
        self.st_lat = QLabel("LAT —")
        self.st_det = QLabel("DET —")
        self.st_ocr = QLabel("OCR —")
        self.st_rec = QLabel("")
        for w in (self.st_src, self.st_proc, self.st_lat, self.st_det, self.st_ocr, self.st_rec):
            sb.addWidget(w)
        mode = QLabel("local only · no game memory access · no input automation")
        mode.setObjectName("dim")
        sb.addPermanentWidget(mode)

    def _shortcuts(self) -> None:
        for key, fn in (("Space", lambda: self.pause_btn.toggle()), ("B", self.mark_burst),
                        ("F5", self.start_observation), ("Shift+F5", self.stop_observation),
                        ("N", self.pipeline.step), ("R", lambda: self.rec_btn.toggle()),
                        ("G", lambda: self.guid_act.toggle()), ("L", lambda: self.learning.toggle())):
            QShortcut(QKeySequence(key), self, activated=fn)

    def _restore_layout(self) -> None:
        self._default_state = self.saveState()
        ui = self.settings.ui
        if ui.window_geometry:
            self.restoreGeometry(QByteArray.fromBase64(ui.window_geometry.encode()))
        else:
            self.resize(1800, 1000)
        if ui.window_state:
            self.restoreState(QByteArray.fromBase64(ui.window_state.encode()))

    def _reset_layout(self) -> None:
        self.restoreState(self._default_state)

    def _configure_llm(self) -> None:
        self.llm = None
        if self.settings.llm.enabled:
            try:
                l = self.settings.llm
                self.llm = LocalLlmRephraser(l.endpoint, l.model, l.timeout_s)
            except ValueError as exc:
                QMessageBox.warning(self, "Local model", str(exc))

    # ------------------------------------------------------------------ controls
    def _scenario_changed(self) -> None:
        sid = self.scenario_combo.currentData()
        spec = SCENARIOS.get(sid)
        if spec is None:
            return
        self.scenario_desc.setText(spec.description + "  [SIMULATION]")
        idx = self.maneuver_combo.findData(spec.maneuver_id)
        if idx >= 0:
            self.maneuver_combo.setCurrentIndex(idx)

    def _source_changed(self) -> None:
        key = self.source_combo.currentData()
        self.source_stack.setCurrentIndex([k for k, _ in SOURCES].index(key))
        c = self.settings.capture
        target = f"monitor {c.monitor_index}" if c.mode == "monitor" else f"window containing '{c.window_title}'"
        self.screen_desc.setText(f"Captures {target} at {c.capture_fps:.0f} FPS (processing "
                                 f"{self.settings.processing.processing_fps:.0f} FPS). Default is a separate window — "
                                 "nothing is drawn over the game.")
        if key == "replay":
            self._refresh_replays()
        self._update_cal_note()

    def _update_cal_note(self) -> None:
        if self.source_combo.currentData() == "synthetic":
            self.cal_note.setText("Synthetic scenarios use their own HUD layout. Calibration applies to live capture "
                                  "and video.")
        else:
            n = sum(1 for r in self.settings.hud.regions if r.enabled)
            z = len(self.settings.processing.exclude_rects)
            self.cal_note.setText(f"{n} HUD region(s), {z} exclusion zone(s). Draw one box per HUD value around a "
                                  "single text line; in third-person view, add an exclusion zone over your own "
                                  "aircraft.")

    def _refresh_replays(self) -> None:
        self.replay_combo.clear()
        if self.store is None:
            return
        for s in self.store.list_sessions():
            if s["n_frames"]:
                self.replay_combo.addItem(f"#{s['id']} {s['started_at']} {s['source_kind']} {s['scenario'] or ''}",
                                          s["id"])

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose gameplay video", "",
                                              "Video (*.mp4 *.mkv *.avi *.mov *.webm);;All files (*)")
        if path:
            self.video_path = path
            self.video_label.setText(path)

    def _maneuver_changed(self) -> None:
        mid = self.maneuver_combo.currentData()
        if mid and mid != self.pipeline.engine.d.id:
            self.pipeline.select_maneuver(mid)

    def _learning_toggled(self, on: bool) -> None:
        self.settings.training.learning_mode = on

    def _pause_toggled(self, paused: bool) -> None:
        if paused:
            self.pipeline.pause()
            self.pause_btn.setText("▶ Resume")
        else:
            self.pipeline.resume()
            self.pause_btn.setText("❚❚ Pause")

    def _record_toggled(self, on: bool) -> None:
        if self.store is None:
            return
        if on:
            scen = self.scenario_combo.currentData() if self.source_combo.currentData() == "synthetic" else ""
            sid = self.pipeline.start_recording(scen)
            self.rec_btn.setText(f"■ Stop rec #{sid}")
        else:
            sid = self.pipeline.stop_recording()
            self.rec_btn.setText("● Record")
            self.review.refresh()
            self.gunnery.refresh_sessions()
            if sid is not None:
                self.statusBar().showMessage(f"Session #{sid} saved — see Session review", 5000)

    def mark_burst(self) -> None:
        self.pipeline.mark("burst")
        self.statusBar().showMessage("Burst marked" + ("" if self.pipeline.recorder else
                                                       " (not recording: start recording to keep marks)"), 2000)

    def _track_clicked(self, tid) -> None:
        self.pipeline.lock_track(tid)
        self.preview.locked_track = tid

    def _toggle_overlays(self, on: bool) -> None:
        self.preview.show_overlays = on
        self.settings.ui.show_overlays = on
        self.preview.update()

    def _toggle_calibration(self, on: bool) -> None:
        self.preview.calibrating = on
        self.preview.calibration_field = self.cal_field.currentText()
        self.preview.update()

    def _region_drawn(self, field: str, rect: tuple) -> None:
        if field == "exclude zone":
            self.settings.processing.exclude_rects = (self.settings.processing.exclude_rects + [tuple(rect)])[-16:]
            self.preview.exclude_rects = self.settings.processing.exclude_rects
            self.settings_store.save(self.settings)
            self.statusBar().showMessage("Detector exclusion zone added", 3000)
            return
        regs = [r for r in self.settings.hud.regions if r.field != field]
        regs.append(HudRegion(field, tuple(rect), True, field))
        self.settings.hud.regions = regs
        self.settings_store.save(self.settings)
        self._update_cal_note()
        self.statusBar().showMessage(f"HUD region for {field} saved", 3000)

    def _clear_region(self) -> None:
        f = self.cal_field.currentText()
        if f == "exclude zone":
            self.settings.processing.exclude_rects = []
            self.preview.exclude_rects = []
            self.settings_store.save(self.settings)
            return
        self.settings.hud.regions = [r for r in self.settings.hud.regions if r.field != f]
        self.settings_store.save(self.settings)
        self._update_cal_note()

    def _test_ocr(self) -> None:
        img, t = self.pipeline.last_image, self.pipeline.last_timestamp
        if img is None:
            QMessageBox.information(self, "Test OCR", "No frame available yet.")
            return
        res = self.pipeline.latest()
        regions = res.hud_regions if res is not None and res.hud_regions else self.settings.hud.regions
        self.statusBar().showMessage("Running OCR on the current frame…")
        self._ocr_future = self._executor.submit(self.pipeline.hud.read_sync, img.copy(), regions, t)

    # ------------------------------------------------------------------ observation lifecycle
    def _make_source(self):
        key = self.source_combo.currentData()
        s = self.settings
        if key == "synthetic":
            syn = s.synthetic
            syn.scenario = self.scenario_combo.currentData()
            syn.target_behavior = self.target_beh.currentData()
            syn.target_speed_kmh = self.t_speed.value()
            syn.target_turn_g = self.t_g.value()
            syn.student_error = self.s_err.value()
            syn.speed = self.s_speed.value()
            syn.telemetry = self.tele_mode.currentData()
            return SyntheticSource(syn.scenario, syn.frame_rate, syn.speed, True, student_error=syn.student_error,
                                   seed=syn.seed, target_behavior=syn.target_behavior,
                                   target_speed_kmh=syn.target_speed_kmh, target_turn_g=syn.target_turn_g,
                                   width=syn.width, height=syn.height)
        if key == "screen":
            c = s.capture
            return ScreenCaptureSource(c.mode, c.monitor_index, c.window_title, c.capture_fps, c.max_width)
        if key == "replay":
            sid = self.replay_combo.currentData()
            if sid is None or self.store is None:
                QMessageBox.information(self, "Replay", "No recorded session with frames is available.")
                return None
            return SessionReplaySource(self.store, int(sid), self.s_speed.value())
        if key == "video":
            if not self.video_path:
                self._choose_video()
            if not self.video_path:
                return None
            return VideoFileSource(self.video_path, 1.0, False, s.capture.max_width)
        return None

    def start_observation(self) -> None:
        src = self._make_source()
        if src is None:
            return
        if self.pause_btn.isChecked():
            self.pause_btn.blockSignals(True)
            self.pause_btn.setChecked(False)
            self.pause_btn.setText("❚❚ Pause")
            self.pause_btn.blockSignals(False)
        self.pipeline.set_source(src)
        self.preview.placeholder = "Waiting for the first frame…"
        self.preview.clear()
        log.info("Started source %s", src.name)

    def stop_observation(self) -> None:
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)
        self.pipeline.set_source(None)
        self.preview.placeholder = "Observation stopped."
        self.preview.clear()

    def _replay_session(self, sid: int) -> None:
        self.source_combo.setCurrentIndex([k for k, _ in SOURCES].index("replay"))
        self._refresh_replays()
        idx = self.replay_combo.findData(sid)
        if idx < 0:
            QMessageBox.information(self, "Replay", "This session has no recorded frames.")
            return
        self.replay_combo.setCurrentIndex(idx)
        self.tabs.setCurrentIndex(0)
        self.start_observation()

    def toggle_guidance(self, on: bool) -> None:
        self.settings.ui.guidance_window = on
        if on and self.guidance is None:
            self.guidance = GuidanceWindow(self.settings.ui.guidance_always_on_top)
            if self.settings.ui.guidance_geometry:
                self.guidance.restoreGeometry(QByteArray.fromBase64(self.settings.ui.guidance_geometry.encode()))
            self.guidance.setStyleSheet(theme.STYLESHEET)
            self.guidance.closed.connect(lambda: self.guid_act.setChecked(False))
            self.guidance.show()
        elif not on and self.guidance is not None:
            self.settings.ui.guidance_geometry = bytes(self.guidance.saveGeometry().toBase64()).decode()
            g, self.guidance = self.guidance, None
            g.close()
        if self.guid_act.isChecked() != on:
            self.guid_act.setChecked(on)

    def toggle_overlay(self, on: bool) -> None:
        if on and self.overlay is None:
            self.overlay = CoachingOverlay(self.settings.overlay)
            self._update_overlay_area()
            self.overlay.show()
            self.overlay.set_result(self.pipeline.latest())
            self.overlay_timer.start(1000)
            if not self.overlay.capture_excluded:
                self.statusBar().showMessage("Overlay shown; this Windows version cannot hide it from capture, so "
                                             "its area is masked from detection.", 6000)
        elif not on and self.overlay is not None:
            self.overlay_timer.stop()
            ov, self.overlay = self.overlay, None
            self.pipeline.overlay_exclude = None
            ov.close()
        if self.ov_act.isChecked() != on:
            self.ov_act.setChecked(on)

    def _update_overlay_area(self) -> None:
        ov = self.overlay
        if ov is None:
            return
        c = self.settings.capture
        ov.cfg = self.settings.overlay
        ov.update_area(c.mode, c.monitor_index, c.window_title)
        self.pipeline.overlay_exclude = None if ov.capture_excluded else ov.exclusion_rect()

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            new = dlg.result_settings()
            new.ui = self.settings.ui
            new.hud.regions = self.settings.hud.regions
            new.processing.exclude_rects = self.settings.processing.exclude_rects
            new.training.selected_maneuver = self.settings.training.selected_maneuver
            new.training.learning_mode = self.settings.training.learning_mode
            self.settings = new
            self.pipeline.apply_settings(new)
            self.settings_store.save(new)
            self._configure_llm()
            self._update_overlay_area()
            self._source_changed()

    # ------------------------------------------------------------------ periodic updates
    def _tab_changed(self, idx: int) -> None:
        if self.tabs.widget(idx) is self.review:
            self.review.refresh()
        if self.tabs.widget(idx) is self.gunnery:
            self.gunnery.refresh_sessions()

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        self.view.tick(dt)
        if self.guidance is not None:
            self.guidance.view.tick(dt)
        self.gunnery.tick(dt)
        res = self.pipeline.latest()
        if res is not None and res.seq != self._last_seq:
            self._last_seq = res.seq
            self._render(res)
        if self._ocr_future is not None and self._ocr_future.done():
            fut, self._ocr_future = self._ocr_future, None
            try:
                vals = fut.result()
                text = "\n".join(f"{k}: {v.value if v.available else 'UNAVAILABLE'}  (conf {v.confidence:.2f}) "
                                 f"{v.note}" for k, v in vals.items()) or "No enabled HUD regions."
            except Exception as exc:  # noqa: BLE001
                text = f"OCR failed: {exc}"
            self.statusBar().clearMessage()
            QMessageBox.information(self, "Test OCR", text)

    def _render(self, res: PipelineResult) -> None:
        defn = self.defs.get(res.maneuver.maneuver_id)
        t = self.settings.training
        self.preview.set_result(res)
        self.view.set_result(res, defn, t.teaching_lead_time_s, t.min_safe_speed_kmh)
        if self.guidance is not None:
            self.guidance.set_result(res, defn, t.teaching_lead_time_s, t.min_safe_speed_kmh)
        if self.overlay is not None:
            self.overlay.set_result(res)
        self.coach.set_result(res)
        self.situation.set_lines(res.situation)
        self.telemetry.set_result(res)
        text = res.explanation
        if self.llm is not None:
            if time.monotonic() - self._last_llm > 3.0:
                self._last_llm = time.monotonic()
                self.llm.request(res.explanation)
            if self.llm.result:
                text += "\n\n[Local model rephrasing — wording only; numbers checked against the engine]\n" + \
                        self.llm.result
            elif self.llm.status not in ("idle", "ok"):
                text += f"\n\n[Local model: {self.llm.status}]"
        self.explanation.set_text(text)
        idx = self.maneuver_combo.findData(res.maneuver.maneuver_id)
        if idx >= 0 and idx != self.maneuver_combo.currentIndex():
            self.maneuver_combo.blockSignals(True)
            self.maneuver_combo.setCurrentIndex(idx)
            self.maneuver_combo.blockSignals(False)

    def _update_diagnostics(self) -> None:
        p = self.pipeline
        st = p.source_status()
        col = {SourceState.RUNNING: theme.PRIMARY, SourceState.PAUSED: theme.MUTED, SourceState.WAITING: theme.AMBER,
               SourceState.ERROR: theme.RED, SourceState.FINISHED: theme.MUTED}
        if st is None:
            self.st_src.setText("SRC idle")
            self.st_src.setStyleSheet(f"color: {theme.TEXT_DIM.name()}")
        else:
            msg = f" — {st.message}" if st.message else ""
            self.st_src.setText(f"SRC {st.state.value.upper()} {st.fps:.1f} fps{msg}")
            self.st_src.setStyleSheet(f"color: {col.get(st.state, theme.TEXT).name()}")
        tm = p.stats.timings
        self.st_proc.setText(f"PROC {p.stats.fps:.1f} fps")
        lat = tm.get("latency_ms")
        self.st_lat.setText(f"LAT {lat:.0f} ms" if lat is not None else "LAT —")
        self.st_det.setText(f"DET {p.detector.kind} {tm.get('detect_ms', 0):.0f} ms")
        self.st_ocr.setText(f"OCR {p.hud.engine_status if p.hud.enabled or p.hud.engine_status != 'disabled' else 'off'}"
                            f" {p.hud.last_ocr_ms:.0f} ms")
        self.st_rec.setText(f"● REC #{p.session_id}" if p.recorder else "")
        self.st_rec.setStyleSheet(f"color: {theme.AMBER.name()}")
        if self.tabs.currentIndex() == 3:
            lines = [
                f"Source: {p.source.name if p.source else 'none'}  status={st}",
                f"Latest-frame slot: put={p.slot.put_count} dropped(stale, discarded)={p.slot.dropped}",
                f"Pipeline: processed={p.stats.processed} stale_updates={p.stats.stale_updates} fps={p.stats.fps:.1f}",
                "Timings (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in sorted(tm.items())),
                f"Detector: {p.detector.name} [{p.detector.kind}] — {p.detector.status_message}",
                f"HUD OCR: {p.hud.engine_status}; rate {p.hud.rate_hz} Hz; last {p.hud.last_ocr_ms:.0f} ms",
                f"Recorder: {'session #' + str(p.session_id) if p.recorder else 'off'}"
                + (f" dropped={p.recorder.dropped} obs={p.recorder.n_obs} frames={p.recorder.n_frames}"
                   if p.recorder else ""),
                f"Overlay: {'on' if self.overlay else 'off'}"
                + (f" (excluded from capture: {self.overlay.capture_excluded})" if self.overlay else "")
                + f" · global hotkeys: {', '.join(self.hotkeys.registered) or 'none'}"
                + (f" · unavailable (in use): {', '.join(self.hotkeys.failed)}" if self.hotkeys.failed else ""),
                f"Data directory: {data_dir()}",
                f"Log file: {log_path()}",
                f"Python {sys.version.split()[0]} · project {PROJECT_ROOT}",
            ]
            if hasattr(p.source, "grab_ms"):
                lines.insert(1, f"Screen grab: {p.source.grab_ms:.1f} ms")
            if hasattr(p.source, "render_ms"):
                lines.insert(1, f"Synthetic render: {p.source.render_ms:.1f} ms (simulation)")
            self.diag.setPlainText("\n".join(lines))

    def _run_benchmark(self) -> None:
        if self._bench is not None:
            return
        self.bench_out.setPlainText("Running benchmark (about 20 s)…")
        self._bench = QProcess(self)
        self._bench.setWorkingDirectory(str(PROJECT_ROOT))
        self._bench.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._bench.finished.connect(self._bench_done)
        self._bench.start(sys.executable, ["-m", "app.benchmark"])

    def _bench_done(self, *_args) -> None:
        out = bytes(self._bench.readAll()).decode(errors="replace")
        self.bench_out.setPlainText(out)
        self._bench = None

    # ------------------------------------------------------------------ shutdown
    def closeEvent(self, e) -> None:
        ui = self.settings.ui
        ui.window_geometry = bytes(self.saveGeometry().toBase64()).decode()
        ui.window_state = bytes(self.saveState().toBase64()).decode()
        if self.guidance is not None:
            ui.guidance_geometry = bytes(self.guidance.saveGeometry().toBase64()).decode()
            self.guidance.close()
        if self.overlay is not None:
            self.overlay.close()
        self.hotkeys.unregister_all()
        try:
            self.settings_store.save(self.settings)
        except OSError:
            log.exception("Failed to save settings")
        self.timer.stop()
        self.pipeline.shutdown()
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(e)

    # ------------------------------------------------------------------ smoke test support
    def smoke_report(self) -> dict:
        p = self.pipeline
        res = p.latest()
        return {
            "processed": p.stats.processed, "proc_fps": round(p.stats.fps, 1),
            "timings": {k: round(v, 1) for k, v in p.stats.timings.items()},
            "source": str(p.source_status()), "detector": p.detector.kind, "ocr": p.hud.engine_status,
            "maneuver": res.maneuver.maneuver_id if res else None,
            "state": res.maneuver.state.value if res else None,
            "phase": res.maneuver.phase_name if res else None,
            "top_rec": res.recommendations[0].action if res and res.recommendations else None,
            "slot_dropped": p.slot.dropped,
        }

    def dump_report(self) -> str:
        return json.dumps(self.smoke_report(), indent=1)
