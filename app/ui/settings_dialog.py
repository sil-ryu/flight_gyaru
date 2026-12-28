"""Settings dialog (capture, perception, training, recording, explanations)."""
from __future__ import annotations

import copy
from typing import Optional

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from app.capture.screen_capture import list_monitors, list_windows
from app.storage.settings import Settings


def _dspin(lo, hi, val, step=1.0, dec=1) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    return s


def _ispin(lo, hi, val) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    return s


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("KAGE LIVE — Settings")
        self.s = copy.deepcopy(settings)
        tabs = QTabWidget()
        tabs.addTab(self._capture_tab(), "Capture")
        tabs.addTab(self._perception_tab(), "Perception")
        tabs.addTab(self._training_tab(), "Training")
        tabs.addTab(self._overlay_tab(), "Overlay")
        tabs.addTab(self._recording_tab(), "Recording")
        tabs.addTab(self._llm_tab(), "Explanations")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(buttons)
        self.resize(560, 460)

    def _capture_tab(self) -> QWidget:
        c = self.s.capture
        w = QWidget()
        f = QFormLayout(w)
        self.cap_mode = QComboBox()
        self.cap_mode.addItems(["monitor", "window"])
        self.cap_mode.setCurrentText(c.mode)
        self.monitor = QComboBox()
        for i, m in enumerate(list_monitors()):
            label = "all monitors" if i == 0 else f"monitor {i}: {m['width']}x{m['height']}"
            self.monitor.addItem(label, i)
        idx = self.monitor.findData(c.monitor_index)
        self.monitor.setCurrentIndex(max(0, idx))
        row = QHBoxLayout()
        self.window_title = QLineEdit(c.window_title)
        self.window_pick = QComboBox()
        self.window_pick.setMinimumWidth(160)
        refresh = QPushButton("List windows")
        refresh.clicked.connect(self._refresh_windows)
        self.window_pick.activated.connect(lambda _i: self.window_title.setText(self.window_pick.currentText()))
        row.addWidget(self.window_title, 2)
        row.addWidget(self.window_pick, 2)
        row.addWidget(refresh)
        self.cap_fps = _dspin(1, 60, c.capture_fps)
        self.max_width = _ispin(320, 3840, c.max_width)
        f.addRow("Capture mode", self.cap_mode)
        f.addRow("Monitor", self.monitor)
        f.addRow("Window title contains", row)
        f.addRow("Capture rate (FPS)", self.cap_fps)
        f.addRow("Processing width (px)", self.max_width)
        note = QLabel("Capture is local only. KAGE reads screen pixels; it never reads game memory, injects code "
                      "or sends input to the game.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        f.addRow(note)
        return w

    def _refresh_windows(self) -> None:
        self.window_pick.clear()
        for win in list_windows():
            self.window_pick.addItem(win.title)

    def _perception_tab(self) -> QWidget:
        p = self.s.processing
        w = QWidget()
        f = QFormLayout(w)
        self.proc_fps = _dspin(1, 60, p.processing_fps)
        self.detector = QComboBox()
        self.detector.addItems(["auto", "onnx", "heuristic", "none"])
        self.detector.setCurrentText(p.detector)
        self.model_path = QLineEdit(p.onnx_model_path)
        self.use_gpu = QCheckBox("Use GPU execution provider if available")
        self.use_gpu.setChecked(p.onnx_use_gpu)
        self.det_conf = _dspin(0.05, 0.95, p.detector_conf_threshold, 0.05, 2)
        self.ocr_on = QCheckBox("Read HUD values with OCR")
        self.ocr_on.setChecked(p.ocr_enabled)
        self.ocr_rate = _dspin(0.5, 15, p.ocr_rate_hz, 0.5)
        self.ocr_min = _dspin(0.1, 0.99, p.ocr_min_confidence, 0.05, 2)
        self.stale = _dspin(0.2, 10, p.stale_after_s, 0.1)
        self.aim_x = _dspin(0, 1, p.aim_reference[0], 0.01, 3)
        self.aim_y = _dspin(0, 1, p.aim_reference[1], 0.01, 3)
        self.speed_unit = QComboBox()
        self.speed_unit.addItems(["km/h", "mph", "kt"])
        self.speed_unit.setCurrentText(self.s.hud.speed_unit)
        self.alt_unit = QComboBox()
        self.alt_unit.addItems(["m", "ft"])
        self.alt_unit.setCurrentText(self.s.hud.altitude_unit)
        f.addRow("Processing rate (FPS)", self.proc_fps)
        f.addRow("Detector", self.detector)
        f.addRow("ONNX model path", self.model_path)
        f.addRow("", self.use_gpu)
        f.addRow("Detection threshold", self.det_conf)
        f.addRow("", self.ocr_on)
        f.addRow("OCR rate (Hz)", self.ocr_rate)
        f.addRow("OCR min confidence", self.ocr_min)
        f.addRow("Stale after (s)", self.stale)
        f.addRow("Aim reference x (0-1)", self.aim_x)
        f.addRow("Aim reference y (0-1)", self.aim_y)
        f.addRow("HUD speed unit (if not shown)", self.speed_unit)
        f.addRow("HUD altitude unit (if not shown)", self.alt_unit)
        return w

    def _training_tab(self) -> QWidget:
        t = self.s.training
        w = QWidget()
        f = QFormLayout(w)
        self.min_speed = _dspin(80, 900, t.min_safe_speed_kmh, 10, 0)
        self.speed_loss = _dspin(1, 60, t.speed_loss_threshold_kmhps, 1)
        self.lead_time = _dspin(0.1, 2.0, t.teaching_lead_time_s, 0.05, 2)
        self.auto_switch = QCheckBox("Switch maneuver automatically when the observed situation fits another one")
        self.auto_switch.setChecked(t.auto_switch_maneuver)
        f.addRow("Safe minimum speed (km/h)", self.min_speed)
        f.addRow("Speed-loss warning (km/h per s)", self.speed_loss)
        f.addRow("Illustrative lead time (s)", self.lead_time)
        f.addRow("", self.auto_switch)
        note = QLabel("Safe minimum speed depends on your aircraft. The illustrative lead time only scales the "
                      "on-screen ghost; it is a teaching aid, not a ballistic solution.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        f.addRow(note)
        return w

    def _overlay_tab(self) -> QWidget:
        from app.ui.hotkeys import DEFAULT_HOTKEYS
        from app.ui.overlay import ANCHORS
        o = self.s.overlay
        w = QWidget()
        f = QFormLayout(w)
        self.ov_on = QCheckBox("Show the coaching overlay at start-up")
        self.ov_on.setChecked(o.enabled)
        self.ov_anchor = QComboBox()
        self.ov_anchor.addItems(ANCHORS)
        self.ov_anchor.setCurrentText(o.anchor)
        self.ov_opacity = _dspin(0.3, 1.0, o.opacity, 0.05, 2)
        self.ov_scale = _dspin(0.6, 2.5, o.scale, 0.1, 2)
        self.ov_mx = _ispin(0, 2000, o.margin_x)
        self.ov_my = _ispin(0, 2000, o.margin_y)
        f.addRow("", self.ov_on)
        f.addRow("Panel position", self.ov_anchor)
        f.addRow("Opacity", self.ov_opacity)
        f.addRow("Size", self.ov_scale)
        f.addRow("Horizontal margin (px)", self.ov_mx)
        f.addRow("Vertical margin (px)", self.ov_my)
        keys = "\n".join(f"Ctrl+Alt+{k}: {v}" for k, v in DEFAULT_HOTKEYS.items())
        note = QLabel("The overlay is a separate click-through window drawn over the game area (use windowed or "
                      "borderless mode). It shows coaching only — no aim or lead markers on aircraft in live play. "
                      "It is excluded from screen capture.\n\nGlobal hotkeys (work while the game has focus):\n"
                      + keys)
        note.setWordWrap(True)
        note.setObjectName("dim")
        f.addRow(note)
        return w

    def _recording_tab(self) -> QWidget:
        r = self.s.recording
        w = QWidget()
        f = QFormLayout(w)
        self.rec_frames = QCheckBox("Record frames (needed for replay)")
        self.rec_frames.setChecked(r.record_frames)
        self.rec_fps = _dspin(0.5, 30, r.frame_fps, 0.5)
        self.rec_width = _ispin(320, 1920, r.frame_width)
        self.rec_q = _ispin(30, 95, r.jpeg_quality)
        self.obs_hz = _dspin(1, 30, r.observation_hz)
        f.addRow("", self.rec_frames)
        f.addRow("Frame rate (FPS)", self.rec_fps)
        f.addRow("Frame width (px)", self.rec_width)
        f.addRow("JPEG quality", self.rec_q)
        f.addRow("Observation rate (Hz)", self.obs_hz)
        return w

    def _llm_tab(self) -> QWidget:
        l = self.s.llm
        w = QWidget()
        f = QFormLayout(w)
        self.llm_on = QCheckBox("Rephrase explanations with a LOCAL model (Ollama-compatible)")
        self.llm_on.setChecked(l.enabled)
        self.llm_url = QLineEdit(l.endpoint)
        self.llm_model = QLineEdit(l.model)
        f.addRow("", self.llm_on)
        f.addRow("Endpoint (localhost only)", self.llm_url)
        f.addRow("Model", self.llm_model)
        note = QLabel("Optional and off by default. The model only rephrases the deterministic explanation; "
                      "replies that introduce new numbers are discarded. No cloud service is used.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        f.addRow(note)
        return w

    def result_settings(self) -> Settings:
        s = self.s
        c, p, t, r, l = s.capture, s.processing, s.training, s.recording, s.llm
        c.mode = self.cap_mode.currentText()
        c.monitor_index = int(self.monitor.currentData() or 1)
        c.window_title = self.window_title.text().strip()
        c.capture_fps = self.cap_fps.value()
        c.max_width = self.max_width.value()
        p.processing_fps = self.proc_fps.value()
        p.detector = self.detector.currentText()
        p.onnx_model_path = self.model_path.text().strip()
        p.onnx_use_gpu = self.use_gpu.isChecked()
        p.detector_conf_threshold = self.det_conf.value()
        p.ocr_enabled = self.ocr_on.isChecked()
        p.ocr_rate_hz = self.ocr_rate.value()
        p.ocr_min_confidence = self.ocr_min.value()
        p.stale_after_s = self.stale.value()
        p.aim_reference = (self.aim_x.value(), self.aim_y.value())
        s.hud.speed_unit = self.speed_unit.currentText()
        s.hud.altitude_unit = self.alt_unit.currentText()
        t.min_safe_speed_kmh = self.min_speed.value()
        t.speed_loss_threshold_kmhps = self.speed_loss.value()
        t.teaching_lead_time_s = self.lead_time.value()
        t.auto_switch_maneuver = self.auto_switch.isChecked()
        o = s.overlay
        o.enabled = self.ov_on.isChecked()
        o.anchor = self.ov_anchor.currentText()
        o.opacity = self.ov_opacity.value()
        o.scale = self.ov_scale.value()
        o.margin_x = self.ov_mx.value()
        o.margin_y = self.ov_my.value()
        r.record_frames = self.rec_frames.isChecked()
        r.frame_fps = self.rec_fps.value()
        r.frame_width = self.rec_width.value()
        r.jpeg_quality = self.rec_q.value()
        r.observation_hz = self.obs_hz.value()
        l.enabled = self.llm_on.isChecked()
        l.endpoint = self.llm_url.text().strip()
        l.model = self.llm_model.text().strip()
        return s.validate()
