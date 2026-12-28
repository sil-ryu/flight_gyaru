"""Optional separate always-on-top guidance window (a normal desktop window, not a game overlay)."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.capture.frame_pipeline import PipelineResult
from app.tactics.maneuver_engine import ManeuverDef
from app.ui.maneuver_view import ManeuverView


class GuidanceWindow(QWidget):
    closed = Signal()

    def __init__(self, always_on_top: bool = True, parent: Optional[QWidget] = None) -> None:
        flags = Qt.WindowType.Window | Qt.WindowType.Tool
        if always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        super().__init__(parent, flags)
        self.setWindowTitle("KAGE LIVE — Guidance")
        self.setObjectName("root")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.view = ManeuverView(compact=True)
        lay.addWidget(self.view)
        self.resize(520, 420)

    def set_result(self, res: Optional[PipelineResult], defn: Optional[ManeuverDef], lead_time: float,
                   min_safe: float) -> None:
        self.view.set_result(res, defn, lead_time, min_safe)

    def closeEvent(self, e) -> None:
        self.closed.emit()
        super().closeEvent(e)
