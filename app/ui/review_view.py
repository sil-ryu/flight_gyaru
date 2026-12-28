"""Session review tab: list recorded sessions, show summaries and timelines, start replays."""
from __future__ import annotations

import json
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPolygonF
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from app.storage.session_store import SessionStore
from app.training.session_review import summarize_session
from app.ui import theme
from app.ui.maneuver_view import _pen


class TimelineWidget(QWidget):
    """State band + tracking confidence + airspeed for a recorded session."""

    def __init__(self) -> None:
        super().__init__()
        self.obs: list[dict] = []
        self.events: list[dict] = []
        self.setMinimumHeight(170)

    def set_data(self, obs: list[dict], events: list[dict]) -> None:
        self.obs, self.events = obs, events
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.PANEL)
        r = QRectF(self.rect()).adjusted(50, 10, -10, -20)
        if len(self.obs) < 2:
            p.setPen(theme.TEXT_DIM)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a session")
            return
        t0, t1 = self.obs[0]["t"], self.obs[-1]["t"]
        X = lambda t: r.x() + (t - t0) / max(1e-6, t1 - t0) * r.width()  # noqa: E731
        band = QRectF(r.x(), r.y(), r.width(), 16)
        for a, b in zip(self.obs, self.obs[1:]):
            col = theme.STATE_COLORS.get(a["state"], theme.FAINT)
            p.fillRect(QRectF(X(a["t"]), band.y(), max(1.0, X(b["t"]) - X(a["t"])), band.height()),
                       theme.with_alpha(col, 140))
        p.setFont(theme.mono(7))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QPointF(4, band.center().y() + 3), "state")
        g = QRectF(r.x(), band.bottom() + 8, r.width(), r.height() - 24)
        p.setPen(_pen(theme.FAINT))
        p.drawRect(g)

        def series(key, lo, hi, col, label, y_label):
            pts = []
            for o in self.obs:
                f = o["facts"].get(key)
                if f and f.get("provenance") != "unavailable" and f.get("value") is not None:
                    v = float(f["value"]) if not isinstance(f["value"], bool) else float(f["confidence"] if f["value"] else 0)
                    pts.append(QPointF(X(o["t"]), g.bottom() - (min(hi, max(lo, v)) - lo) / (hi - lo) * g.height()))
            if len(pts) > 1:
                p.setPen(_pen(col, 1.4))
                p.drawPolyline(QPolygonF(pts))
            p.setPen(col)
            p.drawText(QPointF(4, g.y() + y_label), label)

        series("target_tracked", 0, 1, theme.PRIMARY, "track", 12)
        speeds = [float(o["facts"]["airspeed"]["value"]) for o in self.obs
                  if o["facts"].get("airspeed", {}).get("provenance") not in (None, "unavailable")]
        if speeds:
            series("airspeed", min(speeds) - 20, max(speeds) + 20, theme.AMBER, "speed", 28)
        for e in self.events:
            if e["kind"] in ("burst", "declaration"):
                x = X(e["t"])
                p.setPen(_pen(theme.GHOST, 1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, g.top()), QPointF(x, g.bottom()))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QPointF(r.x(), self.height() - 4), f"{t0:.1f}s")
        p.drawText(QPointF(r.right() - 40, self.height() - 4), f"{t1:.1f}s")


class ReviewView(QWidget):
    replayRequested = Signal(int)

    def __init__(self, store: Optional[SessionStore], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.store = store
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["id", "started", "source", "scenario", "maneuver", "duration",
                                              "tracked", "frames"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._selected)
        btns = QHBoxLayout()
        for text, fn in (("Refresh", self.refresh), ("Replay selected", self._replay),
                         ("Re-summarise", self._resummarise), ("Delete selected", self._delete)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            btns.addWidget(b)
        btns.addStretch(1)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.timeline = TimelineWidget()
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.timeline)
        rl.addWidget(self.summary, 1)
        split = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addLayout(btns)
        tl.addWidget(self.table)
        split.addWidget(top)
        split.addWidget(right)
        split.setSizes([220, 420])
        lay = QVBoxLayout(self)
        lay.addWidget(split)

    def _sid(self) -> Optional[int]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return int(self.table.item(rows[0].row(), 0).text())

    def refresh(self) -> None:
        if self.store is None:
            return
        sessions = self.store.list_sessions()
        self.table.setRowCount(len(sessions))
        for i, s in enumerate(sessions):
            summ = s.get("summary") or {}
            tr = (summ.get("tracking") or {}).get("time_tracked_frac")
            vals = [s["id"], s["started_at"], s["source_kind"], s["scenario"] or "", s["maneuver"] or "",
                    f"{summ.get('duration_s', 0):.0f}s" if summ else ("recording" if not s["ended_at"] else "—"),
                    f"{tr:.0%}" if tr is not None else "—", s["n_frames"]]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))

    def _selected(self) -> None:
        sid = self._sid()
        if sid is None or self.store is None:
            return
        s = self.store.get_session(sid)
        summ = s.get("summary")
        self.timeline.set_data(self.store.observations(sid), self.store.events(sid))
        if not summ:
            self.summary.setPlainText("No summary yet (session still recording or interrupted). Use Re-summarise.")
            return
        lines = [f"Session #{sid}  ·  {s['source_kind']}  ·  {s['scenario'] or ''}  ·  {s['maneuver'] or ''}", "",
                 "LEARNING POINTS"] + [f"  • {pt}" for pt in summ.get("points", [])] + ["", "DETAILS",
                 json.dumps({k: v for k, v in summ.items() if k != "points"}, indent=2)]
        self.summary.setPlainText("\n".join(lines))

    def _replay(self) -> None:
        sid = self._sid()
        if sid is not None:
            self.replayRequested.emit(sid)

    def _resummarise(self) -> None:
        sid = self._sid()
        if sid is None or self.store is None:
            return
        summ = summarize_session(self.store, sid)
        if summ is not None:
            self.store.save_summary(sid, summ)
        self.refresh()

    def _delete(self) -> None:
        sid = self._sid()
        if sid is None or self.store is None:
            return
        if QMessageBox.question(self, "Delete session", f"Delete session #{sid} and its recorded frames?") \
                == QMessageBox.StandardButton.Yes:
            self.store.delete_session(sid)
            self.refresh()
            self.summary.clear()
            self.timeline.set_data([], [])
