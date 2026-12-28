"""Gunnery coach tab: lessons with illustrative diagrams, a textbook lead calculator and burst review."""
from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QPainter, QPolygonF
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QPlainTextEdit,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from app.gunnery.diagrams import lead_scene, lead_vs_range
from app.gunnery.training import LESSONS, analyze_burst, textbook_lead
from app.storage.session_store import SessionStore
from app.ui import theme
from app.ui.maneuver_view import _pen, arrow_head, ghost_aircraft, solid_aircraft
from app.ui.settings_dialog import _dspin


class GunneryDiagram(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.kind = "lead_triangle"
        self.anim = 0.0
        self.calc = (350.0, 90.0, 400.0, 800.0)  # target km/h, crossing deg, range m, projectile m/s
        self.review_points: list[tuple[str, float]] = []
        self.setMinimumSize(360, 300)

    def tick(self, dt: float) -> None:
        self.anim += dt
        if self.isVisible():
            self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.BG)
        r = QRectF(self.rect()).adjusted(8, 8, -8, -24)
        p.setPen(_pen(theme.FAINT))
        p.drawRect(r)
        getattr(self, f"_draw_{self.kind}", self._draw_lead_triangle)(p, r.adjusted(10, 10, -10, -10))
        p.setPen(theme.AMBER)
        p.setFont(theme.mono(8, True))
        p.drawText(QRectF(self.rect()).adjusted(8, 0, -8, -4), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                   "ILLUSTRATIVE DIAGRAM — teaching geometry, not a live firing solution")

    def _N(self, r: QRectF, x: float, y: float) -> QPointF:
        return QPointF(r.x() + x * r.width(), r.y() + y * r.height())

    def _draw_lead_triangle(self, p: QPainter, r: QRectF, crossing: float = 90.0) -> None:
        sc = lead_scene((self.anim / 2.5) % 1.0, crossing)
        N = lambda q: self._N(r, *q)  # noqa: E731
        p.setPen(_pen(theme.TEXT_DIM, 1, Qt.PenStyle.DotLine))
        p.drawLine(N(sc.target_now), N(sc.target_at_impact))
        arrow_head(p, N(sc.target_at_impact), N(sc.target_at_impact) - N(sc.target_now), 8)
        p.setPen(_pen(theme.RED, 1, Qt.PenStyle.DashLine))
        p.drawLine(N(sc.shooter), N(sc.target_now))
        p.setPen(_pen(theme.GHOST, 1.5, Qt.PenStyle.DashLine))
        p.drawLine(N(sc.shooter), N(sc.target_at_impact))
        solid_aircraft(p, N(sc.shooter), 0.0, 10, theme.PRIMARY)
        hd = math.atan2(sc.target_at_impact[0] - sc.target_now[0], -(sc.target_at_impact[1] - sc.target_now[1]))
        solid_aircraft(p, N(sc.target_current), hd, 9, theme.TEXT)
        ghost_aircraft(p, N(sc.target_at_impact), hd, 10)
        for q, col in ((sc.shot_at_target, theme.RED), (sc.shot_at_lead, theme.GHOST)):
            p.setBrush(QBrush(col))
            p.setPen(_pen(col))
            p.drawEllipse(N(q), 3, 3)
        p.setFont(theme.mono(8))
        p.setPen(theme.RED)
        p.drawText(N(sc.target_now) + QPointF(-120, -8), "aimed at target: misses behind")
        p.setPen(theme.GHOST)
        p.drawText(N(sc.target_at_impact) + QPointF(12, 0), "lead point: where it will be")
        p.setPen(theme.TEXT_DIM)
        p.drawText(N(sc.shooter) + QPointF(14, 4), "you")
        if self.kind == "crossing":
            p.setPen(theme.PRIMARY)
            p.drawText(r.adjusted(4, 4, -4, -4), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                       f"crossing angle {crossing:.0f}°")

    def _draw_crossing(self, p: QPainter, r: QRectF) -> None:
        crossing = 45 + 45 * math.sin(self.anim * 0.5)
        self._draw_lead_triangle(p, r, crossing)

    def _draw_range_tof(self, p: QPainter, r: QRectF) -> None:
        tspd, cross, rng, vp = self.calc
        ranges = [50.0 * i for i in range(1, 25)]
        pts = lead_vs_range(ranges, tspd, vp, cross)
        lmax = max(1.0, pts[-1][1])
        P = lambda rr, ll: QPointF(r.x() + rr / ranges[-1] * r.width(), r.bottom() - ll / lmax * r.height() * 0.9)  # noqa
        p.setPen(_pen(theme.GRID))
        for i in range(1, 6):
            y = r.bottom() - r.height() * 0.9 * i / 5
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(_pen(theme.GHOST, 2))
        p.drawPolyline(QPolygonF([P(a, b) for a, b in pts]))
        cur = lead_vs_range([rng], tspd, vp, cross)[0]
        c = P(*cur)
        p.setBrush(QBrush(theme.PRIMARY))
        p.drawEllipse(c, 4, 4)
        p.setFont(theme.mono(8))
        p.setPen(theme.PRIMARY)
        p.drawText(c + QPointF(8, -6), f"{rng:.0f} m → lead {cur[1]:.1f} m")
        p.setPen(theme.TEXT_DIM)
        p.drawText(r, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                   f"lead distance vs range ({tspd:.0f} km/h target, {cross:.0f}°, {vp:.0f} m/s rounds, no drag)")
        p.drawText(r, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight, f"range → {ranges[-1]:.0f} m")

    def _draw_closure(self, p: QPainter, r: QRectF) -> None:
        p.setFont(theme.mono(9))
        rows = [("Low crossing angle, moderate closure", 0.75, theme.GHOST),
                ("High crossing angle (snapshot)", 0.12, theme.AMBER),
                ("Very fast closure (overshoot risk)", 0.2, theme.AMBER)]
        for i, (label, frac, col) in enumerate(rows):
            y = r.y() + 30 + i * 70
            p.setPen(theme.TEXT)
            p.drawText(QPointF(r.x(), y), label)
            bar = QRectF(r.x(), y + 8, r.width(), 18)
            p.setPen(_pen(theme.FAINT))
            p.drawRect(bar)
            start = 0.5 - frac / 2
            p.fillRect(QRectF(bar.x() + bar.width() * start, bar.y(), bar.width() * frac, bar.height()),
                       theme.with_alpha(col, 120))
            t = (self.anim / 4.0) % 1.0
            p.setPen(_pen(theme.PRIMARY, 2))
            p.drawLine(QPointF(bar.x() + bar.width() * t, bar.y() - 3), QPointF(bar.x() + bar.width() * t, bar.bottom() + 3))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QPointF(r.x(), r.bottom() - 6), "shaded = time with a stable aiming picture (schematic)")

    def _draw_bursts(self, p: QPainter, r: QRectF) -> None:
        y = r.center().y()
        p.setPen(_pen(theme.TEXT_DIM, 1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        t = (self.anim * 0.15) % 1.0
        tx = r.left() + r.width() * t
        solid_aircraft(p, QPointF(tx, y), math.pi / 2, 9, theme.TEXT)
        groups = [(-60, theme.RED, "behind"), (0, theme.AMBER, "on target"), (40, theme.GHOST, "lead")]
        p.setFont(theme.mono(8))
        for k, (off, col, label) in enumerate(groups):
            gx = r.left() + r.width() * (0.2 + 0.3 * k)
            for i in range(4):
                p.setBrush(QBrush(col))
                p.setPen(_pen(col))
                p.drawEllipse(QPointF(gx + off * 0.3 + i * 6, y - 40 - i * 4), 2, 2)
            p.setPen(col)
            p.drawText(QPointF(gx - 20, y - 70), f"short burst: {label}")
        p.setPen(theme.TEXT_DIM)
        p.drawText(QPointF(r.x(), r.bottom() - 6), "Each short burst shows a separate, readable error")

    def _draw_review(self, p: QPainter, r: QRectF) -> None:
        c = r.center()
        w = r.width() * 0.4
        p.fillRect(QRectF(c.x() + 6, c.y() - 60, w - 6, 120), theme.with_alpha(theme.GHOST, 25))
        p.fillRect(QRectF(c.x() - w, c.y() - 60, w - 6, 120), theme.with_alpha(theme.RED, 25))
        p.setPen(_pen(theme.GRID_MAJOR))
        p.drawLine(QPointF(c.x() - w, c.y()), QPointF(c.x() + w, c.y()))
        solid_aircraft(p, c, math.pi / 2, 9, theme.TEXT)
        p.setFont(theme.mono(8))
        p.setPen(theme.RED)
        p.drawText(QPointF(c.x() - w, c.y() - 66), "aim BEHIND: rounds pass behind")
        p.setPen(theme.GHOST)
        p.drawText(QPointF(c.x() + 10, c.y() - 66), "aim AHEAD: lead applied")
        p.setPen(theme.TEXT_DIM)
        p.drawText(QPointF(c.x() + w - 60, c.y() + 16), "motion →")
        for i, (verdict, lead_px) in enumerate(self.review_points[:30]):
            x = c.x() + max(-w, min(w, lead_px * 2))
            col = {"behind": theme.RED, "ahead": theme.GHOST, "on_line": theme.AMBER}.get(verdict, theme.TEXT_DIM)
            p.setBrush(QBrush(col))
            p.setPen(_pen(col))
            p.drawEllipse(QPointF(x, c.y() + 30 + (i % 5) * 6), 3, 3)
        if not self.review_points:
            p.setPen(theme.TEXT_DIM)
            p.drawText(QPointF(r.x(), r.bottom() - 6), "Mark bursts during a recorded session to see them here.")


class GunneryView(QWidget):
    def __init__(self, store: Optional[SessionStore], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.store = store
        split = QSplitter()
        self.lessons = QListWidget()
        for les in LESSONS:
            self.lessons.addItem(les.title)
        self.lessons.currentRowChanged.connect(self._lesson)
        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.setContentsMargins(0, 0, 0, 0)
        self.diagram = GunneryDiagram()
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.text.setMinimumHeight(110)
        ml.addWidget(self.diagram, 3)
        ml.addWidget(self.text, 1)
        right = QWidget()
        rl = QVBoxLayout(right)
        calc = QGroupBox("Textbook lead calculator (your inputs)")
        cf = QFormLayout(calc)
        self.c_speed = _dspin(0, 1200, 350, 10, 0)
        self.c_angle = _dspin(0, 90, 90, 5, 0)
        self.c_range = _dspin(50, 2000, 400, 25, 0)
        self.c_vp = _dspin(200, 1500, 800, 10, 0)
        for w in (self.c_speed, self.c_angle, self.c_range, self.c_vp):
            w.valueChanged.connect(self._calc)
        cf.addRow("Target speed (km/h)", self.c_speed)
        cf.addRow("Crossing angle (°)", self.c_angle)
        cf.addRow("Range (m)", self.c_range)
        cf.addRow("Projectile speed (m/s)", self.c_vp)
        self.c_out = QLabel()
        self.c_out.setWordWrap(True)
        cf.addRow(self.c_out)
        rev = QGroupBox("Burst review (recorded sessions)")
        rvl = QVBoxLayout(rev)
        row = QHBoxLayout()
        self.session_pick = QComboBox()
        btn = QPushButton("Refresh")
        btn.clicked.connect(self.refresh_sessions)
        row.addWidget(self.session_pick, 1)
        row.addWidget(btn)
        self.session_pick.currentIndexChanged.connect(self._review)
        self.review_text = QPlainTextEdit()
        self.review_text.setReadOnly(True)
        rvl.addLayout(row)
        rvl.addWidget(self.review_text)
        rl.addWidget(calc)
        rl.addWidget(rev, 1)
        split.addWidget(self.lessons)
        split.addWidget(mid)
        split.addWidget(right)
        split.setSizes([220, 600, 380])
        lay = QVBoxLayout(self)
        lay.addWidget(split)
        self.lessons.setCurrentRow(0)
        self._calc()

    def tick(self, dt: float) -> None:
        self.diagram.tick(dt)

    def _lesson(self, row: int) -> None:
        if 0 <= row < len(LESSONS):
            les = LESSONS[row]
            self.diagram.kind = les.diagram
            self.text.setText(les.body)
            self.diagram.update()

    def _calc(self) -> None:
        try:
            res = textbook_lead(self.c_speed.value(), self.c_angle.value(), self.c_range.value(), self.c_vp.value())
        except ValueError as exc:
            self.c_out.setText(str(exc))
            return
        self.diagram.calc = (self.c_speed.value(), self.c_angle.value(), self.c_range.value(), self.c_vp.value())
        self.c_out.setText(
            f"flight time {res.time_of_flight_s:.2f} s · crossing speed {res.crossing_speed_ms:.0f} m/s\n"
            f"lead ≈ {res.lead_distance_m:.1f} m = {res.lead_angle_deg:.2f}° ({res.lead_angle_mils:.0f} mil)\n\n"
            "Assumptions:\n" + "\n".join(f"- {a}" for a in res.assumptions))
        self.diagram.update()

    def refresh_sessions(self) -> None:
        if self.store is None:
            return
        self.session_pick.blockSignals(True)
        self.session_pick.clear()
        for s in self.store.list_sessions():
            self.session_pick.addItem(f"#{s['id']} {s['started_at']} {s['source_kind']} {s['maneuver'] or ''}", s["id"])
        self.session_pick.blockSignals(False)
        self._review()

    def _review(self) -> None:
        sid = self.session_pick.currentData()
        if sid is None or self.store is None:
            return
        marks = [e for e in self.store.events(sid) if e["kind"] == "burst"]
        lines, pts = [], []
        for e in marks:
            br = analyze_burst(e["payload"] or {})
            lines.append(f"t={e['t']:.1f}s  {br.verdict.upper():12s} conf {br.confidence:.2f}\n  {br.message}")
            if br.lead_px is not None:
                pts.append((br.verdict, br.lead_px))
        self.review_text.setPlainText("\n\n".join(lines) or "No burst marks in this session. Use 'Mark burst' "
                                      "(or press B) while recording.")
        self.diagram.review_points = pts
