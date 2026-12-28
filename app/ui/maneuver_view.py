"""Full maneuver visualisation.

Left  : RELATIVE VIEW -- screen-space observations (target, trail, apparent
        motion, assumed aim reference) and the recommended correction drawn as a
        labelled ghost. Plus the AIM-vs-TARGET dial comparing observed aim history
        with the recommended zone.
Right : PLAN VIEW -- in simulation, a top-down (or side) view of simulator ground
        truth with the recommended path forward-simulated from the current state;
        otherwise the maneuver's schematic, explicitly labelled ILLUSTRATIVE.
Footer: energy, confidence and the checkpoint conditions the phase is waiting for.

Recommendations are always drawn dashed in the ghost colour and labelled; real
observations are solid. Nothing is drawn as a "live solution" when guidance is
suspended.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.capture.frame_pipeline import PipelineResult
from app.tactics.confidence import usable
from app.tactics.maneuver_engine import ManeuverDef, ManeuverState
from app.ui import theme

DASH = Qt.PenStyle.DashLine


def _pen(c: QColor, w: float = 1.0, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(c, w, style)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    return pen


def arrow_head(p: QPainter, tip: QPointF, direction: QPointF, size: float = 8.0) -> None:
    n = math.hypot(direction.x(), direction.y())
    if n < 1e-6:
        return
    dx, dy = direction.x() / n, direction.y() / n
    left = QPointF(tip.x() - size * (dx * 0.9 - dy * 0.5), tip.y() - size * (dy * 0.9 + dx * 0.5))
    right = QPointF(tip.x() - size * (dx * 0.9 + dy * 0.5), tip.y() - size * (dy * 0.9 - dx * 0.5))
    p.drawPolyline(QPolygonF([left, tip, right]))


def ghost_aircraft(p: QPainter, c: QPointF, heading_rad: float, size: float, bank_deg: float = 0.0,
                   color: QColor = theme.GHOST) -> None:
    """Dashed outline aircraft symbol (top view). Heading 0 = up on screen."""
    p.save()
    p.translate(c)
    p.rotate(math.degrees(heading_rad))
    s = size
    span = s * max(0.35, math.cos(math.radians(bank_deg)))
    path = QPainterPath()
    path.moveTo(0, -s)
    path.lineTo(s * 0.12, -s * 0.2)
    path.lineTo(span, s * 0.1)
    path.lineTo(span, s * 0.25)
    path.lineTo(s * 0.12, s * 0.15)
    path.lineTo(s * 0.1, s * 0.65)
    path.lineTo(s * 0.4, s * 0.85)
    path.lineTo(-s * 0.4, s * 0.85)
    path.lineTo(-s * 0.1, s * 0.65)
    path.lineTo(-s * 0.12, s * 0.15)
    path.lineTo(-span, s * 0.25)
    path.lineTo(-span, s * 0.1)
    path.lineTo(-s * 0.12, -s * 0.2)
    path.closeSubpath()
    p.setBrush(QBrush(theme.with_alpha(color, 30)))
    p.setPen(_pen(color, 1.2, DASH))
    p.drawPath(path)
    p.restore()
    p.setBrush(Qt.BrushStyle.NoBrush)


def solid_aircraft(p: QPainter, c: QPointF, heading_rad: float, size: float, color: QColor) -> None:
    p.save()
    p.translate(c)
    p.rotate(math.degrees(heading_rad))
    poly = QPolygonF([QPointF(0, -size), QPointF(size * 0.7, size * 0.7), QPointF(0, size * 0.35),
                      QPointF(-size * 0.7, size * 0.7)])
    p.setBrush(QBrush(color))
    p.setPen(_pen(color, 1))
    p.drawPolygon(poly)
    p.restore()
    p.setBrush(Qt.BrushStyle.NoBrush)


def fit_label(p: QPainter, anchor: QPointF, text: str, bounds: QRectF, dx: float = 12, dy: float = 4) -> None:
    """Draw ``text`` beside ``anchor``: to the right if it fits inside ``bounds``, otherwise to the left."""
    fm = p.fontMetrics()
    w = fm.horizontalAdvance(text)
    x = anchor.x() + dx
    if x + w > bounds.right() - 2:
        x = anchor.x() - dx - w
    x = max(bounds.left() + 2, x)
    y = min(max(anchor.y() + dy, bounds.top() + fm.ascent() + 2), bounds.bottom() - 2)
    p.drawText(QPointF(x, y), text)


def catmull_rom(points: list[tuple[float, float]], samples: int = 8) -> list[tuple[float, float]]:
    if len(points) < 3:
        return list(points)
    pts = [points[0]] + list(points) + [points[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(samples):
            t = k / samples
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in (0, 1)))
    out.append(points[-1])
    return out


class ManeuverView(QWidget):
    def __init__(self, compact: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.compact = compact
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(360, 260 if compact else 420)
        self.res: Optional[PipelineResult] = None
        self.defn: Optional[ManeuverDef] = None
        self.lead_time = 0.5
        self.min_safe_speed = 280.0
        self.anim = 0.0
        self._aim_hist: deque = deque(maxlen=60)
        self._ref_hist: deque = deque(maxlen=30)
        self._plan_scale: Optional[float] = None
        self._pc = QPointF(0, 0)
        self._rel_scale: Optional[float] = None
        self._spd_hist: deque = deque(maxlen=120)
        self._last_seq = -1

    # ---- data ------------------------------------------------------------------------
    def set_result(self, res: Optional[PipelineResult], defn: Optional[ManeuverDef], lead_time: float,
                   min_safe_speed: float) -> None:
        if defn is not None and (self.defn is None or defn.id != self.defn.id):
            self._aim_hist.clear()
            self._ref_hist.clear()
        self.res, self.defn = res, defn
        self.lead_time, self.min_safe_speed = lead_time, min_safe_speed
        if res is not None and res.seq != self._last_seq:
            self._last_seq = res.seq
            self._collect(res)
        self.update()

    ANIM_PERIOD_S = 1.0 / 15.0   # decorative animation (dash flow) repaint rate; data updates repaint at once

    def tick(self, dt: float) -> None:
        self.anim = (self.anim + dt) % 1000.0
        self._anim_acc = getattr(self, "_anim_acc", 0.0) + dt
        if self._anim_acc >= self.ANIM_PERIOD_S and self.isVisible():
            self._anim_acc = 0.0
            self.update()

    def _collect(self, res: PipelineResult) -> None:
        tr = res.state.primary_track
        if tr is not None and tr.velocity_confidence > 0.25:
            vx, vy = tr.velocity
            spd = math.hypot(vx, vy)
            if spd > 0.015 * res.frame_size[0]:
                d = (vx / spd, vy / spd)
                ax, ay = res.state.aim_reference
                rx, ry = ax - tr.center[0], ay - tr.center[1]
                w = res.frame_size[0]
                self._aim_hist.append((res.timestamp, (rx * d[0] + ry * d[1]) / w, (-rx * d[1] + ry * d[0]) / w))
        truth = res.truth
        if truth is not None and truth.reference_path:
            if not self._ref_hist or truth.t - self._ref_hist[-1][0] >= 0.5:
                self._ref_hist.append((truth.t, [q.copy() for q in truth.reference_path]))
            if self._ref_hist and truth.t < self._ref_hist[0][0]:
                self._ref_hist.clear()

    # ---- layout ------------------------------------------------------------------------
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.BG)
        r = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        if self.defn is None:
            p.setPen(theme.TEXT_DIM)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "No maneuver selected")
            return
        header = QRectF(r.x(), r.y(), r.width(), 62)
        self._paint_header(p, header)
        if self.compact:
            body = QRectF(r.x(), header.bottom() + 4, r.width(), r.height() - header.height() - 54)
            self._paint_relative(p, body)
            self._paint_instruction(p, QRectF(r.x(), body.bottom() + 4, r.width(), 46))
            return
        footer_h = 118
        body = QRectF(r.x(), header.bottom() + 4, r.width(), r.height() - header.height() - footer_h - 8)
        split = body.width() * 0.56
        rel = QRectF(body.x(), body.y(), split - 3, body.height())
        plan = QRectF(body.x() + split + 3, body.y(), body.width() - split - 3, body.height())
        self._paint_relative(p, rel)
        self._paint_plan(p, plan)
        self._paint_footer(p, QRectF(r.x(), body.bottom() + 4, r.width(), footer_h))

    def _panel(self, p: QPainter, r: QRectF, title: str, title_color: QColor = theme.TEXT_DIM) -> QRectF:
        p.setPen(_pen(theme.FAINT))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)
        p.setFont(theme.mono(8))
        p.setPen(title_color)
        p.drawText(r.adjusted(6, 3, -6, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, title)
        return r.adjusted(6, 18, -6, -6)

    # ---- header -----------------------------------------------------------------------------
    def _paint_header(self, p: QPainter, r: QRectF) -> None:
        d = self.defn
        st = self.res.maneuver if self.res else None
        state = st.state.value if st else "READY"
        col = theme.STATE_COLORS.get(state, theme.MUTED)
        p.setPen(theme.PRIMARY)
        p.setFont(theme.mono(13, True))
        p.drawText(QRectF(r.x(), r.y(), r.width() * 0.5, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   d.name.upper())
        badge = QRectF(r.right() - 130, r.y() + 1, 130, 20)
        p.setPen(_pen(col, 1.2))
        p.setBrush(QBrush(theme.with_alpha(col, 35)))
        p.drawRect(badge)
        p.setFont(theme.mono(10, True))
        p.setPen(col)
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, state)
        if st:
            p.setFont(theme.mono(8))
            p.setPen(theme.TEXT_DIM)
            info = f"attempt {st.attempt}  ·  {st.reason}"
            if st.forced_start:
                info += "  ·  started manually"
            p.drawText(QRectF(r.x() + r.width() * 0.32, r.y(), r.width() * 0.68 - 140, 22),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(info, Qt.TextElideMode.ElideRight, int(r.width() * 0.68 - 150)))
        # phase timeline
        n = len(d.phases)
        y = r.y() + 28
        w = (r.width() - (n - 1) * 6) / n
        cur = st.phase_index if st else -1
        for i, ph in enumerate(d.phases):
            box = QRectF(r.x() + i * (w + 6), y, w, 28)
            done = st is not None and (i < cur or state == "COMPLETE")
            active = st is not None and i == cur and state not in ("READY", "COMPLETE")
            c = col if active else (theme.PRIMARY_DIM if done else theme.FAINT)
            p.setPen(_pen(c, 1.5 if active else 1))
            p.setBrush(QBrush(theme.with_alpha(c, 40 if active else (20 if done else 0))))
            p.drawRect(box)
            if active and st is not None:
                frac = min(1.0, max(0.0, st.progress * n - i))
                p.fillRect(QRectF(box.x(), box.bottom() - 3, box.width() * frac, 3), theme.with_alpha(c, 200))
            p.setPen(c if (active or done) else theme.TEXT_DIM)
            p.setFont(theme.mono(9, active))
            mark = "✓ " if done else ("▶ " if active else "")
            p.drawText(box.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       f"{mark}{i + 1} {ph.name.upper()}")
            if i < n - 1:
                p.setPen(_pen(theme.FAINT))
                mid = box.right() + 3
                p.drawLine(QPointF(mid - 2, box.center().y() - 4), QPointF(mid + 1, box.center().y()))
                p.drawLine(QPointF(mid + 1, box.center().y()), QPointF(mid - 2, box.center().y() + 4))

    def _paint_instruction(self, p: QPainter, r: QRectF) -> None:
        st = self.res.maneuver if self.res else None
        text = st.instruction if st else "Waiting for observations."
        col = theme.STATE_COLORS.get(st.state.value, theme.TEXT) if st else theme.TEXT_DIM
        p.setPen(_pen(theme.FAINT))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)
        p.setPen(col)
        p.setFont(theme.mono(10, True))
        p.drawText(r.adjusted(8, 2, -8, -2), Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, text)

    # ---- relative (screen space) view -----------------------------------------------------------
    def _guidance_point(self, res: PipelineResult, gtype: str):
        """Recommended aim point in frame pixels for target-relative guidance types.

        Returns (point or None, bank_deg, label, motion_ok).
        """
        tr = res.state.primary_track
        fw = res.frame_size[0]
        ax, ay = res.state.aim_reference
        if tr is None:
            return None, 0.0, "", False
        motion_ok = tr.velocity_confidence > 0.25 and math.hypot(*tr.velocity) > 0.015 * fw
        if gtype in ("lead_point", "lag_point"):
            if not motion_ok:
                return tr.center, 0.0, "GHOST: bring aim to target (motion too small for lead)", False
            vx, vy = tr.velocity
            sign = 1.0 if gtype == "lead_point" else -1.0
            dx, dy = vx * self.lead_time * sign, vy * self.lead_time * sign
            mag = math.hypot(dx, dy)
            cap = 0.22 * fw
            if mag > cap:
                dx, dy = dx * cap / mag, dy * cap / mag
            label = "GHOST: recommended aim (lead)" if sign > 0 else "GHOST: recommended aim (lag)"
            return (tr.center[0] + dx, tr.center[1] + dy), max(-60.0, min(60.0, vx / fw * 400)), label, True
        if gtype == "offset_away":
            ux, uy = ax - tr.center[0], ay - tr.center[1]
            n = math.hypot(ux, uy)
            if n < 2:
                ux, uy, n = 1.0, 0.0, 1.0
            ux, uy = ux / n, uy / n
            return (ax + (ux * 0.06 - uy * 0.05) * fw, ay + (uy * 0.06 + ux * 0.05) * fw), 0.0, \
                "GHOST: offset your nose off the target's line", motion_ok
        if gtype == "reversal" and motion_ok:
            side = 1 if tr.velocity[0] > 0 else -1
            return (ax + side * 0.14 * fw, ay), 55.0 * side, "GHOST: reverse toward the target as it crosses", True
        return None, 0.0, "", motion_ok

    def _paint_relative(self, p: QPainter, r: QRectF) -> None:
        inner = self._panel(p, r, "RELATIVE VIEW · screen space, zoomed on aim · solid = observed, dashed = recommended")
        res = self.res
        gtype = self.defn.screen_guidance.get("type", "none")
        if gtype == "energy":
            self._paint_energy_large(p, inner)
            return
        if res is None or res.frame_size[0] <= 0:
            p.setPen(theme.TEXT_DIM)
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, "No observations")
            return
        fw, fh = res.frame_size
        st = res.maneuver
        ax, ay = res.state.aim_reference
        tr = res.state.primary_track
        guiding = not (res.stale or st.state in (ManeuverState.UNCERTAIN, ManeuverState.READY, ManeuverState.COMPLETE))
        gpt, bank, glabel, motion_ok = self._guidance_point(res, gtype) if guiding else (None, 0.0, "", False)
        # Zoom so the aim reference, target and ghost all fit with margin (smoothed to avoid jumps).
        ext = 0.07 * fw
        for q in ([tr.center] if tr is not None else []) + ([gpt] if gpt is not None else []):
            ext = max(ext, 1.45 * math.hypot(q[0] - ax, q[1] - ay))
        ext = min(ext, 0.6 * fw)
        s_target = min(inner.width(), inner.height()) / 2.0 / ext
        self._rel_scale = s_target if self._rel_scale is None else self._rel_scale * 0.8 + s_target * 0.2
        s = self._rel_scale
        cx, cy = inner.center().x(), inner.center().y()

        def M(x, y):
            return QPointF(cx + (x - ax) * s, cy + (y - ay) * s)

        p.save()
        p.setClipRect(inner)
        # Instrument grid in frame-width units
        step = self._nice_step(ext / 4 / fw) * fw
        p.setPen(_pen(theme.GRID))
        k0 = int(inner.width() / 2 / (step * s)) + 1
        for k in range(-k0, k0 + 1):
            x = cx + k * step * s
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom()))
        k1 = int(inner.height() / 2 / (step * s)) + 1
        for k in range(-k1, k1 + 1):
            y = cy + k * step * s
            p.drawLine(QPointF(inner.left(), y), QPointF(inner.right(), y))
        p.setPen(_pen(theme.GRID_MAJOR))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(M(0, 0), M(fw, fh)))   # frame edges, when in view
        aim = M(ax, ay)
        p.setPen(_pen(theme.TEXT_DIM, 1))
        p.drawEllipse(aim, 7, 7)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.drawLine(aim + QPointF(dx * 10, dy * 10), aim + QPointF(dx * 18, dy * 18))
        p.setFont(theme.mono(7))
        p.drawText(aim + QPointF(-118, 26), "AIM REF (assumed)")

        if tr is not None:
            pts = [M(hx, hy) for (_t, hx, hy, _z) in tr.history[-45:]]
            for i, (a, b) in enumerate(zip(pts, pts[1:])):
                alpha = int(40 + 160 * i / max(1, len(pts) - 1))
                p.setPen(_pen(theme.with_alpha(theme.PRIMARY_DIM, alpha), 1.5))
                p.drawLine(a, b)
            c = M(*tr.center)
            half = max(8.0, tr.bbox[2] * s / 2 + 4)
            p.setPen(_pen(theme.PRIMARY, 1.5))
            p.drawRect(QRectF(c.x() - half, c.y() - half * 0.7, 2 * half, 1.4 * half))
            p.setFont(theme.mono(8))
            p.drawText(c + QPointF(-half, -half * 0.7 - 6), f"TRACK #{tr.track_id} ({tr.confidence:.2f})")
            if tr.velocity_confidence > 0.2:
                v = QPointF(tr.velocity[0], tr.velocity[1])
                n = math.hypot(v.x(), v.y())
                if n > 1e-6:
                    v = v * (min(60.0, max(18.0, n * s * 0.6)) / n)
                    p.setPen(_pen(theme.PRIMARY_DIM, 1.2))
                    p.drawLine(c, c + v)
                    arrow_head(p, c + v, v, 6)
                    p.setFont(theme.mono(7))
                    p.drawText(c + v + QPointF(-30, 14), "apparent motion")
        p.setFont(theme.mono(7))
        p.setPen(theme.TEXT_DIM)
        p.drawText(inner.adjusted(4, 2, -4, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                   f"grid {step / fw:.3g} frame-widths")
        if res.truth is not None:
            p.setPen(theme.SIM_BLUE)
            p.drawText(inner.adjusted(4, 2, -4, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                       "SIMULATION")
        self._paint_inset(p, QRectF(inner.right() - 156, inner.top() + 4, 152, 152 * fh / fw + 14), res, gpt, ext)

        if res.stale or st.state is ManeuverState.UNCERTAIN:
            self._banner(p, inner, "GUIDANCE SUSPENDED", st.instruction if not res.stale else "Observations are stale.",
                         theme.AMBER)
        elif st.state is ManeuverState.READY:
            self._banner(p, inner, "WAITING FOR PRECONDITIONS", "; ".join(self.defn.precondition_text), theme.MUTED)
        elif st.state is ManeuverState.COMPLETE:
            self._banner(p, inner, "MANEUVER COMPLETE", st.instruction, theme.PRIMARY_DIM)
        else:
            self._paint_guidance(p, res, gtype, inner, s, M, aim, gpt, bank, glabel, motion_ok)
        p.restore()

    def _paint_inset(self, p: QPainter, r: QRectF, res: PipelineResult, gpt, ext: float) -> None:
        """Whole-frame context map with the zoomed region outlined."""
        fw, fh = res.frame_size
        p.setPen(_pen(theme.FAINT))
        p.setBrush(QBrush(theme.with_alpha(theme.BG, 235)))
        p.drawRect(r)
        p.setFont(theme.mono(7))
        p.setPen(theme.TEXT_DIM)
        p.drawText(r.adjusted(3, 1, -3, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "full frame")
        f = QRectF(r.x() + 2, r.y() + 13, r.width() - 4, r.height() - 15)
        k = f.width() / fw

        def F(x, y):
            return QPointF(f.x() + x * k, f.y() + y * k)

        ax, ay = res.state.aim_reference
        p.setPen(_pen(theme.with_alpha(theme.MUTED, 160), 1, Qt.PenStyle.DotLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(F(ax - ext, ay - ext), F(ax + ext, ay + ext)).intersected(f))
        p.setPen(_pen(theme.TEXT_DIM))
        p.drawEllipse(F(ax, ay), 2.5, 2.5)
        for tr in res.state.tracks:
            col = theme.PRIMARY if tr.track_id == res.state.primary_track_id else theme.MUTED
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col))
            p.drawEllipse(F(*tr.center), 2.5, 2.5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if gpt is not None:
            p.setPen(_pen(theme.GHOST, 1, DASH))
            p.drawEllipse(F(*gpt), 3.5, 3.5)

    def _banner(self, p: QPainter, fr: QRectF, title: str, text: str, color: QColor) -> None:
        b = QRectF(fr.x() + fr.width() * 0.04, fr.y() + 10, fr.width() * 0.62, 48)
        p.setPen(_pen(color, 1))
        p.setBrush(QBrush(theme.with_alpha(theme.BG, 220)))
        p.drawRect(b)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(color)
        p.setFont(theme.mono(10, True))
        p.drawText(b.adjusted(8, 4, -8, -4), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, title)
        p.setFont(theme.mono(8))
        p.drawText(b.adjusted(8, 20, -8, -2), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                   p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(b.width() * 1.9)))

    def _paint_guidance(self, p: QPainter, res: PipelineResult, gtype: str, fr: QRectF, s: float, M, aim: QPointF,
                        gpt, bank: float, label: str, motion_ok: bool) -> None:
        st = res.maneuver
        fw = res.frame_size[0]
        adapting = st.state in (ManeuverState.ADAPTATION, ManeuverState.RECOVERY)
        gcol = theme.AMBER if adapting else theme.GHOST
        if gtype == "break_turn":
            for side in (-1, 1):
                end = aim + QPointF(side * fr.width() * 0.32, fr.height() * 0.05)
                ctrl = aim + QPointF(side * fr.width() * 0.05, -fr.height() * 0.35)
                path = QPainterPath(aim)
                path.quadTo(ctrl, end)
                p.setPen(_pen(theme.with_alpha(gcol, 150), 2, DASH))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                arrow_head(p, end, end - ctrl, 10)
                ghost_aircraft(p, end, side * math.pi / 2, 14, 70, gcol)
            p.setPen(gcol)
            p.setFont(theme.mono(8, True))
            p.drawText(QRectF(fr.x(), aim.y() + 40, fr.width(), 30), Qt.AlignmentFlag.AlignHCenter,
                       "ILLUSTRATIVE: hard turn TOWARD the threat (side not observable from forward view)")
            self._phase_markers_curve(p, st, aim, aim + QPointF(0, -fr.height() * 0.15),
                                      aim + QPointF(0, -fr.height() * 0.3), gcol)
            return
        if gpt is None:
            p.setPen(theme.TEXT_DIM)
            p.setFont(theme.mono(8))
            p.drawText(fr.adjusted(8, 8, -8, -20), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                       "No target-based trajectory: no tracked target with readable motion.")
            return
        target_pt = M(*gpt)
        mid = (aim + target_pt) / 2
        d = target_pt - aim
        dl = math.hypot(d.x(), d.y())
        ctrl = mid + QPointF(-d.y(), d.x()) * 0.18
        path = QPainterPath(aim)
        path.quadTo(ctrl, target_pt)
        pen = _pen(gcol, 2, DASH)
        pen.setDashOffset(-self.anim * 8)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if dl > 12:
            arrow_head(p, target_pt, target_pt - ctrl, 9)
        heading = math.atan2(d.x(), -d.y()) if dl > 3 else 0.0
        ghost_aircraft(p, target_pt, heading, 16, bank, gcol)
        p.setPen(_pen(theme.with_alpha(gcol, 120), 1, Qt.PenStyle.DotLine))
        p.drawEllipse(target_pt, 24, 24)
        p.setPen(gcol)
        p.setFont(theme.mono(8, True))
        fit_label(p, target_pt, label, fr, dx=28, dy=18)
        p.setFont(theme.mono(8))
        if dl > 30:
            nrm = QPointF(-d.y() / dl, d.x() / dl)
            p.drawText(mid + nrm * 16, f"Δ {dl / s / fw:.3f} fw")
        self._phase_markers_curve(p, st, aim, ctrl, target_pt, gcol, labels=dl > 140)
        if gtype in ("lead_point", "lag_point") and motion_ok:
            self._paint_lead_dial(p, QRectF(fr.x() + 6, fr.bottom() - 132, 160, 112), lead=(gtype == "lead_point"))

    def _phase_markers_curve(self, p, st, a: QPointF, c: QPointF, b: QPointF, col: QColor,
                             labels: bool = True) -> None:
        n = len(st.phases)
        for i, (_pid, name) in enumerate(st.phases):
            t = (i + 0.5) / n
            pt = a * (1 - t) ** 2 + c * (2 * t * (1 - t)) + b * (t * t)
            active = i == st.phase_index
            p.setPen(_pen(col if active else theme.MUTED, 1.2))
            p.setBrush(QBrush(theme.with_alpha(col, 160)) if active else Qt.BrushStyle.NoBrush)
            p.drawEllipse(pt, 4.5 if active else 3.5, 4.5 if active else 3.5)
            if labels or active:
                p.setFont(theme.mono(7, active))
                p.drawText(pt + QPointF(6, 12 if labels else -8), f"{i + 1} {name}")
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_lead_dial(self, p: QPainter, r: QRectF, lead: bool) -> None:
        p.setPen(_pen(theme.FAINT))
        p.setBrush(QBrush(theme.with_alpha(theme.BG, 230)))
        p.drawRect(r)
        p.setFont(theme.mono(7))
        p.setPen(theme.TEXT_DIM)
        p.drawText(r.adjusted(4, 2, -4, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                   "AIM vs TARGET (observed)")
        inner = r.adjusted(6, 16, -6, -14)
        c = inner.center()
        span = 0.08  # fw shown each side
        sx = inner.width() / 2 / span
        zone = QRectF(c.x() + (0.006 if lead else -0.06) * sx, inner.top() + 8, 0.054 * sx, inner.height() - 16)
        p.fillRect(zone, theme.with_alpha(theme.GHOST, 35))
        p.setPen(_pen(theme.with_alpha(theme.GHOST, 140), 1, DASH))
        p.drawRect(zone)
        p.setPen(_pen(theme.GRID_MAJOR))
        p.drawLine(QPointF(inner.left(), c.y()), QPointF(inner.right(), c.y()))
        p.drawLine(QPointF(c.x(), inner.top()), QPointF(c.x(), inner.bottom()))
        p.setPen(_pen(theme.PRIMARY_DIM, 1.2))
        p.drawRect(QRectF(c.x() - 4, c.y() - 3, 8, 6))
        p.drawLine(c + QPointF(8, 0), c + QPointF(26, 0))
        arrow_head(p, c + QPointF(26, 0), QPointF(1, 0), 5)
        now = self.res.timestamp if self.res else 0
        hist = [h for h in self._aim_hist if now - h[0] <= 4.0]
        for i, (_t, along, cross) in enumerate(hist):
            x = c.x() + max(-span, min(span, along)) * sx
            y = c.y() + max(-span, min(span, cross)) * sx * 0.6
            last = i == len(hist) - 1
            col = theme.PRIMARY if last else theme.with_alpha(theme.TEXT_DIM, int(60 + 150 * i / max(1, len(hist))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col))
            p.drawEllipse(QPointF(x, y), 3 if last else 1.8, 3 if last else 1.8)
        p.setPen(theme.TEXT_DIM)
        p.drawText(r.adjusted(4, 0, -4, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                   "behind" if lead else "")
        p.drawText(r.adjusted(4, 0, -4, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                   "ahead → zone" if lead else "zone ← behind")

    # ---- energy (large) for energy maneuvers ---------------------------------------------------
    def _paint_energy_large(self, p: QPainter, r: QRectF) -> None:
        res = self.res
        f = res.state.facts if res else {}
        spd, trend = f.get("airspeed"), f.get("airspeed_trend")
        st = res.maneuver if res else None
        if res is None or not usable(spd):
            self._banner(p, r, "AIRSPEED UNAVAILABLE",
                         "Energy guidance needs HUD airspeed. Calibrate the airspeed region (Live preview > Calibrate).",
                         theme.AMBER)
            return
        tape = QRectF(r.x() + 40, r.y() + 30, r.width() - 80, 46)
        vmax = max(800.0, spd.value + 150)
        X = lambda v: tape.x() + tape.width() * max(0.0, min(1.0, v / vmax))  # noqa: E731
        p.setPen(_pen(theme.FAINT))
        p.drawRect(tape)
        for v in range(0, int(vmax) + 1, 100):
            p.setPen(_pen(theme.GRID_MAJOR))
            p.drawLine(QPointF(X(v), tape.bottom()), QPointF(X(v), tape.bottom() + 6))
            p.setPen(theme.TEXT_DIM)
            p.setFont(theme.mono(7))
            p.drawText(QPointF(X(v) - 10, tape.bottom() + 16), f"{v}")
        lo = self.min_safe_speed
        p.fillRect(QRectF(tape.x(), tape.y(), X(lo) - tape.x(), tape.height()), theme.with_alpha(theme.AMBER, 40))
        p.setPen(_pen(theme.AMBER, 1.5))
        p.drawLine(QPointF(X(lo), tape.top() - 6), QPointF(X(lo), tape.bottom()))
        p.setFont(theme.mono(7))
        p.drawText(QPointF(X(lo) + 3, tape.top() - 6), f"safe min {lo:.0f}")
        # Recommended band (ghost): sustained turn -> hold current speed; recovery -> above min + 60.
        if self.defn.id == "energy_recovery":
            band = (lo + 60, vmax)
            band_text = "RECOMMENDED: rebuild speed into this band"
        else:
            band = (spd.value - 15, spd.value + 15)
            band_text = "RECOMMENDED: hold speed steady in the turn"
        if st and st.state not in (ManeuverState.UNCERTAIN, ManeuverState.READY):
            br = QRectF(X(band[0]), tape.y() + 4, X(band[1]) - X(band[0]), tape.height() - 8)
            p.fillRect(br, theme.with_alpha(theme.GHOST, 30))
            p.setPen(_pen(theme.GHOST, 1, DASH))
            p.drawRect(br)
            p.setPen(theme.GHOST)
            p.drawText(QPointF(br.x(), tape.top() - 18), band_text)
        x = X(spd.value)
        p.setPen(_pen(theme.PRIMARY, 2.5))
        p.drawLine(QPointF(x, tape.top() - 2), QPointF(x, tape.bottom() + 2))
        p.setFont(theme.mono(16, True))
        p.setPen(theme.PRIMARY)
        p.drawText(QRectF(r.x(), tape.bottom() + 24, r.width(), 30), Qt.AlignmentFlag.AlignHCenter,
                   f"{spd.value:.0f} km/h  ({spd.provenance.value}, conf {spd.confidence:.2f})")
        if usable(trend):
            col = theme.AMBER if trend.value < -3 else theme.PRIMARY
            p.setPen(col)
            p.setFont(theme.mono(12, True))
            arrow = "▼" if trend.value < -1 else ("▲" if trend.value > 1 else "■")
            p.drawText(QRectF(r.x(), tape.bottom() + 56, r.width(), 24), Qt.AlignmentFlag.AlignHCenter,
                       f"{arrow} {trend.value:+.1f} km/h per s  (inferred)")
            # Observed speed history vs recommended band
            hist = [h for h in self._speed_history(res)]
            if len(hist) >= 2:
                g = QRectF(r.x() + 40, tape.bottom() + 90, r.width() - 80, max(40.0, r.bottom() - tape.bottom() - 100))
                p.setPen(_pen(theme.FAINT))
                p.drawRect(g)
                t0, t1 = hist[0][0], hist[-1][0]
                vals = [v for _t, v in hist]
                vlo, vhi = min(vals + [lo]) - 20, max(vals + [band[0]]) + 20

                def G(t, v):
                    return QPointF(g.x() + (t - t0) / max(1e-6, t1 - t0) * g.width(),
                                   g.bottom() - (v - vlo) / max(1e-6, vhi - vlo) * g.height())

                p.setPen(_pen(theme.AMBER, 1, DASH))
                p.drawLine(G(t0, lo), G(t1, lo))
                p.setPen(_pen(theme.PRIMARY, 1.5))
                p.drawPolyline(QPolygonF([G(t, v) for t, v in hist]))
                p.setPen(theme.TEXT_DIM)
                p.setFont(theme.mono(7))
                p.drawText(g.adjusted(4, 2, -4, -2), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                           "observed airspeed, last readings (solid) vs safe minimum (dashed)")
        else:
            p.setPen(theme.AMBER)
            p.setFont(theme.mono(9))
            p.drawText(QRectF(r.x(), tape.bottom() + 56, r.width(), 24), Qt.AlignmentFlag.AlignHCenter,
                       "speed trend not yet available (needs a few readings)")

    def _speed_history(self, res: PipelineResult) -> list[tuple[float, float]]:
        spd = res.state.facts.get("airspeed")
        if usable(spd):
            if not self._spd_hist or spd.timestamp > self._spd_hist[-1][0]:
                self._spd_hist.append((spd.timestamp, float(spd.value)))
            if self._spd_hist and spd.timestamp < self._spd_hist[0][0]:
                self._spd_hist.clear()
        return [h for h in self._spd_hist if res.timestamp - h[0] <= 20.0]

    # ---- plan view --------------------------------------------------------------------------------
    def _paint_plan(self, p: QPainter, r: QRectF) -> None:
        truth = self.res.truth if self.res else None
        side = self.defn.schematic.get("view") == "side"
        if truth is not None:
            title = "PLAN VIEW · " + ("SIDE" if side else "TOP-DOWN, heading up") + " · SIMULATOR GROUND TRUTH"
            inner = self._panel(p, r, title, theme.SIM_BLUE)
            if side:
                self._paint_side_sim(p, inner, truth)
            else:
                self._paint_topdown_sim(p, inner, truth)
        else:
            inner = self._panel(p, r, "PLAN VIEW · SCHEMATIC", theme.AMBER)
            self._paint_schematic(p, inner)

    def _plan_points(self, truth, pts) -> list[QPointF]:
        return [self._tf(truth, q) for q in pts]

    def _tf(self, truth, q) -> QPointF:
        own = truth.own
        h = math.atan2(own.v[0], own.v[1])
        rel = np.asarray(q) - own.p
        right = rel[0] * math.cos(h) - rel[1] * math.sin(h)
        fwd = rel[0] * math.sin(h) + rel[1] * math.cos(h)
        return QPointF(self._pc.x() + right * self._plan_scale, self._pc.y() - fwd * self._plan_scale)

    def _paint_topdown_sim(self, p: QPainter, r: QRectF, truth) -> None:
        own = truth.own
        allp = list(truth.own_trail) + list(truth.reference_path) + list(truth.target_trail)
        if truth.target is not None:
            allp.append(truth.target.p)
        ext = max([float(np.linalg.norm((q - own.p)[:2])) for q in allp] + [400.0])
        ext = min(ext, 4000.0)
        scale = min(r.width(), r.height()) * 0.46 / ext
        self._plan_scale = scale if self._plan_scale is None else self._plan_scale * 0.85 + scale * 0.15
        self._pc = QPointF(r.center().x(), r.y() + r.height() * 0.6)
        p.save()
        p.setClipRect(r)
        step = self._nice_step(ext / 2.5)
        p.setFont(theme.mono(7))
        for k in range(1, 6):
            rad = k * step * self._plan_scale
            p.setPen(_pen(theme.GRID))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self._pc, rad, rad)
            p.setPen(theme.FAINT)
            p.drawText(self._pc + QPointF(3, -rad - 2), f"{k * step:.0f} m")
        p.setPen(_pen(theme.GRID))
        p.drawLine(QPointF(self._pc.x(), r.top()), QPointF(self._pc.x(), r.bottom()))
        p.drawLine(QPointF(r.left(), self._pc.y()), QPointF(r.right(), self._pc.y()))
        # Observed (simulated) trails
        if len(truth.own_trail) > 1:
            p.setPen(_pen(theme.PRIMARY_DIM, 1.5))
            p.drawPolyline(QPolygonF(self._plan_points(truth, truth.own_trail) + [self._pc]))
        if len(truth.target_trail) > 1:
            p.setPen(_pen(theme.TEXT_DIM, 1.2, Qt.PenStyle.DotLine))
            pts = self._plan_points(truth, truth.target_trail)
            p.drawPolyline(QPolygonF(pts))
        if truth.reference_target_path:
            p.setPen(_pen(theme.with_alpha(theme.TEXT_DIM, 120), 1, DASH))
            p.drawPolyline(QPolygonF(self._plan_points(truth, truth.reference_target_path)))
        # Observed vs earlier recommendation
        dev_text = ""
        old = next((h for h in self._ref_hist if truth.t - h[0] >= 2.0), None)
        if old is not None:
            for h in self._ref_hist:
                if truth.t - h[0] >= 2.0:
                    old = h
            age = truth.t - old[0]
            idx = int(round(age / 0.2))
            if idx < len(old[1]):
                p.setPen(_pen(theme.with_alpha(theme.GHOST, 70), 1, DASH))
                p.drawPolyline(QPolygonF(self._plan_points(truth, old[1])))
                dev = float(np.linalg.norm(old[1][idx] - own.p))
                dev_text = f"observed vs recommendation from {age:.1f}s ago: {dev:.0f} m apart"
        st = self.res.maneuver
        if truth.reference_path and st.state not in (ManeuverState.UNCERTAIN, ManeuverState.READY):
            ref = self._plan_points(truth, truth.reference_path)
            col = theme.AMBER if st.state in (ManeuverState.ADAPTATION, ManeuverState.RECOVERY) else theme.GHOST
            pen = _pen(col, 2, DASH)
            pen.setDashOffset(-self.anim * 8)
            p.setPen(pen)
            p.drawPolyline(QPolygonF(ref))
            if len(ref) >= 2:
                arrow_head(p, ref[-1], ref[-1] - ref[-2], 9)
                hd = math.atan2(ref[-1].x() - ref[-2].x(), -(ref[-1].y() - ref[-2].y()))
                ghost_aircraft(p, ref[-1], hd, 12, 0, col)
                p.setFont(theme.mono(7, True))
                p.setPen(col)
                fit_label(p, ref[-1], "GHOST: recommended (+6 s)", r, dx=14)
                for k in (10, 20):
                    if k < len(ref):
                        p.setPen(_pen(col, 1))
                        p.drawEllipse(ref[k], 3, 3)
                        p.setFont(theme.mono(7))
                        p.drawText(ref[k] + QPointF(5, 3), f"+{k * 0.2:.0f}s")
        solid_aircraft(p, self._pc, 0.0, 8, theme.PRIMARY)
        p.setFont(theme.mono(7))
        p.setPen(theme.PRIMARY)
        p.drawText(self._pc + QPointF(10, 14), f"YOU {own.speed * 3.6:.0f} km/h")
        if truth.target is not None:
            tp = self._tf(truth, truth.target.p)
            th = math.atan2(truth.target.v[0], truth.target.v[1]) - math.atan2(own.v[0], own.v[1])
            solid_aircraft(p, tp, th, 7, theme.TEXT)
            p.setPen(theme.TEXT)
            fit_label(p, tp, f"TARGET (sim) {truth.range_m:.0f} m", r, dx=10, dy=-6)
        p.restore()
        p.setFont(theme.mono(7))
        p.setPen(theme.SIM_BLUE)
        p.drawText(r.adjusted(2, 0, -2, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                   dev_text or "Recommended path = this maneuver's reference controller, simulated 6 s ahead")

    def _paint_side_sim(self, p: QPainter, r: QRectF, truth) -> None:
        own = truth.own
        h = math.atan2(own.v[0], own.v[1])
        fwd = np.array([math.sin(h), math.cos(h), 0.0])

        pts_all = list(truth.own_trail) + list(truth.reference_path) + [own.p]
        if truth.target is not None:
            pts_all += list(truth.target_trail) + [truth.target.p]
        xs = [float((q - own.p) @ fwd) for q in pts_all]
        zs = [float(q[2]) for q in pts_all]
        x0, x1 = min(xs) - 100, max(xs) + 100
        z0, z1 = max(0.0, min(zs) - 150), max(zs) + 150
        sc = min(r.width() / (x1 - x0), r.height() / (z1 - z0))

        def S(q):
            return QPointF(r.x() + (float((q - own.p) @ fwd) - x0) * sc, r.bottom() - (float(q[2]) - z0) * sc)

        p.save()
        p.setClipRect(r)
        step = self._nice_step((z1 - z0) / 4)
        p.setFont(theme.mono(7))
        z = math.ceil(z0 / step) * step
        while z < z1:
            y = r.bottom() - (z - z0) * sc
            p.setPen(_pen(theme.GRID))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(theme.FAINT)
            p.drawText(QPointF(r.left() + 2, y - 2), f"{z:.0f} m")
            z += step
        if len(truth.own_trail) > 1:
            p.setPen(_pen(theme.PRIMARY_DIM, 1.5))
            p.drawPolyline(QPolygonF([S(q) for q in truth.own_trail] + [S(own.p)]))
        if truth.target is not None and len(truth.target_trail) > 1:
            p.setPen(_pen(theme.TEXT_DIM, 1.2, Qt.PenStyle.DotLine))
            p.drawPolyline(QPolygonF([S(q) for q in truth.target_trail]))
        st = self.res.maneuver
        if truth.reference_path and st.state not in (ManeuverState.UNCERTAIN, ManeuverState.READY):
            ref = [S(q) for q in truth.reference_path]
            col = theme.AMBER if st.state in (ManeuverState.ADAPTATION, ManeuverState.RECOVERY) else theme.GHOST
            pen = _pen(col, 2, DASH)
            pen.setDashOffset(-self.anim * 8)
            p.setPen(pen)
            p.drawPolyline(QPolygonF(ref))
            if len(ref) >= 2:
                arrow_head(p, ref[-1], ref[-1] - ref[-2], 9)
                p.setPen(col)
                p.setFont(theme.mono(7, True))
                fit_label(p, ref[-1], "GHOST: recommended (+6 s)", r, dx=8, dy=-6)
        c = S(own.p)
        solid_aircraft(p, c, math.atan2(float(own.v @ fwd), float(own.v[2])), 8, theme.PRIMARY)
        p.setPen(theme.PRIMARY)
        fit_label(p, c, f"YOU {own.p[2]:.0f} m  {own.speed * 3.6:.0f} km/h", r, dx=10, dy=14)
        if truth.target is not None:
            tp = S(truth.target.p)
            p.setPen(_pen(theme.TEXT, 1.2))
            p.drawEllipse(tp, 4, 4)
            fit_label(p, tp, f"TARGET (sim) {truth.target.p[2]:.0f} m", r, dx=8, dy=-6)
        p.restore()
        p.setPen(theme.SIM_BLUE)
        p.setFont(theme.mono(7))
        p.drawText(r.adjusted(2, 0, -2, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                   "side view along your heading")

    def _paint_schematic(self, p: QPainter, r: QRectF) -> None:
        sch = self.defn.schematic
        st = self.res.maneuver if self.res else None
        box = r.adjusted(10, 22, -10, -30)
        side = min(box.width(), box.height())
        b = QRectF(box.center().x() - side / 2, box.center().y() - side / 2, side, side)

        def B(x, y):
            return QPointF(b.x() + x / 100.0 * b.width(), b.bottom() - y / 100.0 * b.height())

        p.setPen(_pen(theme.GRID))
        for i in range(1, 10):
            p.drawLine(QPointF(b.x() + b.width() * i / 10, b.top()), QPointF(b.x() + b.width() * i / 10, b.bottom()))
            p.drawLine(QPointF(b.left(), b.y() + b.height() * i / 10), QPointF(b.right(), b.y() + b.height() * i / 10))
        tgt = sch.get("target") or []
        if len(tgt) >= 2:
            sm = catmull_rom([(x, y) for x, y in tgt])
            p.setPen(_pen(theme.TEXT_DIM, 1.2, Qt.PenStyle.DotLine))
            p.drawPolyline(QPolygonF([B(x, y) for x, y in sm]))
            a, z = B(*sm[-2]), B(*sm[-1])
            arrow_head(p, z, z - a, 7)
            p.setFont(theme.mono(7))
            p.setPen(theme.TEXT_DIM)
            p.drawText(B(*tgt[0]) + QPointF(4, -4), "target")
        own = sch.get("own") or []
        phase_ids = [pid for pid, _ in st.phases] if st else [ph.id for ph in self.defn.phases]
        cur_idx = st.phase_index if st else -1
        state = st.state if st else ManeuverState.READY
        for i in range(len(own) - 1):
            pid = own[i + 1][2]
            k = phase_ids.index(pid) if pid in phase_ids else 0
            seg = catmull_rom([(q[0], q[1]) for q in own[max(0, i - 1):i + 3]])
            a, z = (own[i][0], own[i][1]), (own[i + 1][0], own[i + 1][1])
            pts = [q for q in seg if self._between(q, a, z)] or [a, z]
            pts = [a] + pts + [z]
            if state is ManeuverState.COMPLETE or k < cur_idx:
                pen = _pen(theme.PRIMARY_DIM, 1.8)
            elif k == cur_idx and state not in (ManeuverState.READY,):
                c = theme.AMBER if state in (ManeuverState.ADAPTATION, ManeuverState.RECOVERY, ManeuverState.UNCERTAIN) \
                    else theme.GHOST
                pen = _pen(c, 2.6, DASH)
                pen.setDashOffset(-self.anim * 8)
            else:
                pen = _pen(theme.MUTED, 1.4, DASH)
            p.setPen(pen)
            p.drawPolyline(QPolygonF([B(x, y) for x, y in pts]))
        if len(own) >= 2:
            a, z = B(own[-2][0], own[-2][1]), B(own[-1][0], own[-1][1])
            p.setPen(_pen(theme.GHOST, 1.5))
            arrow_head(p, z, z - a, 8)
        seen = set()
        for x, y, pid in own:
            if pid in seen or pid not in phase_ids:
                continue
            seen.add(pid)
            k = phase_ids.index(pid)
            pt = B(x, y)
            active = k == cur_idx
            p.setPen(_pen(theme.GHOST if active else theme.MUTED, 1.2))
            p.setBrush(QBrush(theme.with_alpha(theme.GHOST, 150)) if active else Qt.BrushStyle.NoBrush)
            p.drawEllipse(pt, 5, 5)
            p.setFont(theme.mono(8, active))
            p.drawText(pt + QPointF(8, 4), f"{k + 1} {self.defn.phases[k].name}")
        # Illustrative ghost moving along the current phase's segment (clearly not live).
        if st and state not in (ManeuverState.READY, ManeuverState.COMPLETE):
            seg = [q for q in own if q[2] == phase_ids[cur_idx]]
            prev = [q for q in own if phase_ids.index(q[2]) < cur_idx] if seg else []
            pts = ([prev[-1]] if prev else []) + seg
            if len(pts) >= 2:
                sm = catmull_rom([(q[0], q[1]) for q in pts])
                f = (self.anim / 3.0) % 1.0
                i = min(len(sm) - 2, int(f * (len(sm) - 1)))
                a, z = B(*sm[i]), B(*sm[i + 1])
                hd = math.atan2(z.x() - a.x(), -(z.y() - a.y()))
                ghost_aircraft(p, a, hd, 11, 0, theme.GHOST)
        p.setFont(theme.mono(7))
        p.setPen(theme.TEXT_DIM)
        for x, y, text in sch.get("labels", []):
            p.drawText(B(x, y), text)
        p.setPen(theme.AMBER)
        p.setFont(theme.mono(8, True))
        note = "ILLUSTRATIVE DIAGRAM — schematic, not derived from live data"
        if self.res is not None and self.res.source_kind.value == "live":
            note += " (screen capture has no world positions)"
        p.drawText(r.adjusted(2, 0, -2, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter
                   | Qt.TextFlag.TextWordWrap, note)

    @staticmethod
    def _between(q, a, z) -> bool:
        ax, ay = a
        zx, zy = z
        t = ((q[0] - ax) * (zx - ax) + (q[1] - ay) * (zy - ay)) / max(1e-9, (zx - ax) ** 2 + (zy - ay) ** 2)
        return 0.0 < t < 1.0

    @staticmethod
    def _nice_step(x: float) -> float:
        if x <= 0:
            return 100.0
        e = 10 ** math.floor(math.log10(x))
        for m in (1, 2, 5, 10):
            if x <= m * e:
                return m * e
        return 10 * e

    # ---- footer -----------------------------------------------------------------------------------
    def _paint_footer(self, p: QPainter, r: QRectF) -> None:
        w = r.width()
        e = QRectF(r.x(), r.y(), w * 0.34 - 4, r.height())
        c = QRectF(e.right() + 6, r.y(), w * 0.24 - 4, r.height())
        k = QRectF(c.right() + 6, r.y(), r.right() - c.right() - 6, r.height())
        self._paint_energy_small(p, self._panel(p, e, "ENERGY (HUD-derived)"))
        self._paint_confidence(p, self._panel(p, c, "CONFIDENCE"))
        self._paint_conditions(p, self._panel(p, k, "CHECKPOINT · waiting for"))

    def _paint_energy_small(self, p: QPainter, r: QRectF) -> None:
        f = self.res.state.facts if self.res else {}
        rows = []
        for key, label, fmt in (("airspeed", "SPD", "{:.0f} km/h"), ("airspeed_trend", " Δ", "{:+.1f} km/h/s"),
                                ("altitude", "ALT", "{:.0f} m"), ("altitude_trend", " Δ", "{:+.1f} m/s"),
                                ("energy_trend", "E Δ", "{:+.1f} m/s")):
            v = f.get(key)
            if usable(v):
                warn = (key == "airspeed" and v.value < self.min_safe_speed) or (key == "airspeed_trend" and v.value < -5)
                rows.append((label, fmt.format(v.value), v, theme.AMBER if warn else theme.PRIMARY))
            else:
                rows.append((label, "unavailable", v, theme.FAINT))
        p.setFont(theme.mono(8))
        lh = r.height() / len(rows)
        for i, (label, text, v, col) in enumerate(rows):
            y = r.y() + i * lh
            p.setPen(theme.TEXT_DIM)
            p.drawText(QRectF(r.x(), y, 40, lh), Qt.AlignmentFlag.AlignVCenter, label)
            p.setPen(col)
            p.drawText(QRectF(r.x() + 40, y, r.width() * 0.5, lh), Qt.AlignmentFlag.AlignVCenter, text)
            if v is not None and v.available:
                p.setPen(theme.TEXT_DIM)
                p.drawText(QRectF(r.x(), y, r.width(), lh), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                           f"{v.provenance.value[:4]} {v.confidence:.2f}")

    def _paint_confidence(self, p: QPainter, r: QRectF) -> None:
        if self.res is None:
            return
        cr = self.res.confidence
        rows = [("tracking", cr.tracking), ("telemetry", cr.telemetry), ("overall", cr.overall)]
        lh = (r.height() - 16) / 3
        p.setFont(theme.mono(8))
        for i, (name, v) in enumerate(rows):
            y = r.y() + i * lh
            p.setPen(theme.TEXT_DIM)
            p.drawText(QRectF(r.x(), y, 70, lh), Qt.AlignmentFlag.AlignVCenter, name)
            bar = QRectF(r.x() + 72, y + lh * 0.3, r.width() - 110, lh * 0.4)
            p.setPen(_pen(theme.FAINT))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(bar)
            col = theme.PRIMARY if v >= 0.6 else (theme.AMBER if v >= 0.3 else theme.RED if v > 0 else theme.FAINT)
            p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * max(0.0, min(1.0, v)), bar.height()), col)
            p.setPen(col)
            p.drawText(QRectF(bar.right() + 4, y, 40, lh), Qt.AlignmentFlag.AlignVCenter, f"{v:.2f}")
        p.setPen(theme.AMBER if cr.missing else theme.TEXT_DIM)
        p.setFont(theme.mono(7))
        miss = ", ".join(cr.missing[:4]) if cr.missing else "none"
        p.drawText(QRectF(r.x(), r.bottom() - 16, r.width(), 16), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(f"missing: {miss}", Qt.TextElideMode.ElideRight, int(r.width())))

    def _paint_conditions(self, p: QPainter, r: QRectF) -> None:
        st = self.res.maneuver if self.res else None
        p.setFont(theme.mono(8))
        if st is None:
            return
        lines: list[tuple[str, QColor]] = []
        if st.state is ManeuverState.UNCERTAIN:
            lines.append(("Guidance suspended -- missing observations:", theme.AMBER))
            for m in st.missing:
                lines.append((f"  ? {m}", theme.AMBER))
        else:
            if st.checkpoint and st.state not in (ManeuverState.READY, ManeuverState.COMPLETE):
                lines.append((f"Checkpoint: {st.checkpoint}", theme.TEXT))
            for c in st.conditions[:4]:
                mark, col = ("✓", theme.PRIMARY) if c.result is True else (("✗", theme.TEXT_DIM) if c.result is False
                                                                            else ("?", theme.AMBER))
                lines.append((f"  {mark} {c.text}  (now {c.observed})", col))
            if not st.conditions and st.state is ManeuverState.READY:
                lines.append(("Preconditions: " + "; ".join(self.defn.precondition_text), theme.TEXT_DIM))
        lh = 15
        for i, (text, col) in enumerate(lines[: int(r.height() // lh)]):
            p.setPen(col)
            p.drawText(QRectF(r.x(), r.y() + i * lh, r.width(), lh), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(r.width())))
