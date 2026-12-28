"""Desktop coaching overlay drawn over the game.

What it is: a separate, frameless, translucent, click-through, always-on-top
*desktop window* positioned over the captured monitor/game window. Nothing is
injected into, hooked into or read from the game process. It is visible over
games running in windowed or borderless-windowed mode (exclusive fullscreen
draws over all other windows).

What it shows: coaching only -- maneuver, phase, current instruction, the top
caution/warning, energy and confidence -- in a compact panel docked at a
configurable edge of the game area. It deliberately does NOT draw aim or lead
markers registered onto aircraft in the live game: that would act as an aiming
aid in multiplayer. Target-relative visualisations stay in the main window.

The overlay excludes itself from screen capture (WDA_EXCLUDEFROMCAPTURE,
Windows 10 2004+) so KAGE never analyses its own drawings; as a fallback its
rectangle is also masked from the detector.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from typing import Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QBrush, QFontMetrics, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from app.capture.frame_pipeline import PipelineResult
from app.capture.screen_capture import find_window, list_monitors, window_client_rect
from app.storage.settings import OverlaySettings
from app.tactics.confidence import usable
from app.tactics.maneuver_engine import ManeuverState
from app.ui import theme

log = logging.getLogger(__name__)

WDA_EXCLUDEFROMCAPTURE = 0x11
ANCHORS = ["top-left", "top-center", "top-right", "center-left", "center-right", "bottom-left", "bottom-center",
           "bottom-right"]


def exclude_from_capture(win_id: int) -> bool:
    """Ask Windows to leave this window out of screen captures (our own capture included)."""
    if sys.platform != "win32":
        return False
    try:
        ok = bool(ctypes.windll.user32.SetWindowDisplayAffinity(ctypes.c_void_p(win_id), WDA_EXCLUDEFROMCAPTURE))
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        log.warning("SetWindowDisplayAffinity failed; overlay area will be masked from detection instead")
    return ok


class CoachingOverlay(QWidget):
    BASE_WIDTH = 440

    def __init__(self, cfg: OverlaySettings) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("KAGE LIVE overlay")
        self.cfg = cfg
        self.res: Optional[PipelineResult] = None
        self.capture_excluded = False
        self.area = QRect()                 # logical (Qt) coordinates of the game area
        self._area_physical = (0, 0, 1, 1)  # same area in physical pixels (capture coordinates)
        self._content_h = 160

    # ---- placement -------------------------------------------------------------------
    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.capture_excluded = exclude_from_capture(int(self.winId()))

    def update_area(self, capture_mode: str, monitor_index: int, window_title: str) -> None:
        """Find the game area (monitor or window client rect) and re-dock the panel."""
        screens = QGuiApplication.screens()
        primary = QGuiApplication.primaryScreen()
        dpr = primary.devicePixelRatio() if primary else 1.0
        phys = None
        if capture_mode == "window":
            info = find_window(window_title)
            if info is not None:
                try:
                    phys = window_client_rect(info.hwnd)
                except Exception:  # noqa: BLE001 - minimised / gone: keep the last area
                    phys = None
        if phys is None:
            mons = list_monitors()
            if 0 < monitor_index < len(mons):
                m = mons[monitor_index]
                phys = (m["left"], m["top"], m["width"], m["height"])
        if phys is None:
            geo = primary.geometry() if primary else QRect(0, 0, 1280, 720)
            self.area = geo
            self._area_physical = (geo.x(), geo.y(), int(geo.width() * dpr), int(geo.height() * dpr))
        else:
            x, y, w, h = phys
            # Pick the screen containing the area's centre for the DPI conversion.
            for s in screens:
                g, r = s.geometry(), s.devicePixelRatio()
                if g.x() * r <= x + w / 2 < (g.x() + g.width()) * r and g.y() * r <= y + h / 2 < (g.y() + g.height()) * r:
                    dpr = r
                    break
            self.area = QRect(int(x / dpr), int(y / dpr), int(w / dpr), int(h / dpr))
            self._area_physical = phys
        self._place()

    def _place(self) -> None:
        s = self.cfg.scale
        w = int(self.BASE_WIDTH * s)
        h = int(self._content_h)
        a = self.area if not self.area.isNull() else QRect(0, 0, 1280, 720)
        mx, my = int(self.cfg.margin_x * s), int(self.cfg.margin_y * s)
        anchor = self.cfg.anchor if self.cfg.anchor in ANCHORS else "top-center"
        vert, horiz = anchor.split("-")
        x = {"left": a.left() + mx, "center": a.center().x() - w // 2, "right": a.right() - w - mx}[horiz]
        y = {"top": a.top() + my, "center": a.center().y() - h // 2, "bottom": a.bottom() - h - my}[vert]
        if (x, y, w, h) != (self.x(), self.y(), self.width(), self.height()):
            self.setGeometry(x, y, w, h)

    def exclusion_rect(self) -> Optional[tuple[float, float, float, float]]:
        """Panel rectangle normalised to the capture area (detector mask fallback)."""
        if not self.isVisible() or self.area.isNull() or self.area.width() <= 0:
            return None
        a = self.area
        x = (self.x() - a.x()) / a.width()
        y = (self.y() - a.y()) / a.height()
        w, h = self.width() / a.width(), self.height() / a.height()
        if x >= 1 or y >= 1 or x + w <= 0 or y + h <= 0:
            return None
        x0, y0 = max(0.0, x), max(0.0, y)
        return (x0, y0, min(1.0, x + w) - x0, min(1.0, y + h) - y0)

    # ---- content -----------------------------------------------------------------------
    def set_result(self, res: Optional[PipelineResult]) -> None:
        self.res = res
        self.update()

    def _lines(self) -> list[tuple[str, object, int, bool]]:
        """(text, colour, point size, bold) rows for the panel body."""
        s = self.cfg.scale
        res = self.res
        if res is None:
            return [("Observation not running.", theme.TEXT_DIM, int(10 * s), False)]
        st = res.maneuver
        rows: list[tuple[str, object, int, bool]] = []
        col = theme.STATE_COLORS.get(st.state.value, theme.TEXT)
        if res.stale:
            rows.append(("Observations stale — guidance suspended.", theme.AMBER, int(12 * s), True))
        else:
            rows.append((st.instruction, col, int(12 * s), True))
        recs = res.recommendations
        if recs:
            r = recs[0]
            if r.rule_id != "range_unknown" and r.action != st.instruction:
                rows.append(("● " + r.action, theme.SEVERITY_COLORS[r.severity.value], int(10 * s), False))
        f = res.state.facts
        parts = []
        spd, trd, alt = f.get("airspeed"), f.get("airspeed_trend"), f.get("altitude")
        if usable(spd):
            t = f" {trd.value:+.0f}/s" if usable(trd) else ""
            parts.append(f"SPD {spd.value:.0f}{t}")
        else:
            parts.append("SPD --")
        parts.append(f"ALT {alt.value:.0f}" if usable(alt) else "ALT --")
        parts.append(f"CONF {res.confidence.overall:.2f}")
        if res.source_kind.value != "live":
            parts.append(res.source_kind.value.upper())
        rows.append(("   ".join(parts), theme.TEXT_DIM, int(9 * s), False))
        return rows

    def paintEvent(self, _e) -> None:
        s = self.cfg.scale
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W = self.width()
        pad = 10 * s
        res = self.res
        # Measure content height first so the window can resize to fit.
        rows = self._lines()
        y = pad + 22 * s + (30 * s if res is not None else 0)
        layout = []
        for text, col, size, bold in rows:
            font = theme.mono(max(6, size), bold)
            fm = QFontMetrics(font)
            br = fm.boundingRect(QRect(0, 0, int(W - 2 * pad), 2000), int(Qt.TextFlag.TextWordWrap), text)
            layout.append((text, col, font, QRectF(pad, y, W - 2 * pad, br.height())))
            y += br.height() + 4 * s
        need = int(y + pad - 4 * s)
        if abs(need - self._content_h) > 2:
            self._content_h = need
            self._place()
        alpha = int(255 * self.cfg.opacity)
        bg = theme.with_alpha(theme.BG, int(alpha * 0.82))
        state = res.maneuver.state.value if res else "READY"
        col = theme.STATE_COLORS.get(state, theme.MUTED)
        if res is not None and res.recommendations and res.recommendations[0].severity.value == "warning":
            col = theme.RED
        p.setPen(QPen(theme.with_alpha(col, alpha), 1.2))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(QRectF(0.5, 0.5, W - 1, self.height() - 1), 4, 4)
        # Header: maneuver + state badge
        p.setFont(theme.mono(int(10 * s), True))
        p.setPen(theme.with_alpha(theme.PRIMARY, alpha))
        name = res.maneuver.name.upper() if res else "KAGE LIVE"
        p.drawText(QRectF(pad, pad, W * 0.65, 20 * s), Qt.AlignmentFlag.AlignVCenter, f"KAGE ▸ {name}")
        badge = QRectF(W - pad - 110 * s, pad, 110 * s, 20 * s)
        p.setPen(QPen(theme.with_alpha(col, alpha), 1))
        p.setBrush(QBrush(theme.with_alpha(col, int(alpha * 0.18))))
        p.drawRect(badge)
        p.setPen(theme.with_alpha(col, alpha))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, state)
        # Phase chips
        if res is not None:
            st = res.maneuver
            n = len(st.phases)
            cw = (W - 2 * pad - (n - 1) * 4 * s) / n
            for i, (_pid, pname) in enumerate(st.phases):
                box = QRectF(pad + i * (cw + 4 * s), pad + 26 * s, cw, 22 * s)
                done = i < st.phase_index or st.state is ManeuverState.COMPLETE
                active = i == st.phase_index and st.state not in (ManeuverState.READY, ManeuverState.COMPLETE)
                c = col if active else (theme.PRIMARY_DIM if done else theme.FAINT)
                p.setPen(QPen(theme.with_alpha(c, alpha), 1.4 if active else 1))
                p.setBrush(QBrush(theme.with_alpha(c, int(alpha * (0.25 if active else 0.08)))))
                p.drawRect(box)
                p.setFont(theme.mono(int(8 * s), active))
                p.setPen(theme.with_alpha(c if (active or done) else theme.TEXT_DIM, alpha))
                label = ("✓ " if done else "") + f"{i + 1} {pname.upper()}"
                p.drawText(box.adjusted(4 * s, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter,
                           p.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(box.width() - 6 * s)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for text, c, font, rect in layout:
            p.setFont(font)
            p.setPen(theme.with_alpha(c, alpha))
            p.drawText(rect, int(Qt.TextFlag.TextWordWrap), text)
        p.end()
