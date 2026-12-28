"""Live preview of the latest processed frame with perception overlays and HUD calibration."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from app.capture.frame_pipeline import PipelineResult
from app.ui import theme


class LivePreview(QWidget):
    """Shows the most recent frame; overlays detections, tracks, aim reference and HUD regions.

    In calibration mode the user drags a rectangle to define the region for ``calibration_field``;
    ``regionDrawn(field, (x, y, w, h))`` is emitted in normalised frame coordinates.
    """

    regionDrawn = Signal(str, tuple)
    trackClicked = Signal(object)  # track id or None

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 180)
        self.setMouseTracking(True)
        self._pix: Optional[QPixmap] = None
        self._res: Optional[PipelineResult] = None
        self.show_overlays = True
        self.calibrating = False
        self.calibration_field = "airspeed"
        self._drag_start: Optional[QPointF] = None
        self._drag_now: Optional[QPointF] = None
        self.placeholder = "No frames yet -- choose a source and press Start."
        self.locked_track: Optional[int] = None
        self.exclude_rects: list = []

    def set_result(self, res: Optional[PipelineResult]) -> None:
        self._res = res
        if res is not None and res.preview is not None:
            img = res.preview
            h, w = img.shape[:2]
            qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._pix = QPixmap.fromImage(qimg)
        self.update()

    def clear(self) -> None:
        self._pix = None
        self._res = None
        self.update()

    # ---- geometry ----------------------------------------------------------------
    def _image_rect(self) -> QRectF:
        if self._res is None:
            return QRectF(self.rect())
        fw, fh = self._res.frame_size
        if fw <= 0 or fh <= 0:
            return QRectF(self.rect())
        s = min(self.width() / fw, self.height() / fh)
        w, h = fw * s, fh * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_widget(self, x: float, y: float) -> QPointF:
        r = self._image_rect()
        fw, fh = self._res.frame_size
        return QPointF(r.x() + x / fw * r.width(), r.y() + y / fh * r.height())

    def _to_norm(self, p: QPointF) -> tuple[float, float]:
        r = self._image_rect()
        return (min(1.0, max(0.0, (p.x() - r.x()) / r.width())), min(1.0, max(0.0, (p.y() - r.y()) / r.height())))

    # ---- painting ---------------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), theme.BG)
        if self._pix is None or self._res is None:
            p.setPen(theme.TEXT_DIM)
            p.setFont(theme.mono(9))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.placeholder)
            return
        r = self._image_rect()
        p.drawPixmap(r, self._pix, QRectF(self._pix.rect()))
        p.setPen(QPen(theme.FAINT, 1))
        p.drawRect(r)
        res = self._res
        if self.show_overlays:
            self._draw_overlays(p, res)
        if res.stale:
            p.fillRect(r, theme.with_alpha(theme.BG, 150))
            p.setPen(theme.AMBER)
            p.setFont(theme.mono(11, True))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "OBSERVATIONS STALE")
        if self._drag_start is not None and self._drag_now is not None:
            p.setPen(QPen(theme.AMBER, 1, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(self._drag_start, self._drag_now).normalized())
        if self.calibrating:
            p.setPen(theme.AMBER)
            p.setFont(theme.mono(9, True))
            p.drawText(r.adjusted(6, 4, -6, -4), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                       f"CALIBRATE: drag a box around the {self.calibration_field.upper()} text (one line)")
        p.setPen(theme.TEXT_DIM)
        p.setFont(theme.mono(8))
        kind = res.source_kind.value.upper()
        p.drawText(r.adjusted(6, 4, -6, -4), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                   f"{kind}  frame {res.frame_id}  {res.frame_size[0]}x{res.frame_size[1]}")

    def _draw_overlays(self, p: QPainter, res: PipelineResult) -> None:
        fw, _fh = res.frame_size
        s = self._image_rect().width() / fw
        p.setFont(theme.mono(8))
        # HUD regions
        for reg in res.hud_regions:
            if not reg.enabled:
                continue
            x, y, w, h = reg.rect
            tl = self._to_widget(x * fw, y * res.frame_size[1])
            rect = QRectF(tl.x(), tl.y(), w * fw * s, h * res.frame_size[1] * s)
            p.setPen(QPen(theme.with_alpha(theme.AMBER, 160), 1, Qt.PenStyle.DotLine))
            p.drawRect(rect)
            v = res.state.hud.get(reg.field)
            txt = f"{reg.field}: {v.value:.0f}" if v is not None and v.available else f"{reg.field}: --"
            p.setPen(theme.AMBER)
            p.drawText(rect.bottomRight() + QPointF(4, -2), txt)
        # Detector exclusion zones (user-calibrated)
        if res.truth is None:
            p.setPen(QPen(theme.with_alpha(theme.TEXT_DIM, 140), 1, Qt.PenStyle.DashDotLine))
            for (x, y, w, h) in self.exclude_rects:
                tl = self._to_widget(x * fw, y * res.frame_size[1])
                rect = QRectF(tl.x(), tl.y(), w * fw * s, h * res.frame_size[1] * s)
                p.fillRect(rect, theme.with_alpha(theme.BG, 90))
                p.drawRect(rect)
                p.drawText(rect.adjusted(3, 2, 0, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                           "excluded")
        # Raw detections
        p.setPen(QPen(theme.with_alpha(theme.MUTED, 200), 1))
        for d in res.detections:
            x, y, w, h = d.bbox
            tl = self._to_widget(x, y)
            p.drawRect(QRectF(tl.x() - 2, tl.y() - 2, w * s + 4, h * s + 4))
        # Tracks
        for tr in res.state.tracks:
            primary = tr.track_id == res.state.primary_track_id
            col = theme.PRIMARY if primary else (theme.PRIMARY_DIM if tr.confirmed else theme.FAINT)
            pts = [self._to_widget(hx, hy) for (_t, hx, hy, _sz) in tr.history[-30:]]
            p.setPen(QPen(theme.with_alpha(col, 120), 1))
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
            c = self._to_widget(*tr.center)
            half = max(8.0, tr.bbox[2] * s / 2 + 5), max(8.0, tr.bbox[3] * s / 2 + 5)
            p.setPen(QPen(col, 1.5 if primary else 1))
            self._brackets(p, c, half)
            if tr.velocity_confidence > 0.2:
                vx, vy = tr.velocity
                p.drawLine(c, c + QPointF(vx * s * 0.5, vy * s * 0.5))
            label = f"#{tr.track_id} {tr.confidence:.2f}" + (" LOCK" if tr.track_id == self.locked_track else "")
            p.drawText(c + QPointF(half[0] + 3, -half[1]), label)
        # Aim reference (assumed)
        ax, ay = res.state.aim_reference
        a = self._to_widget(ax, ay)
        p.setPen(QPen(theme.with_alpha(theme.GHOST, 180), 1))
        p.drawEllipse(a, 6, 6)
        p.drawLine(a + QPointF(-12, 0), a + QPointF(-7, 0))
        p.drawLine(a + QPointF(7, 0), a + QPointF(12, 0))
        p.drawText(a + QPointF(10, 16), "aim ref (assumed)")
        # Simulation truth marker (clearly separated from perception)
        truth = res.truth
        if truth is not None and truth.target_bbox is not None:
            x, y, w, h = truth.target_bbox
            tl = self._to_widget(x, y)
            p.setPen(QPen(theme.with_alpha(theme.SIM_BLUE, 140), 1, Qt.PenStyle.DotLine))
            p.drawRect(QRectF(tl.x() - 6, tl.y() - 6, w * s + 12, h * s + 12))

    @staticmethod
    def _brackets(p: QPainter, c: QPointF, half: tuple[float, float]) -> None:
        hx, hy = half
        L = min(hx, hy) * 0.6
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = c + QPointF(sx * hx, sy * hy)
                p.drawLine(corner, corner + QPointF(-sx * L, 0))
                p.drawLine(corner, corner + QPointF(0, -sy * L))

    # ---- interaction ---------------------------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self._res is None:
            return
        if self.calibrating and e.button() == Qt.MouseButton.LeftButton:
            self._drag_start = self._drag_now = e.position()
            self.update()
            return
        if e.button() == Qt.MouseButton.LeftButton:
            best, bd = None, 30.0
            for tr in self._res.state.tracks:
                c = self._to_widget(*tr.center)
                d = (c - e.position()).manhattanLength()
                if d < bd:
                    best, bd = tr.track_id, d
            self.trackClicked.emit(best)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag_start is not None:
            self._drag_now = e.position()
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._drag_start is None:
            return
        a, b = self._to_norm(self._drag_start), self._to_norm(e.position())
        self._drag_start = self._drag_now = None
        x, y = min(a[0], b[0]), min(a[1], b[1])
        w, h = abs(a[0] - b[0]), abs(a[1] - b[1])
        if w > 0.005 and h > 0.005:
            self.regionDrawn.emit(self.calibration_field, (x, y, w, h))
        self.update()
