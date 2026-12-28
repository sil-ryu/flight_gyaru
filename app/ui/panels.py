"""Text panels: next action, situation, telemetry and explanation."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QHeaderView, QLabel, QPlainTextEdit, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from app.capture.frame_pipeline import PipelineResult
from app.common.models import Provenance
from app.tactics.maneuver_engine import ManeuverState
from app.ui import theme


class CoachPanel(QWidget):
    """Recommended next action, its reason and evidence, plus up to two further recommendations."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        self.phase = QLabel("—")
        self.phase.setObjectName("dim")
        self.action = QLabel("Start observation or a training scenario.")
        self.action.setWordWrap(True)
        self.action.setFont(theme.mono(11, True))
        self.reason = QLabel("")
        self.reason.setWordWrap(True)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setObjectName("dim")
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        for w in (self.phase, self.action, self.reason, self.detail):
            lay.addWidget(w)
        lay.addStretch(1)

    def set_result(self, res: Optional[PipelineResult]) -> None:
        if res is None:
            return
        st = res.maneuver
        col = theme.STATE_COLORS.get(st.state.value, theme.TEXT)
        self.phase.setText(f"{st.name} · {st.state.value} · phase {st.phase_index + 1}/{len(st.phases)} "
                           f"{st.phase_name}")
        recs = res.recommendations
        top = recs[0] if recs else None
        urgent = top is not None and top.severity.value in ("caution", "warning")
        if urgent or st.state in (ManeuverState.UNCERTAIN, ManeuverState.READY) and top is not None:
            action_text, col2 = top.action, theme.SEVERITY_COLORS[top.severity.value]
        else:
            action_text, col2 = st.instruction, col
        self.action.setText(action_text)
        self.action.setStyleSheet(f"color: {col2.name()};")
        self.reason.setText(f"Why: {st.why}" if action_text == st.instruction else f"Why: {top.reason}")
        parts = []
        for r in recs[:3]:
            c = theme.SEVERITY_COLORS[r.severity.value].name()
            ev = "; ".join(r.evidence[:2])
            miss = f"<br>&nbsp;&nbsp;missing: {', '.join(r.missing)}" if r.missing else ""
            inval = f"<br>&nbsp;&nbsp;invalid if: {', '.join(r.invalidated_by)}" if r.invalidated_by else ""
            sug = f"<br>&nbsp;&nbsp;suggests: {r.suggested_maneuver}" if r.suggested_maneuver else ""
            parts.append(f"<span style='color:{c}'>● {r.action}</span><br>&nbsp;&nbsp;conf {r.confidence:.2f} · "
                         f"evidence: {ev}{miss}{inval}{sug}")
        if res.suggestions:
            parts.append(f"<span style='color:{theme.AMBER.name()}'>Observed situation also fits: "
                         f"{', '.join(res.suggestions)}</span>")
        self.detail.setText("<br>".join(parts))


class ListPanel(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.label)
        lay.addStretch(1)

    def set_lines(self, lines: list[str]) -> None:
        self.label.setText("\n".join(f"• {ln}" for ln in lines))


class ConfidenceBar(QWidget):
    def __init__(self, value: float, prov: str) -> None:
        super().__init__()
        self.value, self.prov = value, prov
        self.setMinimumWidth(60)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = QRectF(self.rect()).adjusted(2, 6, -2, -6)
        p.setPen(theme.FAINT)
        p.drawRect(r)
        v = max(0.0, min(1.0, self.value))
        col = theme.PRIMARY if v >= 0.6 else theme.AMBER if v >= 0.3 else theme.RED if v > 0 else theme.FAINT
        if self.prov == Provenance.SIMULATED.value:
            col = theme.SIM_BLUE
        p.fillRect(QRectF(r.x(), r.y(), r.width() * v, r.height()), col)


TELEMETRY_ROWS = [
    ("airspeed", "Airspeed", "{:.0f}"), ("altitude", "Altitude", "{:.0f}"), ("heading", "Heading", "{:.0f}"),
    ("airspeed_trend", "Speed trend", "{:+.1f}"), ("altitude_trend", "Climb rate", "{:+.1f}"),
    ("energy_trend", "Energy trend", "{:+.1f}"), ("target_tracked", "Target tracked", "{}"),
    ("target_offset", "Target offset", "{:.3f}"), ("target_apparent_speed", "Apparent motion", "{:.3f}"),
    ("target_expansion_rate", "Size growth", "{:+.2f}"), ("aim_lead_error", "Aim lead", "{:+.3f}"),
    ("declared_threat_behind", "Threat behind", "{}"), ("declared_altitude_advantage", "Alt. advantage", "{}"),
]


class TelemetryPanel(QTableWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(len(TELEMETRY_ROWS), 5, parent)
        self.setHorizontalHeaderLabels(["value", "unit", "conf", "source", "age"])
        self.setVerticalHeaderLabels([r[1] for r in TELEMETRY_ROWS])
        self.verticalHeader().setDefaultSectionSize(20)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip("Every value carries confidence and provenance:\n"
                        "measured = read from the screen; inferred = derived over time;\n"
                        "simulated = synthetic ground truth; declared = stated by you.")

    def set_result(self, res: Optional[PipelineResult]) -> None:
        if res is None:
            return
        facts = res.state.facts
        for i, (key, _label, fmt) in enumerate(TELEMETRY_ROWS):
            f = facts.get(key)
            if f is None or not f.available:
                vals = ["—", f.unit if f else "", "", "unavail.", ""]
                tip = f.note if f else "not computed"
                conf, prov = 0.0, "unavailable"
                color = theme.FAINT
            else:
                v = f.value
                text = ("yes" if v else "no") if isinstance(v, bool) else fmt.format(v)
                vals = [text, f.unit, "", f.provenance.value, f"{max(0.0, res.timestamp - f.timestamp):.1f}s"]
                tip = f"{f.source} {f.note}".strip()
                conf, prov = f.confidence, f.provenance.value
                color = theme.SIM_BLUE if prov == "simulated" else theme.TEXT
            for j, v in enumerate(vals):
                if j == 2:
                    bar = self.cellWidget(i, j)
                    if bar is None:
                        bar = ConfidenceBar(conf, prov)
                        self.setCellWidget(i, j, bar)
                    elif (bar.value, bar.prov) != (conf, prov):
                        bar.value, bar.prov = conf, prov
                        bar.update()
                    continue
                item = self.item(i, j) or QTableWidgetItem()
                if item.text() == v and self.item(i, j) is not None:
                    continue
                item.setText(v)
                item.setForeground(QColor(color))
                item.setToolTip(tip)
                if self.item(i, j) is None:
                    self.setItem(i, j, item)


class ExplanationPanel(QPlainTextEdit):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(theme.mono(9))
        self._last = ""

    def set_text(self, text: str) -> None:
        if text != self._last:
            self._last = text
            self.setPlainText(text)
