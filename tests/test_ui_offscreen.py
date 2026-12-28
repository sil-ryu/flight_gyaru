"""Offscreen UI rendering checks (no display needed)."""
import pytest
from PySide6.QtGui import QImage

from app.tactics.maneuver_engine import load_definitions
from tests.test_scenarios_and_pipeline import run_pipeline


@pytest.fixture(scope="module")
def result(qapp):
    res, _s, _ = run_pipeline("lead_pursuit", 4.0)
    return res


def render(widget, w=1100, h=700):
    widget.resize(w, h)
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(0)
    widget.render(img)
    return img


@pytest.mark.parametrize("mid", sorted(load_definitions()))
def test_maneuver_view_renders_every_maneuver(qapp, result, mid):
    from app.ui.maneuver_view import ManeuverView
    defs = load_definitions()
    for compact in (False, True):
        v = ManeuverView(compact=compact)
        v.set_result(result, defs[mid], 0.5, 280)
        v.tick(0.1)
        img = render(v)
        assert not img.isNull()


def test_maneuver_view_without_result_and_schematic(qapp):
    from app.ui.maneuver_view import ManeuverView
    v = ManeuverView()
    v.set_result(None, load_definitions()["scissors"], 0.5, 280)
    assert not render(v).isNull()


def test_preview_and_panels(qapp, result):
    from app.ui.panels import CoachPanel, TelemetryPanel
    from app.ui.tactical_display import LivePreview
    p = LivePreview()
    p.set_result(result)
    assert not render(p, 640, 360).isNull()
    c = CoachPanel()
    c.set_result(result)
    assert c.action.text()
    t = TelemetryPanel()
    t.set_result(result)
    assert t.item(0, 0).text()


def test_gunnery_view(qapp):
    from app.ui.gunnery_view import GunneryView
    from app.gunnery.training import LESSONS
    g = GunneryView(None)
    for i in range(len(LESSONS)):
        g.lessons.setCurrentRow(i)
        g.tick(0.2)
        assert not render(g.diagram, 500, 400).isNull()
    assert "lead" in g.c_out.text()
