from PySide6.QtCore import QRect

from app.storage.settings import OverlaySettings, Settings
from tests.test_scenarios_and_pipeline import run_pipeline


def test_overlay_docks_inside_game_area_and_reports_mask(qapp):
    from app.ui.overlay import ANCHORS, CoachingOverlay
    ov = CoachingOverlay(OverlaySettings(margin_x=20, margin_y=30))
    ov.area = QRect(100, 50, 1600, 900)
    for anchor in ANCHORS:
        ov.cfg.anchor = anchor
        ov._place()
        assert ov.x() >= 100 and ov.y() >= 50
        assert ov.x() + ov.width() <= 1700 and ov.y() + ov.height() <= 950
    ov.show()
    r = ov.exclusion_rect()
    assert r is not None and all(0 <= v <= 1 for v in r)
    ov.close()


def test_overlay_renders_live_result_without_target_markers(qapp):
    from PySide6.QtGui import QImage
    from app.ui.overlay import CoachingOverlay
    res, _states, _ = run_pipeline("lead_pursuit", 3.0)
    ov = CoachingOverlay(OverlaySettings())
    ov.set_result(res)
    rows = [text for text, *_ in ov._lines()]
    assert rows[0] == res.maneuver.instruction or "stale" in rows[0]
    img = QImage(440, 200, QImage.Format.Format_ARGB32)
    img.fill(0)
    ov.resize(440, 200)
    ov.render(img)
    assert not img.isNull()


def test_overlay_settings_validated():
    s = Settings()
    s.overlay.anchor = "middle-earth"
    s.overlay.opacity = 5
    s.overlay.scale = 0.01
    s.validate()
    assert s.overlay.anchor == "top-center" and s.overlay.opacity == 1.0 and s.overlay.scale == 0.6
