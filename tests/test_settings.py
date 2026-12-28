import json

from app.storage.settings import HudRegion, Settings, SettingsStore


def test_roundtrip(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    s = Settings()
    s.capture.capture_fps = 20
    s.processing.aim_reference = (0.4, 0.55)
    s.hud.regions = [HudRegion("airspeed", (0.1, 0.1, 0.1, 0.03), True, "x")]
    s.training.selected_maneuver = "scissors"
    s.processing.exclude_rects = [(0.4, 0.6, 0.2, 0.3), (5, 5, 1, 1)]   # second one invalid
    store.save(s)
    loaded = store.load()
    assert loaded.capture.capture_fps == 20
    assert loaded.processing.aim_reference == (0.4, 0.55)
    assert loaded.hud.regions[0].field == "airspeed" and loaded.hud.regions[0].rect == (0.1, 0.1, 0.1, 0.03)
    assert loaded.training.selected_maneuver == "scissors"
    assert loaded.processing.exclude_rects == [(0.4, 0.6, 0.2, 0.3)]
    assert not list(tmp_path.glob("*.tmp"))


def test_missing_file_gives_defaults(tmp_path):
    s = SettingsStore(tmp_path / "none.json").load()
    assert s.processing.processing_fps == 12.0 and s.llm.enabled is False


def test_corrupt_file_backed_up(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    s = SettingsStore(p).load()
    assert s.capture.capture_fps == 15.0
    assert (tmp_path / "s.json.corrupt").exists()


def test_bad_types_and_ranges_fall_back(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"capture": {"capture_fps": "fast", "max_width": 99999, "mode": "weird"},
                             "processing": {"processing_fps": 500, "aim_reference": [2, -1], "detector": "magic"},
                             "hud": {"regions": [{"field": "airspeed", "rect": [5, 5, 1, 1]},
                                                 {"field": "altitude", "rect": [0.1, 0.1, 0.1, 0.1]}]},
                             "unknown_section": {"x": 1}}), encoding="utf-8")
    s = SettingsStore(p).load()
    assert s.capture.capture_fps == 15.0            # wrong type -> default
    assert s.capture.max_width == 3840              # clamped
    assert s.capture.mode == "monitor"
    assert s.processing.processing_fps == 60.0
    assert s.processing.aim_reference == (1.0, 0.0)
    assert s.processing.detector == "auto"
    assert [r.field for r in s.hud.regions] == ["altitude"]   # invalid rect dropped
