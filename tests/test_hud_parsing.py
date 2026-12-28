import numpy as np
import pytest

from app.common.models import ObservedValue, Provenance
from app.perception.hud_reader import OCR_LINE_HEIGHT, HudReader, OcrEngine, parse_hud_value, prepare_crop
from app.storage.settings import HudRegion


@pytest.mark.parametrize("field,text,expected", [
    ("airspeed", "SPD 412 km/h", 412.0),
    ("airspeed", "IAS, km/h 350", 350.0),
    ("airspeed", "412", 412.0),
    ("airspeed", "SPD 1O5", 105.0),              # O -> 0 inside a numeric token
    ("altitude", "ALT 1,250 m", 1250.0),
    ("altitude", "H, m 1 250", 1250.0),
    ("altitude", "ALT 1000 ft", 304.8),
    ("airspeed", "250 kts", 463.0),
    ("airspeed", "200 mph", 321.87),
    ("heading", "HDG 095", 95.0),
    ("throttle", "THR 110%", 110.0),
])
def test_parse_values_and_units(field, text, expected):
    v = parse_hud_value(field, text, 0.98, 1.0)
    assert v.available and v.provenance is Provenance.MEASURED
    assert v.value == pytest.approx(expected, rel=1e-3)
    assert v.timestamp == 1.0 and 0 < v.confidence <= 1


@pytest.mark.parametrize("text", ["", "SPD km/h", "AAAA"])
def test_no_number_is_unavailable(text):
    v = parse_hud_value("airspeed", text, 0.99, 0.0)
    assert not v.available and v.value is None and v.note


def test_implausible_value_rejected():
    v = parse_hud_value("airspeed", "SPD 9999", 0.99, 0.0)
    assert not v.available and "implausible" in v.note


def test_low_ocr_confidence_is_unavailable_not_guessed():
    v = parse_hud_value("airspeed", "SPD 412", 0.3, 0.0, min_conf=0.5)
    assert not v.available and "uncertain" in v.note


def test_junk_characters_lower_confidence():
    clean = parse_hud_value("airspeed", "SPD 412 km/h", 0.95, 0.0)
    junk = parse_hud_value("airspeed", "SPD 412 km/h 图图", 0.95, 0.0, min_conf=0.1)
    assert junk.confidence < clean.confidence


def test_multiple_numbers_penalised():
    v = parse_hud_value("airspeed", "412 380", 0.95, 0.0, min_conf=0.1)
    assert v.available and v.confidence < 0.7


def test_continuity_rejects_single_outlier_and_reanchors_on_two():
    prev = ObservedValue(442.0, 0.9, 1.0, Provenance.MEASURED)
    out = parse_hud_value("airspeed", "SPD 42", 0.95, 1.25, prev=prev)
    assert not out.available and "jump" in out.note
    # A real change confirmed by the previous raw reading re-anchors the field.
    ok = parse_hud_value("airspeed", "SPD 300", 0.95, 1.5, prev=prev, confirm=(300.0, 1.25))
    assert ok.available and ok.value == 300 and "re-anchored" in ok.note


def test_prepare_crop_normalises_height():
    crop = np.full((20, 80, 3), 30, np.uint8)
    out = prepare_crop(crop)
    assert out.shape[0] == OCR_LINE_HEIGHT + 20


class FakeEngine(OcrEngine):
    def __init__(self, texts):
        self.texts = list(texts)

    def recognize_line(self, image):
        return self.texts.pop(0), 0.97


def test_reader_with_injected_engine():
    reader = HudReader(engine=FakeEngine(["SPD 400 km/h", "ALT 2000 m"]))
    img = np.zeros((720, 1280, 3), np.uint8)
    regions = [HudRegion("airspeed", (0, 0, 0.1, 0.03)), HudRegion("altitude", (0, 0.04, 0.1, 0.03))]
    out = reader.read_sync(img, regions, 5.0)
    assert out["airspeed"].value == 400 and out["altitude"].value == 2000
    assert out["airspeed"].timestamp == 5.0
    assert reader.latest()["altitude"].value == 2000


def test_reader_without_ocr_backend_reports_unavailable(monkeypatch):
    import app.perception.hud_reader as hr

    def boom():
        raise ImportError("no rapidocr")
    monkeypatch.setattr(hr, "RapidOcrEngine", boom)
    reader = HudReader()
    out = reader.read_sync(np.zeros((100, 100, 3), np.uint8), [HudRegion("airspeed", (0, 0, 0.5, 0.2))], 0.0)
    assert not out["airspeed"].available
    assert "unavailable" in reader.engine_status
    assert reader.submit(np.zeros((100, 100, 3), np.uint8), [HudRegion("airspeed", (0, 0, 0.5, 0.2))], 0.0) is False
