import time

import cv2
import numpy as np

from app.capture.frame_source import LatestFrameSlot
from app.common.mathutil import iou
from app.common.models import Frame, SourceKind
from app.perception.detector import ContrastBlobDetector, NullDetector, create_detector
from tests.conftest import DATA


def test_heuristic_detector_finds_aircraft_in_synthetic_frame():
    img = cv2.imread(str(DATA / "synthetic_frame.png"))
    truth = tuple(float(v) for v in (DATA / "synthetic_frame_bbox.txt").read_text().split(","))
    dets = ContrastBlobDetector().detect(img, 0.0, [(0, 0, 256, 110)])
    assert dets, "aircraft not detected"
    best = max(dets, key=lambda d: iou(d.bbox, truth))
    assert iou(best.bbox, truth) > 0.2
    assert best.confidence <= 0.6                  # heuristic confidence is capped
    assert best.label == "aircraft-like object"    # never claims identity


def test_heuristic_detector_ignores_empty_sky_and_masks():
    sky = np.full((360, 640, 3), (200, 160, 110), np.uint8)
    assert ContrastBlobDetector().detect(sky, 0.0) == []
    cv2.circle(sky, (100, 100), 4, (40, 40, 40), -1)
    assert ContrastBlobDetector().detect(sky, 0.0, [(80, 80, 40, 40)]) == []


def test_missing_model_falls_back_gracefully(tmp_path):
    det = create_detector("auto", str(tmp_path / "nope.onnx"), 0.35, False)
    assert det.kind == "heuristic" and "fallback" in det.status_message
    det = create_detector("onnx", str(tmp_path / "nope.onnx"), 0.35, False)
    assert isinstance(det, NullDetector) and "unavailable" in det.status_message
    assert det.detect(np.zeros((10, 10, 3), np.uint8), 0.0) == []
    assert create_detector("none", "", 0.3, False).kind == "none"


def test_corrupt_model_falls_back(tmp_path):
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    det = create_detector("auto", str(bad), 0.35, False)
    assert det.kind == "heuristic" and "failed to load" in det.status_message


def _frame(i):
    return Frame(np.zeros((4, 4, 3), np.uint8), float(i), time.monotonic(), i, SourceKind.LIVE)


def test_latest_frame_slot_drops_stale_frames():
    slot = LatestFrameSlot()
    for i in range(5):
        slot.put(_frame(i))
    f = slot.take(0.01)
    assert f.frame_id == 4 and slot.dropped == 4
    assert slot.take(0.01) is None


def test_screen_capture_produces_frames():
    from app.capture.frame_source import SourceState
    from app.capture.screen_capture import ScreenCaptureSource, list_monitors
    if len(list_monitors()) < 2:
        import pytest
        pytest.skip("no monitor available")
    slot = LatestFrameSlot()
    src = ScreenCaptureSource("monitor", 1, fps=10, max_width=640)
    src.start(slot)
    try:
        f = slot.take(3.0)
        assert f is not None and f.image.shape[1] <= 640 and f.source_kind is SourceKind.LIVE
        assert src.status().state is SourceState.RUNNING
        src.pause()
        assert src.status().state is SourceState.PAUSED
    finally:
        src.stop()
    assert src.status().state is SourceState.STOPPED


def test_window_capture_reports_missing_window():
    from app.capture.frame_source import SourceState
    from app.capture.screen_capture import ScreenCaptureSource
    slot = LatestFrameSlot()
    src = ScreenCaptureSource("window", window_title="no-such-window-title-kage-xyz", fps=10)
    src.start(slot)
    try:
        time.sleep(0.5)
        st = src.status()
        assert st.state is SourceState.WAITING and "no visible window" in st.message
        assert slot.take(0.05) is None
    finally:
        src.stop()
