import time

import pytest

from app.capture.frame_source import LatestFrameSlot
from app.common.models import SourceKind
from app.gunnery.diagrams import lead_scene, lead_vs_range
from app.gunnery.training import analyze_burst, textbook_lead
from app.storage.session_store import SessionStore
from app.training.replay_player import SessionReplaySource, VideoFileSource
from app.training.session_review import summarize_observations
from tests.test_scenarios_and_pipeline import run_pipeline


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    store = SessionStore(tmp_path_factory.mktemp("db") / "s.db")
    res, _states, sid = run_pipeline("lead_pursuit", 5.0, speed=2.0, store=store, record=True)
    return store, sid


def test_recording_writes_everything(recorded):
    store, sid = recorded
    s = store.get_session(sid)
    assert s["ended_at"] and s["summary"]
    assert len(store.observations(sid)) > 5
    assert len(store.frames(sid)) > 5
    kinds = {e["kind"] for e in store.events(sid)}
    assert {"recording_started", "maneuver_state", "recording_stopped"} <= kinds


def test_summary_contents(recorded):
    store, sid = recorded
    summ = store.get_session(sid)["summary"]
    assert summ["source_kind"] == "simulation"
    assert 0 <= summ["tracking"]["time_tracked_frac"] <= 1
    gt = summ["ground_truth"]
    assert gt["detection_recall"] is not None and gt["detection_recall"] > 0.5
    assert summ["points"]


def test_replay_plays_recorded_frames(recorded):
    store, sid = recorded
    slot = LatestFrameSlot()
    src = SessionReplaySource(store, sid, speed=4.0)
    src.start(slot)
    try:
        f = slot.take(3.0)
        assert f is not None and f.source_kind is SourceKind.REPLAY
        t0 = f.timestamp
        f2 = slot.take(3.0)
        assert f2.timestamp >= t0
    finally:
        src.stop()


def test_replay_of_session_without_frames_errors(tmp_path):
    store = SessionStore(tmp_path / "x.db")
    sid = store.create_session("live")
    src = SessionReplaySource(store, sid)
    src.start(LatestFrameSlot())
    time.sleep(0.3)
    st = src.status()
    src.stop()
    assert "no recorded frames" in st.message


def test_video_source_reads_file(tmp_path):
    import cv2
    import numpy as np
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(10):
        vw.write(np.full((240, 320, 3), i * 20, np.uint8))
    vw.release()
    slot = LatestFrameSlot()
    src = VideoFileSource(path, speed=4.0)
    src.start(slot)
    try:
        f = slot.take(3.0)
        assert f is not None and f.source_kind is SourceKind.VIDEO and f.image.shape == (240, 320, 3)
    finally:
        src.stop()


def test_delete_session(recorded, tmp_path):
    store = SessionStore(tmp_path / "d.db")
    sid = store.create_session("simulation")
    store.delete_session(sid)
    assert store.get_session(sid) is None


def test_summary_of_empty_session():
    assert summarize_observations([], [])["observations"] == 0


def test_textbook_lead():
    r = textbook_lead(360, 90, 400, 800)   # 100 m/s crossing, 0.5 s flight time
    assert r.time_of_flight_s == pytest.approx(0.5)
    assert r.lead_distance_m == pytest.approx(50.0)
    assert r.lead_angle_deg == pytest.approx(7.125, abs=0.01)
    assert len(r.assumptions) >= 3
    assert textbook_lead(360, 0, 400, 800).lead_distance_m == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        textbook_lead(300, 90, 0, 800)


def test_burst_analysis():
    base = {"aim": (640, 360), "frame_size": (1280, 720), "track_conf": 0.8}
    behind = analyze_burst(dict(base, target=(660, 360), target_velocity=(200, 0)))
    assert behind.verdict == "behind"
    ahead = analyze_burst(dict(base, target=(620, 360), target_velocity=(200, 0)))
    assert ahead.verdict == "ahead" and "range" in ahead.message
    assert analyze_burst(dict(base, target=(640, 360), target_velocity=(200, 0))).verdict == "on_line"
    assert analyze_burst(dict(base, target=None, target_velocity=None)).verdict == "insufficient"
    assert analyze_burst(dict(base, target=(660, 360), target_velocity=(2, 0))).verdict == "insufficient"
    assert analyze_burst(dict(base, target=(660, 360), target_velocity=(200, 0), track_conf=0.1)).verdict == \
        "insufficient"


def test_lead_diagram_geometry():
    sc = lead_scene(1.0)
    # at impact time the lead projectile meets the target; the direct shot is at the old position
    assert sc.shot_at_lead == pytest.approx(sc.target_at_impact)
    assert sc.shot_at_target == pytest.approx(sc.target_now)
    pts = lead_vs_range([100, 200], 360, 1000)
    assert pts[1][1] == pytest.approx(2 * pts[0][1])
