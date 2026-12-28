import time

import numpy as np
import pytest

from app.capture.frame_pipeline import InstructorPipeline
from app.capture.frame_source import LatestFrameSlot, SourceState
from app.common.models import Provenance, SourceKind
from app.storage.settings import Settings
from app.tactics.maneuver_engine import ManeuverState
from app.training.scenario_generator import (SCENARIOS, SyntheticSource, SyntheticWorld, load_scenario_file,
                                             register_scenario)
from tests.conftest import DATA


@pytest.mark.parametrize("sid", sorted(SCENARIOS))
def test_every_scenario_simulates_and_renders(sid):
    w = SyntheticWorld(SCENARIOS[sid], student_error=0.3)
    for _ in range(15):
        w.step(1 / 15)
    img, truth = w.render()
    assert img.shape == (720, 1280, 3) and img.dtype == np.uint8
    assert truth.scenario_id == sid and truth.t > 0.9
    assert 100 < truth.telemetry["airspeed"] < 1000
    assert truth.reference_path and len(truth.reference_path) > 10
    assert set(truth.declared) == {"declared_threat_behind", "declared_altitude_advantage"}


def test_simulation_is_deterministic():
    a = SyntheticWorld(SCENARIOS["scissors"], seed=3)
    b = SyntheticWorld(SCENARIOS["scissors"], seed=3)
    for _ in range(30):
        a.step(1 / 15)
        b.step(1 / 15)
    assert np.allclose(a.own.state.p, b.own.state.p) and np.allclose(a.target.state.p, b.target.state.p)


def test_target_behaviour_override():
    w = SyntheticWorld(SCENARIOS["lead_pursuit"], target_behavior="straight", target_speed_kmh=300)
    assert abs(w.target.state.speed * 3.6 - 300) < 1
    hdg0 = w.target.state.heading_deg
    for _ in range(30):
        w.step(1 / 15)
    assert abs(w.target.state.heading_deg - hdg0) < 2


def test_custom_scenario_file():
    spec = load_scenario_file(DATA / "example_scenario.json")
    register_scenario(spec)
    w = SyntheticWorld(spec)
    w.step(0.5)
    assert w.render()[1].target_bbox is not None


def test_synthetic_source_pause_and_step():
    slot = LatestFrameSlot()
    src = SyntheticSource("lead_pursuit", frame_rate=15, speed=4.0)
    src.start(slot)
    try:
        f = slot.take(3.0)
        assert f is not None and f.source_kind is SourceKind.SIMULATION and f.truth is not None
        src.pause()
        time.sleep(0.3)
        slot.take(0.01)
        t_paused = src.world.t
        time.sleep(0.3)
        assert slot.take(0.05) is None and src.world.t == t_paused
        src.step()
        f2 = slot.take(1.0)
        assert f2 is not None and f2.timestamp == pytest.approx(t_paused + 1 / 15, abs=1e-6)
    finally:
        src.stop()


def run_pipeline(scenario, seconds, speed=3.0, telemetry="simulator", store=None, record=False):
    s = Settings()
    s.synthetic.telemetry = telemetry
    s.processing.ocr_enabled = telemetry == "ocr"
    s.training.selected_maneuver = SCENARIOS[scenario].maneuver_id
    p = InstructorPipeline(s, store=store)
    p.start()
    p.set_source(SyntheticSource(scenario, 15, speed, loop=False))
    states = set()
    sid = p.start_recording(scenario) if record else None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        r = p.latest()
        if r is not None:
            states.add(r.maneuver.state)
        time.sleep(0.05)
    if record:
        p.stop_recording()
    res = p.latest()
    p.shutdown()
    return res, states, sid


def test_pipeline_end_to_end_lead_pursuit():
    res, states, _ = run_pipeline("lead_pursuit", 6.0)
    assert res is not None
    assert ManeuverState.EXECUTION in states or ManeuverState.COMPLETE in states
    assert res.state.facts["airspeed"].provenance is Provenance.SIMULATED
    assert res.state.facts["declared_threat_behind"].provenance is Provenance.SIMULATED
    assert res.tracking_eval is not None and res.tracking_eval["target_visible"]
    assert res.preview is not None and res.preview.shape[1] <= 960
    assert {"detect_ms", "latency_ms", "tactics_ms"} <= set(res.timings)


def test_pipeline_energy_maneuver_progresses():
    res, states, _ = run_pipeline("energy_recovery", 6.0, speed=4.0)
    assert ManeuverState.EXECUTION in states or ManeuverState.COMPLETE in states


def test_live_source_staleness_suspends_guidance():
    """A live source that stops producing frames must yield stale, guidance-suspended results."""
    from app.capture.frame_source import FrameSource
    from app.common.models import Frame

    class OneShot(FrameSource):
        kind = SourceKind.LIVE
        is_live = True

        def _run(self):
            self._set_state(SourceState.RUNNING)
            img = np.full((360, 640, 3), (200, 160, 110), np.uint8)
            self._emit(Frame(img, time.monotonic(), time.monotonic(), 1, SourceKind.LIVE))
            while not self._stop.is_set():
                time.sleep(0.05)

    s = Settings()
    s.processing.ocr_enabled = False
    s.processing.stale_after_s = 0.3
    p = InstructorPipeline(s)
    p.start()
    p.set_source(OneShot())
    time.sleep(1.2)
    res = p.latest()
    p.shutdown()
    assert res is not None and res.stale
    assert res.maneuver.state is ManeuverState.UNCERTAIN
    assert res.recommendations and res.recommendations[0].rule_id == "stale"
