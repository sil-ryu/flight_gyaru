import math

from app.common.models import Detection, ObservedValue, Provenance, SourceKind
from app.perception.state_estimator import StateEstimator
from app.perception.tracker import Tracker


def det(x, y, t, s=10, c=0.6):
    return Detection((x - s / 2, y - s / 2, s, s), c, t)


def test_two_crossing_objects_keep_identities():
    tr = Tracker()
    ids_a, ids_b = set(), set()
    for k in range(30):
        t = k / 15
        a = det(100 + 10 * k, 300, t)          # moving right
        b = det(600 - 10 * k, 360, t)          # moving left, passes a
        snaps = tr.update([a, b], t)
        for s in snaps:
            if abs(s.center[1] - 300) < 20:
                ids_a.add(s.track_id)
            else:
                ids_b.add(s.track_id)
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_velocity_estimate_and_confirmation():
    tr = Tracker(min_hits=3)
    snaps = []
    for k in range(12):
        t = k * 0.1
        snaps = tr.update([det(200 + 30 * k, 200 + 10 * k, t)], t)   # 300 px/s, 100 px/s
    s = snaps[0]
    assert s.confirmed and s.hits == 12
    assert s.velocity[0] == pytest_approx(300, 30) and s.velocity[1] == pytest_approx(100, 20)
    assert s.velocity_confidence > 0.5


def pytest_approx(v, tol):
    import pytest
    return pytest.approx(v, abs=tol)


def test_tentative_track_not_confirmed():
    tr = Tracker(min_hits=3)
    snaps = tr.update([det(100, 100, 0.0)], 0.0)
    assert not snaps[0].confirmed


def test_coasting_then_deletion():
    tr = Tracker(max_coast_s=0.5)
    for k in range(5):
        tr.update([det(100 + 10 * k, 100, k * 0.1)], k * 0.1)
    snaps = tr.update([], 0.6)
    assert snaps and snaps[0].misses == 1 and snaps[0].confidence < 0.9
    tr.update([], 1.2)
    assert tr.deleted          # removed after coasting too long
    assert tr.update([], 1.3) == []


def make_state(est, t, tracks, hud=None, deleted=()):
    return est.update(t, (1280, 720), SourceKind.LIVE, tracks, hud or {}, deleted)


def test_no_track_means_target_facts_unavailable():
    est = StateEstimator()
    st = make_state(est, 0.0, [])
    assert st.facts["target_tracked"].value is False
    for k in ("target_offset", "aim_lead_error", "target_crossing", "head_on_geometry"):
        assert not st.facts[k].available
    assert st.primary_track_id is None


def test_crossing_and_aim_trailing_inferred():
    tr = Tracker()
    est = StateEstimator(aim_reference=(0.5, 0.5))
    st = None
    for k in range(20):
        t = k / 15
        # target slightly right of centre moving right fast -> aim (centre) trails it
        snaps = tr.update([det(660 + 12 * k, 360, t)], t)
        st = make_state(est, t, snaps, deleted=tr.deleted)
    f = st.facts
    assert f["target_tracked"].value and f["target_crossing"].value
    assert f["target_lateral_rate"].value > 0
    assert f["aim_trailing"].value is True and f["aim_lead_error"].value < 0
    assert f["target_offset"].provenance is Provenance.INFERRED


def test_track_lost_recently_flag():
    tr = Tracker(max_coast_s=0.3)
    est = StateEstimator()
    for k in range(6):
        t = k * 0.1
        snaps = tr.update([det(640, 360, t)], t)
        make_state(est, t, snaps, deleted=tr.deleted)
    snaps = tr.update([], 1.0)
    st = make_state(est, 1.0, snaps, deleted=tr.deleted)
    assert st.facts["track_lost_recently"].value is True
    assert st.facts["target_tracked"].value is False


def test_hud_staleness_and_trend():
    est = StateEstimator(min_safe_speed_kmh=300, speed_loss_kmhps=5)
    st = None
    for k in range(10):
        t = k * 0.5
        hud = {"airspeed": ObservedValue(400 - 10 * k, 0.9, t, Provenance.MEASURED, unit="km/h")}
        st = make_state(est, t, [], hud)
    assert st.facts["airspeed_trend"].value == pytest_approx(-20, 0.5)
    assert st.facts["losing_speed"].value is True
    assert st.facts["airspeed_trend"].provenance is Provenance.INFERRED
    old = {"airspeed": ObservedValue(300, 0.9, 0.0, Provenance.MEASURED, unit="km/h")}
    st = make_state(est, 10.0, [], old)
    assert not st.facts["airspeed"].available and "stale" in st.facts["airspeed"].note
    assert not st.facts["speed_low"].available


def test_hud_confidence_decays_with_age():
    est = StateEstimator()
    v = ObservedValue(400, 0.9, 0.0, Provenance.MEASURED, unit="km/h")
    fresh = make_state(est, 0.0, [], {"airspeed": v}).facts["airspeed"].confidence
    aged = make_state(est, 2.0, [], {"airspeed": v}).facts["airspeed"].confidence
    assert aged < fresh


def test_declarations_expire():
    est = StateEstimator()
    est.declare("declared_threat_behind", True, 0.0)
    st = make_state(est, 1.0, [])
    assert st.facts["declared_threat_behind"].value is True
    assert st.facts["declared_threat_behind"].provenance is Provenance.DECLARED
    st = make_state(est, 500.0, [])
    assert not st.facts["declared_threat_behind"].available


def test_stale_state():
    est = StateEstimator()
    st = est.stale_state(5.0, None, 2.5)
    assert st.stale and st.facts["observations_stale"].value is True and st.tracks == []
    assert math.isclose(st.staleness_s, 2.5)
