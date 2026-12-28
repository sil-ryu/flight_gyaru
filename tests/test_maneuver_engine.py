import json

import pytest

from app.common.models import ObservedValue
from app.tactics.maneuver_engine import (DefinitionError, ManeuverEngine, ManeuverState, evaluate, load_definitions,
                                         parse_definition, recognize)
from tests.conftest import fact, facts

DEFS = load_definitions()


def test_all_nine_definitions_load():
    assert set(DEFS) == {"lead_pursuit", "lag_pursuit", "sustained_turn", "defensive_break", "scissors",
                         "boom_and_zoom", "energy_recovery", "head_on_disengagement", "overshoot_recovery"}
    for d in DEFS.values():
        assert d.phases and d.purpose and d.common_mistakes and d.schematic.get("own")
        assert d.recovery.get("instruction")


def test_tristate_evaluation():
    cond = {"all": [{"fact": "a", "lt": 1}, {"fact": "b", "eq": True}]}
    assert evaluate(cond, facts(a=0.5, b=True)) is True
    assert evaluate(cond, facts(a=2.0, b=True)) is False
    assert evaluate(cond, facts(a=0.5)) is None                     # b missing -> unknown, never True
    assert evaluate(cond, facts(a=2.0)) is False                    # a definitely false dominates
    anyc = {"any": [{"fact": "a", "lt": 1}, {"fact": "b", "eq": True}]}
    assert evaluate(anyc, facts(a=0.5)) is True
    assert evaluate(anyc, facts(a=2.0)) is None
    low = {"a": fact(0.1, conf=0.1)}
    assert evaluate({"fact": "a", "lt": 1}, low) is None            # too uncertain to use
    assert evaluate({"fact": "a", "lt": 1, "missing_ok": True}, {}) is True


def run(engine, seq):
    """seq: list of (t, facts). Returns statuses."""
    return [engine.update(f, t) for t, f in seq]


def lead_facts(t, offset=0.1, leading=False, size=0.01, tracked=True, **kw):
    return facts(t, target_tracked=tracked, target_offset=offset, target_apparent_speed=0.05, aim_leading=leading,
                 aim_trailing=not leading, target_size=size, **kw)


def test_lead_pursuit_full_progression():
    e = ManeuverEngine(DEFS["lead_pursuit"])
    assert e.update(facts(0.0, target_tracked=False), 0.0).state is ManeuverState.READY
    t = 0.0
    states = []
    for _ in range(10):                                  # preconditions held 0.5 s -> ENTRY
        t += 0.1
        states.append(e.update(lead_facts(t, offset=0.4), t).state)
    assert ManeuverState.ENTRY in states
    for _ in range(10):                                  # offset < 0.22 held 0.6 s -> phase 2
        t += 0.1
        st = e.update(lead_facts(t, offset=0.1), t)
    assert st.state is ManeuverState.EXECUTION and st.phase_id == "pull_lead"
    for _ in range(12):                                  # aim leading held 0.8 s -> phase 3
        t += 0.1
        st = e.update(lead_facts(t, leading=True), t)
    assert st.phase_id == "hold_lead"
    for _ in range(35):                                  # size > 0.035 and >2 s in phase -> COMPLETE
        t += 0.1
        st = e.update(lead_facts(t, leading=True, size=0.05), t)
    assert st.state is ManeuverState.COMPLETE
    kinds = [tr.to_state for tr in e.transitions]
    assert kinds[:2] == ["ENTRY", "EXECUTION"] and kinds[-1] == "COMPLETE"


def test_missing_observation_enters_uncertain_after_grace_and_recovers():
    e = ManeuverEngine(DEFS["lead_pursuit"])
    e.start(0.0, forced=True)
    st = e.update(lead_facts(0.1), 0.1)
    assert st.state is ManeuverState.ENTRY
    # target lost: offset fact missing -> brief dropout is tolerated, then UNCERTAIN
    no_target = facts(0.2, target_tracked=False)
    assert e.update(no_target, 0.2).state is ManeuverState.ENTRY
    st = e.update(facts(0.7, target_tracked=False), 0.7)
    assert st.state is ManeuverState.UNCERTAIN
    assert "target_offset" in st.missing
    assert "suspended" in st.instruction
    st = e.update(lead_facts(1.0), 1.0)
    assert st.state is ManeuverState.ENTRY


def test_stale_observations_are_uncertain_immediately():
    e = ManeuverEngine(DEFS["energy_recovery"])
    e.start(0.0, forced=True)
    f = facts(0.1, airspeed=200.0, airspeed_trend=-1.0)
    f["observations_stale"] = fact(True, 1.0)
    assert e.update(f, 0.1).state is ManeuverState.UNCERTAIN


def test_uncertain_freezes_phase_timer():
    e = ManeuverEngine(DEFS["sustained_turn"])
    e.start(0.0, forced=True)
    e.update(facts(0.0, airspeed=400.0), 0.0)
    for t in (0.5, 1.0, 3.0, 6.0):                       # airspeed missing for a long time
        e.update(facts(t), t)
    st = e.update(facts(6.1, airspeed=400.0), 6.1)
    assert st.phase_id == "roll_in"                       # did not advance on time while blind
    assert st.time_in_phase < 1.5          # only the time observed before/within the grace period counts


def test_recovery_on_abort_and_exit():
    e = ManeuverEngine(DEFS["lag_pursuit"])
    e.start(0.0, forced=True)
    t = 0.0
    for _ in range(12):
        t += 0.1
        st = e.update(facts(t, target_tracked=True, target_offset=0.1, speed_low=True), t)
    assert st.state is ManeuverState.RECOVERY
    assert "energy" in st.instruction.lower() or "speed" in st.instruction.lower()
    for _ in range(20):
        t += 0.1
        st = e.update(facts(t, target_tracked=True, target_offset=0.1, speed_low=False), t)
    assert st.state is not ManeuverState.RECOVERY
    assert st.phase_id == "acquire"


def test_adaptation_and_return():
    e = ManeuverEngine(DEFS["sustained_turn"])
    e.start(0.0, forced=True)
    t = 0.0
    for _ in range(30):
        t += 0.1
        st = e.update(facts(t, airspeed=450.0, airspeed_trend=0.0), t)
    assert st.phase_id == "hold"
    for _ in range(15):
        t += 0.1
        st = e.update(facts(t, airspeed=430.0, airspeed_trend=-8.0), t)
    assert st.state is ManeuverState.ADAPTATION
    assert "ease" in st.instruction.lower()
    st = e.update(facts(t + 0.1, airspeed=430.0, airspeed_trend=0.0), t + 0.1)
    assert st.state is ManeuverState.EXECUTION


def test_preconditions_not_met_stay_ready():
    e = ManeuverEngine(DEFS["defensive_break"])
    for t in (0.1, 0.5, 1.0):
        st = e.update(facts(t), t)          # threat not declared
    assert st.state is ManeuverState.READY
    st = e.update(facts(1.1, declared_threat_behind=True), 1.1)
    assert st.state is ManeuverState.ENTRY


def test_recognize_uses_observed_preconditions_only():
    f = facts(0.0, head_on_geometry=True, speed_low=True)
    ids = recognize(DEFS, f)
    assert "head_on_disengagement" in ids and "energy_recovery" in ids
    assert "defensive_break" not in ids     # threat not declared -> never assumed


def test_invalid_definition_rejected():
    good = json.loads(json.dumps({"id": "x", "name": "X", "purpose": "p",
                                  "phases": [{"id": "a", "name": "A", "instruction": "i",
                                              "advance_when": {"fact": "f", "gt": 1}}]}))
    parse_definition(good)
    bad = dict(good, phases=[])
    with pytest.raises(DefinitionError):
        parse_definition(bad)
    bad2 = dict(good, phases=[dict(good["phases"][0], advance_when={"all": []})])
    with pytest.raises(DefinitionError):
        parse_definition(bad2)
    with pytest.raises(DefinitionError):
        parse_definition({"id": "y"})


def test_uncertain_status_never_reports_unknown_conditions_as_met():
    e = ManeuverEngine(DEFS["boom_and_zoom"])
    e.start(0.0, forced=True)
    st = e.update(facts(0.1, altitude=3000.0, altitude_trend=ObservedValue.unavailable(0.1)), 0.1)
    st = e.update(facts(0.6, altitude=3000.0), 0.6)
    assert st.state is ManeuverState.UNCERTAIN
    assert all(c.result is not True for c in st.conditions)
