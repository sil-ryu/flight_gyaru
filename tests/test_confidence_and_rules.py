from app.common.models import ObservedState, ObservedValue, Provenance, Severity, SourceKind
from app.tactics.confidence import ConfidenceLevel, assess, combine, decay, level
from app.tactics.explainer import LocalLlmRephraser, validate_rephrase
from app.tactics.tactical_rules import RecommendationStabilizer, RuleContext, evaluate_rules, situation_summary
from tests.conftest import fact, facts

import pytest


def test_combine_is_weakest_link():
    assert combine(0.9, 0.4, 0.7) == 0.4
    assert combine() == 0.0


def test_decay_halves_per_half_life():
    assert decay(0.8, 2.0, half_life=2.0) == pytest.approx(0.4)
    assert decay(0.8, 0.0) == 0.8


def test_levels():
    assert level(0.8) is ConfidenceLevel.HIGH
    assert level(0.5) is ConfidenceLevel.MEDIUM
    assert level(0.35) is ConfidenceLevel.LOW
    assert level(0.1) is ConfidenceLevel.NONE


def state(f, stale=False):
    return ObservedState(0.0, (1280, 720), SourceKind.LIVE, [], None, (640, 360), {}, f, stale, 3.0 if stale else 0.0)


def test_assess_stale_zero_confidence():
    r = assess(state(facts(target_tracked=True), stale=True))
    assert r.overall == 0.0 and r.stale


def test_assess_lists_missing():
    r = assess(state(facts(target_tracked=False)))
    assert "airspeed" in r.missing and r.tracking == 0.0


def ctx(f, objective="lead_pursuit", stale=False):
    return RuleContext(state(f, stale), objective, "EXECUTION", objective, 280.0)


def test_no_target_no_fabricated_target_guidance():
    recs = evaluate_rules(ctx(facts(target_tracked=False)), limit=10)
    ids = {r.rule_id for r in recs}
    assert not ids & {"crossing", "aim_trailing", "overshoot", "head_on"}
    assert "no_target" in ids


def test_stale_rule_dominates():
    recs = evaluate_rules(ctx(facts(), stale=True))
    assert recs[0].rule_id == "stale" and recs[0].severity is Severity.CAUTION


def test_speed_low_needs_airspeed_evidence():
    # speed_low fact without an airspeed value -> rule must not fire
    recs = evaluate_rules(ctx(facts(speed_low=True)), limit=10)
    assert "speed_low" not in {r.rule_id for r in recs}
    recs = evaluate_rules(ctx(facts(speed_low=True, airspeed=fact(200.0, unit="km/h"))), limit=10)
    r = next(r for r in recs if r.rule_id == "speed_low")
    assert r.evidence and r.invalidated_by and r.suggested_maneuver == "energy_recovery"


def test_low_confidence_evidence_is_ignored():
    f = facts(target_tracked=True, target_crossing=fact(True, conf=0.1), target_lateral_rate=fact(0.1, conf=0.1))
    recs = evaluate_rules(ctx(f), limit=10)
    assert "crossing" not in {r.rule_id for r in recs}


def test_recommendation_confidence_bounded_by_evidence():
    f = facts(target_tracked=True, target_crossing=fact(True, conf=0.5), target_lateral_rate=fact(0.1, conf=0.9))
    r = next(r for r in evaluate_rules(ctx(f), limit=10) if r.rule_id == "crossing")
    assert r.confidence <= 0.5 and r.missing


def test_lag_objective_does_not_flag_trailing():
    f = facts(target_tracked=True, aim_trailing=True, aim_lead_error=-0.03)
    assert "aim_trailing" in {r.rule_id for r in evaluate_rules(ctx(f, "lead_pursuit"), 10)}
    assert "aim_trailing" not in {r.rule_id for r in evaluate_rules(ctx(f, "lag_pursuit"), 10)}


def test_stabilizer_onset_and_release():
    f = facts(target_tracked=True, aim_trailing=True, aim_lead_error=-0.03)
    recs = evaluate_rules(ctx(f), 10)
    s = RecommendationStabilizer(onset_s=0.4, release_s=1.0)
    assert not any(r.rule_id == "aim_trailing" for r in s.update(recs, 0.0))   # not yet
    assert any(r.rule_id == "aim_trailing" for r in s.update(recs, 0.5))        # after onset
    assert any(r.rule_id == "aim_trailing" for r in s.update([], 1.0))          # held briefly
    assert not any(r.rule_id == "aim_trailing" for r in s.update([], 2.0))      # released
    stale = evaluate_rules(ctx(facts(), stale=True))
    assert s.update(stale, 3.0)[0].rule_id == "stale"                            # urgent: immediate


def test_situation_summary_states_range_unknown():
    lines = situation_summary(state(facts(target_tracked=False)))
    assert any("not measurable" in ln for ln in lines)


def test_llm_rephrase_validation():
    src = "Speed 412 km/h is below 450."
    assert validate_rephrase(src, "You are at 412 km/h, under 450.")
    assert not validate_rephrase(src, "You are at 380 km/h.")        # invented number
    assert not validate_rephrase(src, "")
    with pytest.raises(ValueError):
        LocalLlmRephraser("https://api.example.com", "m")             # cloud endpoints refused
    LocalLlmRephraser("http://127.0.0.1:11434", "m")
