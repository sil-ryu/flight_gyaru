"""Deterministic tactical rules.

Each rule inspects facts and may emit a ``Recommendation`` with its action,
reason, the evidence used, confidence (never above the weakest evidence),
missing information and the conditions that would invalidate it. Rules that
need a fact which is missing simply do not fire -- they never fill gaps with
assumptions. Only the top few recommendations are surfaced to keep the
coaching concise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from app.common.models import ObservedState, ObservedValue, Recommendation, Severity
from app.tactics.confidence import MIN_USABLE, combine, usable


def _ev(name: str, f: ObservedValue, fmt: str = "{:.3g}") -> str:
    v = f.value
    if isinstance(v, bool):
        val = "yes" if v else "no"
    elif isinstance(v, (int, float)):
        val = fmt.format(v)
    else:
        val = str(v)
    unit = f" {f.unit}" if f.unit and not isinstance(v, bool) else ""
    return f"{name}: {val}{unit} ({f.provenance.value}, conf {f.confidence:.2f})"


@dataclass
class RuleContext:
    state: ObservedState
    maneuver_id: str
    maneuver_state: str
    training_objective: str     # same as maneuver id; kept explicit for rules
    min_safe_speed: float

    def f(self, name: str) -> Optional[ObservedValue]:
        v = self.state.facts.get(name)
        return v if usable(v) else None


Rule = Callable[[RuleContext], Optional[Recommendation]]


def rule_stale(ctx: RuleContext) -> Optional[Recommendation]:
    if not ctx.state.stale:
        return None
    return Recommendation(
        "stale", "Observation paused: trajectory recommendations are suspended.",
        f"No new frames for {ctx.state.staleness_s:.1f}s (window minimised, capture paused or failed).",
        (f"staleness: {ctx.state.staleness_s:.1f}s",), 1.0, ("current frame",),
        ("new frames arrive",), Severity.CAUTION, 100)


def rule_track_lost(ctx: RuleContext) -> Optional[Recommendation]:
    lost = ctx.f("track_lost_recently")
    tracked = ctx.state.facts.get("target_tracked")
    if not lost or not lost.value or (tracked and tracked.value):
        return None
    return Recommendation(
        "track_lost", "The target track was lost; suspend trajectory recommendations.",
        "The tracked aircraft is no longer detected -- it may have left the view or been occluded.",
        (_ev("track lost recently", lost) + f" -- {lost.note}",), lost.confidence,
        ("target position",), ("target re-acquired",), Severity.CAUTION, 90)


def rule_speed_low(ctx: RuleContext) -> Optional[Recommendation]:
    low = ctx.f("speed_low")
    spd = ctx.f("airspeed")
    if not low or not low.value or not spd:
        return None
    return Recommendation(
        "speed_low", "Your speed is below your safe minimum: unload and regain speed before maneuvering hard.",
        f"HUD airspeed {spd.value:.0f} km/h is under the configured safe minimum of {ctx.min_safe_speed:.0f} km/h.",
        (_ev("airspeed", spd, "{:.0f}"),), combine(low.confidence, spd.confidence),
        (), ("airspeed rises above the safe minimum", "safe minimum is set for a different aircraft"),
        Severity.WARNING, 85, "energy_recovery")


def rule_losing_speed(ctx: RuleContext) -> Optional[Recommendation]:
    losing = ctx.f("losing_speed")
    tr = ctx.f("airspeed_trend")
    if not losing or not losing.value or not tr:
        return None
    return Recommendation(
        "losing_speed", "You appear to be losing speed quickly -- ease the pull or lower the nose.",
        f"Airspeed is falling about {abs(tr.value):.0f} km/h per second over the last few readings.",
        (_ev("speed trend", tr, "{:.1f}"),), combine(losing.confidence, tr.confidence),
        (), ("speed trend levels off",), Severity.CAUTION, 70, "energy_recovery")


def rule_overshoot(ctx: RuleContext) -> Optional[Recommendation]:
    risk = ctx.f("overshoot_risk")
    if not risk or not risk.value:
        return None
    exp = ctx.state.facts["target_expansion_rate"]
    return Recommendation(
        "overshoot", "Rapid apparent closure: risk of overshoot. Reduce lead, go out of plane, or drop into lag.",
        "The target is growing quickly in your view while sliding away from your aim reference.",
        (_ev("apparent size growth", exp, "{:.2f}"), risk.note), risk.confidence,
        ("actual range and closure speed (not measurable from the screen)",),
        ("target growth slows", "target stops sliding across the view"), Severity.CAUTION, 75,
        "overshoot_recovery")


def rule_head_on(ctx: RuleContext) -> Optional[Recommendation]:
    ho = ctx.f("head_on_geometry")
    if not ho or not ho.value:
        return None
    return Recommendation(
        "head_on", "Possible head-on geometry: offset your path rather than trading fire nose-to-nose.",
        "The target sits near your aim reference, growing fast with little sideways motion.",
        (ho.note,), ho.confidence, ("range", "the target's actual heading"),
        ("target starts crossing", "target stops growing"), Severity.CAUTION, 72, "head_on_disengagement")


def rule_crossing(ctx: RuleContext) -> Optional[Recommendation]:
    cross = ctx.f("target_crossing")
    lat = ctx.f("target_lateral_rate")
    if not cross or not cross.value or not lat:
        return None
    side = "left to right" if lat.value > 0 else "right to left"
    obj = ctx.training_objective
    if obj == "lag_pursuit":
        action = "The target appears to be crossing your view: keep your aim behind its path (lag) while you close."
    else:
        action = "The target appears to be crossing your view: aiming at it will miss behind -- it needs lead."
    return Recommendation(
        "crossing", action, f"Apparent motion {side} at {abs(lat.value):.2f} frame-widths per second.",
        (_ev("sideways motion", lat, "{:.3f}"),), combine(cross.confidence, lat.confidence),
        ("range", "projectile flight time"), ("target motion settles", "your own turn changes the picture"),
        Severity.GUIDANCE, 55)


def rule_aim_trailing(ctx: RuleContext) -> Optional[Recommendation]:
    trail = ctx.f("aim_trailing")
    lead = ctx.f("aim_lead_error")
    if not trail or not trail.value or not lead:
        return None
    if ctx.training_objective in ("lag_pursuit", "overshoot_recovery"):
        return None  # trailing is the intent here
    return Recommendation(
        "aim_trailing", "Your observed aim direction appears to trail the target -- shots would pass behind it.",
        "Your aim reference sits behind the target relative to its apparent motion.",
        (_ev("aim lead", lead, "{:.3f}"),), combine(trail.confidence, lead.confidence),
        ("exact lead requirement (needs range and projectile data)",),
        ("target reverses direction", "aim moves ahead of the target"), Severity.GUIDANCE, 60)


def rule_receding(ctx: RuleContext) -> Optional[Recommendation]:
    rec = ctx.f("target_receding")
    if not rec or not rec.value:
        return None
    return Recommendation(
        "receding", "The target appears to be moving away: reduce lag or consider disengaging.",
        "The target's apparent size is shrinking.", (_ev("receding", rec),), rec.confidence,
        ("range",), ("apparent size stops shrinking",), Severity.INFO, 40)


def rule_no_target(ctx: RuleContext) -> Optional[Recommendation]:
    tr = ctx.state.facts.get("target_tracked")
    if ctx.state.stale or tr is None or not tr.available or tr.value:
        return None
    if ctx.training_objective in ("energy_recovery", "sustained_turn", "defensive_break"):
        return None
    return Recommendation(
        "no_target", "No aircraft is being tracked: target-based guidance is unavailable.",
        "The detector has not produced a stable aircraft-like track.", (tr.note,), 0.7,
        ("target track",), ("a target is detected and tracked",), Severity.INFO, 20)


def rule_range_unknown(ctx: RuleContext) -> Optional[Recommendation]:
    tr = ctx.f("target_tracked")
    if not tr or not tr.value:
        return None
    return Recommendation(
        "range_unknown", "Your current observations are insufficient to estimate target range reliably.",
        "Screen-space size depends on aircraft type and aspect; no range source is available.",
        ("no range telemetry source",), 1.0, ("range",), ("a permitted range source is added",),
        Severity.INFO, 5)


RULES: list[Rule] = [rule_stale, rule_track_lost, rule_speed_low, rule_overshoot, rule_head_on,
                     rule_losing_speed, rule_aim_trailing, rule_crossing, rule_receding, rule_no_target,
                     rule_range_unknown]


def evaluate_rules(ctx: RuleContext, limit: int = 3) -> list[Recommendation]:
    recs = [r for rule in RULES if (r := rule(ctx)) is not None and r.confidence >= MIN_USABLE]
    recs.sort(key=lambda r: -(r.priority * (0.5 + 0.5 * r.confidence)))
    return recs[:limit]


class RecommendationStabilizer:
    """Hysteresis for coaching messages so they don't flicker frame to frame.

    A guidance/info recommendation must fire for ``onset_s`` before it is shown and
    stays visible for ``release_s`` after it stops firing (re-labelled as fading).
    Cautions and warnings are shown immediately.
    """

    def __init__(self, onset_s: float = 0.4, release_s: float = 1.0, limit: int = 3) -> None:
        self.onset_s, self.release_s, self.limit = onset_s, release_s, limit
        self._first: dict[str, float] = {}
        self._last: dict[str, tuple[float, Recommendation]] = {}

    def reset(self) -> None:
        self._first.clear()
        self._last.clear()

    def update(self, recs: list[Recommendation], t: float) -> list[Recommendation]:
        firing = {r.rule_id: r for r in recs}
        for rid in list(self._first):
            if rid not in firing:
                del self._first[rid]
        out: list[Recommendation] = []
        for rid, r in firing.items():
            since = self._first.setdefault(rid, t)
            urgent = r.severity in (Severity.CAUTION, Severity.WARNING)
            if urgent or t - since >= self.onset_s or rid in self._last:
                self._last[rid] = (t, r)
                out.append(r)
        for rid, (last_t, r) in list(self._last.items()):
            if rid in firing:
                continue
            if t - last_t <= self.release_s and r.severity not in (Severity.CAUTION, Severity.WARNING):
                out.append(r)
            else:
                del self._last[rid]
        out.sort(key=lambda r: -(r.priority * (0.5 + 0.5 * r.confidence)))
        return out[:self.limit]


def situation_summary(state: ObservedState) -> list[str]:
    """Short observational statements (no advice) for the situation panel."""
    out: list[str] = []
    f = state.facts
    if state.stale:
        return [f"Observations stale ({state.staleness_s:.1f}s without a new frame)."]
    n = f.get("target_count")
    out.append(f"Aircraft-like tracks: {n.value if n and n.available else 0} (identity and side unknown).")
    tr = f.get("target_tracked")
    if tr and tr.available and tr.value:
        off = f["target_offset"]
        out.append(f"Primary track {tr.note}, confidence {tr.confidence:.2f}, "
                   f"offset {off.value:.2f} fw from aim reference.")
        cross, lat = f.get("target_crossing"), f.get("target_lateral_rate")
        if usable(cross) and cross.value and usable(lat):
            out.append("Target appears to be crossing " + ("left to right." if lat.value > 0 else "right to left."))
        for key, text in (("target_closing", "Target appears to be getting closer (growing)."),
                          ("target_receding", "Target appears to be moving away (shrinking).")):
            v = f.get(key)
            if usable(v) and v.value:
                out.append(text)
    else:
        out.append("No primary target track.")
    spd, alt = f.get("airspeed"), f.get("altitude")
    if usable(spd):
        tr_s = f.get("airspeed_trend")
        trend = f", trend {tr_s.value:+.0f} km/h/s" if usable(tr_s) else ""
        out.append(f"HUD airspeed {spd.value:.0f} km/h{trend}.")
    else:
        out.append("Airspeed unavailable (" + (spd.note if spd else "not configured") + ").")
    if usable(alt):
        out.append(f"HUD altitude {alt.value:.0f} m.")
    out.append("Range and closure speed: not measurable from the screen.")
    return out
