"""Observable-state estimation: tracks + HUD readings -> named facts.

Each fact is an ``ObservedValue`` with confidence and provenance. Everything
derived from image motion is INFERRED and described as *apparent* -- the
estimator never produces range, closure speed, 3-D velocity or a firing
solution, because screen pixels alone cannot support them.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Iterable, Optional

from app.common.mathutil import linear_trend
from app.common.models import ObservedState, ObservedValue, Provenance, SourceKind, TrackSnapshot

G = 9.81

# Thresholds in frame-widths (fw) per second / per frame width. Documented in README.
CROSSING_RATE = 0.04        # fw/s apparent motion to call it "crossing the field of view"
MOTION_DIR_MIN = 0.015      # fw/s below which the motion direction is undefined
CLOSING_EXPANSION = 0.10    # 1/s growth of ln(apparent size)
FAST_CLOSING_EXPANSION = 0.35
LEAD_TOL = 0.01             # fw
HUD_MAX_AGE = 2.5           # s; older HUD readings are treated as unavailable
DECLARATION_TTL = 90.0      # s; user declarations expire so they are re-confirmed


class StateEstimator:
    def __init__(self, min_safe_speed_kmh: float = 280.0, speed_loss_kmhps: float = 8.0,
                 aim_reference: tuple[float, float] = (0.5, 0.5)) -> None:
        self.min_safe_speed = min_safe_speed_kmh
        self.speed_loss_thr = speed_loss_kmhps
        self.aim_norm = aim_reference
        self.locked_track_id: Optional[int] = None
        self.reset()

    def reset(self) -> None:
        self.primary_id: Optional[int] = None
        self._lost_id: Optional[int] = None
        self._lost_at: Optional[float] = None
        self._hud_hist: dict[str, deque] = {k: deque(maxlen=40) for k in ("airspeed", "altitude", "heading")}
        self._energy_hist: deque = deque(maxlen=40)
        self._reversals: dict[int, tuple[int, list[float]]] = {}   # track -> (last sign, reversal times)
        self._declared: dict[str, tuple[bool, float]] = {}

    # ---- user declarations ---------------------------------------------------------
    def declare(self, name: str, value: bool, t: float) -> None:
        self._declared[name] = (value, t)

    def declared(self) -> dict[str, bool]:
        return {k: v for k, (v, _t) in self._declared.items()}

    # ---- main update ---------------------------------------------------------------
    def update(self, t: float, frame_size: tuple[int, int], source_kind: SourceKind,
               tracks: list[TrackSnapshot], hud: dict[str, ObservedValue], deleted_ids: Iterable[int] = (),
               extra_facts: Optional[dict[str, ObservedValue]] = None) -> ObservedState:
        w, h = frame_size
        aim = (self.aim_norm[0] * w, self.aim_norm[1] * h)
        facts: dict[str, ObservedValue] = {}
        notes: list[str] = []
        primary = self._select_primary(tracks, aim, w, deleted_ids, t)
        facts["observations_stale"] = ObservedValue(False, 1.0, t, Provenance.MEASURED, "pipeline")
        facts["target_count"] = ObservedValue(sum(1 for tr in tracks if tr.confirmed), 0.8, t,
                                              Provenance.INFERRED, "tracker")
        self._target_facts(facts, primary, aim, w, t)
        self._hud_facts(facts, hud, t)
        self._declared_facts(facts, t)
        if extra_facts:
            facts.update(extra_facts)
        if primary is None and facts["track_lost_recently"].value:
            notes.append("Target track was lost recently.")
        return ObservedState(t, frame_size, source_kind, tracks, self.primary_id, aim, dict(hud), facts,
                             False, 0.0, notes)

    def stale_state(self, t: float, last_state: Optional[ObservedState], staleness: float) -> ObservedState:
        """State emitted when a live source stops delivering frames."""
        size = last_state.frame_size if last_state else (0, 0)
        kind = last_state.source_kind if last_state else SourceKind.LIVE
        aim = last_state.aim_reference if last_state else (0.0, 0.0)
        facts = {"observations_stale": ObservedValue(True, 1.0, t, Provenance.MEASURED, "pipeline",
                                                     note=f"no new frame for {staleness:.1f}s")}
        note = f"No new frames for {staleness:.1f}s: observations are stale."
        return ObservedState(t, size, kind, [], None, aim, {}, facts, True, staleness, [note])

    # ---- internals -----------------------------------------------------------------
    def _select_primary(self, tracks, aim, w, deleted_ids, t) -> Optional[TrackSnapshot]:
        deleted = set(deleted_ids)
        if self.primary_id is not None and self.primary_id in deleted:
            self._lost_id, self._lost_at = self.primary_id, t
            self.primary_id = None
        confirmed = [tr for tr in tracks if tr.confirmed]
        by_id = {tr.track_id: tr for tr in confirmed}
        if self.locked_track_id is not None and self.locked_track_id in by_id:
            self.primary_id = self.locked_track_id
        elif self.primary_id is not None and self.primary_id in by_id and by_id[self.primary_id].confidence > 0.3:
            pass  # keep the current primary (stickiness avoids flicker between targets)
        elif confirmed:
            def score(tr):
                off = math.hypot(tr.center[0] - aim[0], tr.center[1] - aim[1]) / w
                return tr.confidence - 1.5 * off
            self.primary_id = max(confirmed, key=score).track_id
        else:
            if self.primary_id is not None and self.primary_id not in {tr.track_id for tr in tracks}:
                self._lost_id, self._lost_at = self.primary_id, t
                self.primary_id = None
        if self.primary_id is not None:
            self._lost_at = None
        return by_id.get(self.primary_id) if self.primary_id is not None else None

    def _target_facts(self, facts, tr: Optional[TrackSnapshot], aim, w, t) -> None:
        INF = Provenance.INFERRED

        def put(name, value, conf, unit="", note="", prov=INF):
            facts[name] = ObservedValue(value, float(max(0.0, min(1.0, conf))), t, prov, "tracker", unit, note)

        def na(name, note):
            facts[name] = ObservedValue.unavailable(t, "tracker", note)

        lost_recent = self._lost_at is not None and (t - self._lost_at) < 3.0
        put("track_lost_recently", lost_recent, 0.8,
            note=f"track #{self._lost_id} lost {t - self._lost_at:.1f}s ago" if lost_recent else "")
        if tr is None:
            put("target_tracked", False, 0.7, note="no confirmed aircraft-like track")
            for name in ("target_offset_x", "target_offset_y", "target_offset", "target_apparent_speed",
                         "target_lateral_rate", "target_crossing", "target_motion_dir", "target_expansion_rate",
                         "target_closing", "target_closing_fast", "target_receding", "target_size", "offset_rate",
                         "aim_lead_error", "aim_trailing", "aim_leading", "crossing_reversals",
                         "crossing_reversal_recent", "head_on_geometry", "overshoot_risk", "target_track_age"):
                na(name, "no target track")
            return
        c = tr.confidence
        vc = tr.velocity_confidence * c
        put("target_tracked", True, c, note=f"track #{tr.track_id}")
        put("target_track_age", tr.age, c, "s")
        ox, oy = (tr.center[0] - aim[0]) / w, (tr.center[1] - aim[1]) / w
        off = math.hypot(ox, oy)
        put("target_offset_x", ox, c * 0.9, "fw")
        put("target_offset_y", oy, c * 0.9, "fw")
        put("target_offset", off, c * 0.9, "fw", "relative to assumed aim reference")
        vx, vy = tr.velocity[0] / w, tr.velocity[1] / w
        spd = math.hypot(vx, vy)
        put("target_apparent_speed", spd, vc, "fw/s", "apparent (includes your own rotation)")
        put("target_lateral_rate", vx, vc, "fw/s")
        put("target_crossing", spd > CROSSING_RATE, vc, note="moving across the field of view")
        if spd > MOTION_DIR_MIN:
            d = (vx / spd, vy / spd)
            put("target_motion_dir", d, vc)
            lead = (aim[0] / w - tr.center[0] / w) * d[0] + (aim[1] / w - tr.center[1] / w) * d[1]
            put("aim_lead_error", lead, vc * 0.9, "fw", "positive = aim ahead of the target's apparent motion")
            put("aim_trailing", lead < -LEAD_TOL, vc * 0.9)
            put("aim_leading", lead > LEAD_TOL, vc * 0.9)
        else:
            for name in ("target_motion_dir", "aim_lead_error", "aim_trailing", "aim_leading"):
                na(name, "apparent motion too small to define a direction")
        put("target_size", math.sqrt(tr.bbox[2] * tr.bbox[3]) / w, c, "fw")

        recent = [hh for hh in tr.history if t - hh[0] <= 1.2]
        exp = linear_trend([hh[0] for hh in recent], [math.log(max(1.0, hh[3])) for hh in recent], 4, 0.4)
        if exp is not None:
            rate, q = exp
            ec = q * c
            put("target_expansion_rate", rate, ec, "1/s", "growth of apparent size (no range implied)")
            put("target_closing", rate > CLOSING_EXPANSION, ec)
            put("target_closing_fast", rate > FAST_CLOSING_EXPANSION, ec)
            put("target_receding", rate < -CLOSING_EXPANSION, ec)
        else:
            for name in ("target_expansion_rate", "target_closing", "target_closing_fast", "target_receding"):
                na(name, "track too short to estimate apparent size change")
        offs = [(hh[0], math.hypot(hh[1] - aim[0], hh[2] - aim[1]) / w) for hh in recent]
        orate = linear_trend([o[0] for o in offs], [o[1] for o in offs], 4, 0.4)
        if orate is not None:
            put("offset_rate", orate[0], orate[1] * c, "fw/s")
        else:
            na("offset_rate", "track too short")

        # Crossing reversals (scissors): sign changes of meaningful lateral motion.
        sign = 0 if abs(vx) < 0.03 or vc < 0.2 else (1 if vx > 0 else -1)
        last_sign, times = self._reversals.get(tr.track_id, (0, []))
        if sign != 0:
            if last_sign != 0 and sign != last_sign:
                times = times + [t]
            last_sign = sign
        self._reversals[tr.track_id] = (last_sign, times)
        put("crossing_reversals", len(times), vc)
        put("crossing_reversal_recent", bool(times) and t - times[-1] < 2.5, vc)

        if "target_expansion_rate" in facts and facts["target_expansion_rate"].available:
            er = facts["target_expansion_rate"].value
            ec = facts["target_expansion_rate"].confidence
            put("head_on_geometry", er > 0.25 and off < 0.08 and spd < 0.05, min(ec, vc),
                note="apparent size growing fast with little apparent motion near the aim reference")
            orv = facts["offset_rate"].value if facts["offset_rate"].available else 0.0
            put("overshoot_risk", er > FAST_CLOSING_EXPANSION and (orv > 0.03 or spd > 0.12)
                and facts["target_size"].value > 0.012, min(ec, vc),
                note="fast apparent growth while the target slides away from the aim reference")
        else:
            na("head_on_geometry", "apparent size change unknown")
            na("overshoot_risk", "apparent size change unknown")

    def _hud_facts(self, facts, hud: dict[str, ObservedValue], t: float) -> None:
        for field in ("airspeed", "altitude", "heading", "throttle"):
            v = hud.get(field)
            if v is None:
                facts[field] = ObservedValue.unavailable(t, f"hud:{field}", "region not configured or OCR off")
                continue
            if not v.available:
                facts[field] = v
                continue
            age = t - v.timestamp
            if age > HUD_MAX_AGE:
                facts[field] = ObservedValue.unavailable(t, v.source, f"stale reading ({age:.1f}s old)", v.unit)
                continue
            decayed = v.confidence * (0.5 ** (max(0.0, age) / 2.0))
            facts[field] = ObservedValue(v.value, decayed, v.timestamp, v.provenance, v.source, v.unit, v.note)
            hist = self._hud_hist.get(field)
            if hist is not None and (not hist or hist[-1][0] < v.timestamp):
                hist.append((v.timestamp, float(v.value), v.confidence))

        def trend(name, field, unit, window=4.0):
            hist = [x for x in self._hud_hist[field] if t - x[0] <= window]
            res = linear_trend([x[0] for x in hist], [x[1] for x in hist], 3, 1.0)
            if res is None or not facts[field].available:
                facts[name] = ObservedValue.unavailable(t, f"trend:{field}", "not enough recent readings", unit)
                return None
            slope, q = res
            conf = q * min(x[2] for x in hist)
            facts[name] = ObservedValue(slope, conf, t, Provenance.INFERRED, f"trend:{field}", unit)
            return facts[name]

        st = trend("airspeed_trend", "airspeed", "km/h/s")
        trend("altitude_trend", "altitude", "m/s")
        spd = facts["airspeed"]
        if st is not None:
            facts["losing_speed"] = ObservedValue(st.value < -self.speed_loss_thr, st.confidence, t,
                                                  Provenance.INFERRED, "trend:airspeed")
        else:
            facts["losing_speed"] = ObservedValue.unavailable(t, "trend:airspeed", "speed trend unknown")
        if spd.available:
            facts["speed_low"] = ObservedValue(spd.value < self.min_safe_speed, spd.confidence, t,
                                               Provenance.INFERRED, "rule:min_safe_speed",
                                               note=f"threshold {self.min_safe_speed:.0f} km/h (configurable)")
            facts["speed_margin"] = ObservedValue(spd.value - self.min_safe_speed, spd.confidence, t,
                                                  Provenance.INFERRED, "rule:min_safe_speed", "km/h")
        else:
            facts["speed_low"] = ObservedValue.unavailable(t, "rule:min_safe_speed", "airspeed unavailable")
            facts["speed_margin"] = ObservedValue.unavailable(t, "rule:min_safe_speed", "airspeed unavailable")

        alt = facts["altitude"]
        if spd.available and alt.available:
            v = spd.value / 3.6
            e = alt.value + v * v / (2 * G)
            ts = max(spd.timestamp, alt.timestamp)
            if not self._energy_hist or self._energy_hist[-1][0] < ts:
                self._energy_hist.append((ts, e))
            conf = min(spd.confidence, alt.confidence)
            facts["energy_height"] = ObservedValue(e, conf, t, Provenance.INFERRED, "energy", "m",
                                                   "specific energy h + v^2/2g from HUD speed and altitude")
            hist = [x for x in self._energy_hist if t - x[0] <= 4.0]
            res = linear_trend([x[0] for x in hist], [x[1] for x in hist], 3, 1.0)
            if res:
                facts["energy_trend"] = ObservedValue(res[0], res[1] * conf, t, Provenance.INFERRED, "energy", "m/s")
            else:
                facts["energy_trend"] = ObservedValue.unavailable(t, "energy", "not enough readings", "m/s")
        else:
            facts["energy_height"] = ObservedValue.unavailable(t, "energy", "needs airspeed and altitude", "m")
            facts["energy_trend"] = ObservedValue.unavailable(t, "energy", "needs airspeed and altitude", "m/s")

    def _declared_facts(self, facts, t: float) -> None:
        for name in ("declared_threat_behind", "declared_altitude_advantage"):
            if name in facts:
                continue
            if name in self._declared:
                val, ts = self._declared[name]
                age = t - ts
                if age < DECLARATION_TTL:
                    facts[name] = ObservedValue(val, 0.9, ts, Provenance.DECLARED, "user", note="declared by you")
                    continue
            facts[name] = ObservedValue.unavailable(t, "user", "not declared")
