"""Declarative maneuver definitions and the phase state machine that runs them.

Definitions live in ``maneuver_definitions/*.json``. Each defines phases with
tri-state conditions over named facts: a condition is True, False, or None
(unknown -- a needed fact is missing or too uncertain). Unknown never counts as
satisfied, so missing observations stall a maneuver (UNCERTAIN) instead of
silently advancing it.

States: READY -> ENTRY -> EXECUTION (<-> ADAPTATION) -> COMPLETE, with
RECOVERY on abort conditions and UNCERTAIN whenever required facts are missing
or observations are stale.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from app.common.models import ObservedValue, Provenance
from app.tactics.confidence import MIN_USABLE, usable

log = logging.getLogger(__name__)

DEFINITIONS_DIR = Path(__file__).parent / "maneuver_definitions"

FACT_LABELS = {
    "target_tracked": "target tracked",
    "target_offset": "target offset from aim",
    "target_offset_x": "target horizontal offset",
    "target_apparent_speed": "target apparent motion",
    "target_lateral_rate": "target sideways motion",
    "target_crossing": "target crossing view",
    "target_closing": "target growing (closing)",
    "target_closing_fast": "target growing fast",
    "target_receding": "target shrinking (receding)",
    "target_size": "target apparent size",
    "aim_leading": "aim ahead of target",
    "aim_trailing": "aim behind target",
    "aim_lead_error": "aim lead",
    "crossing_reversals": "crossing reversals",
    "track_lost_recently": "track lost recently",
    "head_on_geometry": "head-on geometry",
    "overshoot_risk": "overshoot risk",
    "airspeed": "airspeed",
    "airspeed_trend": "speed trend",
    "altitude": "altitude",
    "altitude_trend": "climb rate",
    "speed_low": "below safe speed",
    "speed_margin": "margin over safe speed",
    "losing_speed": "losing speed",
    "declared_threat_behind": "threat behind (declared)",
    "declared_altitude_advantage": "altitude advantage (declared)",
    "time_in_phase": "time in phase",
    "observations_stale": "observations stale",
}

_OPS = {
    "lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
}
_OP_TEXT = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "is", "ne": "is not"}


def fact_label(name: str) -> str:
    return FACT_LABELS.get(name, name.replace("_", " "))


@dataclass
class ConditionResult:
    text: str
    result: Optional[bool]
    observed: str


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return str(v)


def evaluate(cond: Optional[dict], facts: dict[str, ObservedValue],
             details: Optional[list[ConditionResult]] = None) -> Optional[bool]:
    """Tri-state evaluation of a declarative condition."""
    if cond is None:
        return None
    if "all" in cond or "any" in cond:
        is_all = "all" in cond
        results = [evaluate(c, facts, details) for c in cond["all" if is_all else "any"]]
        if is_all:
            if any(r is False for r in results):
                return False
            return None if any(r is None for r in results) else True
        if any(r is True for r in results):
            return True
        return None if any(r is None for r in results) else False
    name = cond["fact"]
    op = next(k for k in _OPS if k in cond)
    target = cond[op]
    text = cond.get("label") or f"{fact_label(name)} {_OP_TEXT[op]} {_fmt(target)}"
    f = facts.get(name)
    if not usable(f, cond.get("min_confidence", MIN_USABLE)):
        res = True if cond.get("missing_ok") else None
        why = "unavailable" if f is None or not f.available else f"low confidence ({f.confidence:.2f})"
        if details is not None:
            details.append(ConditionResult(text, res, why))
        return res
    try:
        res = bool(_OPS[op](f.value, target))
    except TypeError:
        res = None
    if details is not None:
        details.append(ConditionResult(text, res, _fmt(f.value)))
    return res


# ---------------------------------------------------------------- definitions

@dataclass
class Phase:
    id: str
    name: str
    instruction: str
    why: str
    checkpoint: str
    requires: list[str]
    advance_when: Optional[dict]
    adapt_when: Optional[dict] = None
    adapt_instruction: str = ""


@dataclass
class ManeuverDef:
    id: str
    name: str
    category: str
    purpose: str
    preconditions: Optional[dict]
    precondition_text: list[str]
    requires: list[str]
    phases: list[Phase]
    abort_when: Optional[dict]
    recovery: dict
    exit_conditions_text: list[str]
    common_mistakes: list[str]
    uncertainty_notes: list[str]
    transitions: list[str]
    screen_guidance: dict
    sim_reference: dict
    schematic: dict

    def phase_index(self, phase_id: str) -> int:
        for i, p in enumerate(self.phases):
            if p.id == phase_id:
                return i
        return 0


class DefinitionError(ValueError):
    pass


def _check_condition(cond: Any, where: str) -> None:
    if cond is None:
        return
    if not isinstance(cond, dict):
        raise DefinitionError(f"{where}: condition must be an object")
    if "all" in cond or "any" in cond:
        items = cond.get("all", cond.get("any"))
        if not isinstance(items, list) or not items:
            raise DefinitionError(f"{where}: all/any needs a non-empty list")
        for c in items:
            _check_condition(c, where)
        return
    if "fact" not in cond or not any(k in cond for k in _OPS):
        raise DefinitionError(f"{where}: leaf condition needs 'fact' and an operator")


def parse_definition(data: dict) -> ManeuverDef:
    try:
        phases = [Phase(p["id"], p["name"], p["instruction"], p.get("why", ""), p.get("checkpoint", ""),
                        list(p.get("requires", [])), p.get("advance_when"), p.get("adapt_when"),
                        p.get("adapt_instruction", "")) for p in data["phases"]]
        m = ManeuverDef(
            data["id"], data["name"], data.get("category", ""), data["purpose"], data.get("preconditions"),
            list(data.get("precondition_text", [])), list(data.get("requires", [])), phases,
            data.get("abort_when"), dict(data.get("recovery", {})), list(data.get("exit_conditions_text", [])),
            list(data.get("common_mistakes", [])), list(data.get("uncertainty_notes", [])),
            list(data.get("transitions", [])), dict(data.get("screen_guidance", {"type": "none"})),
            dict(data.get("sim_reference", {})), dict(data.get("schematic", {})))
    except KeyError as exc:
        raise DefinitionError(f"missing key {exc}") from exc
    if not m.phases:
        raise DefinitionError(f"{m.id}: no phases")
    ids = [p.id for p in m.phases]
    if len(set(ids)) != len(ids):
        raise DefinitionError(f"{m.id}: duplicate phase ids")
    _check_condition(m.preconditions, f"{m.id}.preconditions")
    _check_condition(m.abort_when, f"{m.id}.abort_when")
    _check_condition(m.recovery.get("exit_when"), f"{m.id}.recovery.exit_when")
    if m.recovery.get("resume_phase") and m.recovery["resume_phase"] not in ids:
        raise DefinitionError(f"{m.id}: recovery resume_phase not a phase id")
    for p in m.phases:
        _check_condition(p.advance_when, f"{m.id}.{p.id}.advance_when")
        _check_condition(p.adapt_when, f"{m.id}.{p.id}.adapt_when")
    return m


def load_definitions(directory: Path = DEFINITIONS_DIR) -> dict[str, ManeuverDef]:
    defs: dict[str, ManeuverDef] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            m = parse_definition(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            log.error("Invalid maneuver definition %s: %s", path.name, exc)
            continue
        defs[m.id] = m
    return defs


ORDER = ["lead_pursuit", "lag_pursuit", "sustained_turn", "defensive_break", "scissors", "boom_and_zoom",
         "energy_recovery", "head_on_disengagement", "overshoot_recovery"]


def ordered_ids(defs: dict[str, ManeuverDef]) -> list[str]:
    return [i for i in ORDER if i in defs] + sorted(i for i in defs if i not in ORDER)


# ---------------------------------------------------------------- state machine

class ManeuverState(str, Enum):
    READY = "READY"
    ENTRY = "ENTRY"
    EXECUTION = "EXECUTION"
    ADAPTATION = "ADAPTATION"
    RECOVERY = "RECOVERY"
    COMPLETE = "COMPLETE"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class Transition:
    t: float
    from_state: str
    to_state: str
    phase: str
    reason: str


@dataclass
class ManeuverStatus:
    maneuver_id: str
    name: str
    state: ManeuverState
    phase_index: int
    phase_id: str
    phase_name: str
    phases: list[tuple[str, str]]
    instruction: str
    why: str
    checkpoint: str
    reason: str
    conditions: list[ConditionResult]
    missing: list[str]
    time_in_phase: float
    progress: float
    attempt: int
    guidance_type: str
    transitions: list[Transition] = field(default_factory=list)
    preconditions_met: Optional[bool] = None
    forced_start: bool = False

    @property
    def suspends_guidance(self) -> bool:
        return self.state in (ManeuverState.UNCERTAIN, ManeuverState.READY)


class ManeuverEngine:
    COMPLETE_HOLD_S = 4.0
    #: Missing observations must persist this long before guidance is suspended (avoids one-frame
    #: dropouts flickering the display). Transitions are frozen during the grace period.
    UNCERTAIN_GRACE_S = 0.4

    def __init__(self, definition: ManeuverDef, auto_start: bool = True) -> None:
        self.d = definition
        self.auto_start = auto_start
        self.attempt = 0
        self.transitions: list[Transition] = []
        self.reset()

    def reset(self) -> None:
        self.state = ManeuverState.READY
        self.phase_idx = 0
        self.phase_start = 0.0
        self.state_since = 0.0
        self._resume_state: Optional[ManeuverState] = None
        self._uncertain_since: Optional[float] = None
        self._holds: dict[str, float] = {}
        self._forced = False
        self._reason = "waiting for preconditions"
        self._started = False
        self._missing_since: Optional[float] = None

    # ---- controls ----------------------------------------------------------------
    def start(self, t: float, forced: bool = False) -> None:
        self.attempt += 1
        self._started = True
        self._forced = forced
        self.phase_idx = 0
        self.phase_start = t
        self._holds.clear()
        self._go(ManeuverState.ENTRY, t, "started by you" if forced else "preconditions observed")

    # ---- helpers -------------------------------------------------------------------
    def _go(self, state: ManeuverState, t: float, reason: str) -> None:
        if state is not self.state:
            self.transitions.append(Transition(t, self.state.value, state.value,
                                               self.d.phases[self.phase_idx].id, reason))
            self.transitions = self.transitions[-50:]
            self.state_since = t
        self.state = state
        self._reason = reason

    def _held(self, key: str, cond: Optional[dict], facts, t: float,
              details: Optional[list[ConditionResult]] = None) -> Optional[bool]:
        res = evaluate(cond, facts, details)
        if res is not True:
            self._holds.pop(key, None)
            return res
        hold = float(cond.get("hold_s", 0.0)) if cond else 0.0
        since = self._holds.setdefault(key, t)
        return True if t - since >= hold else None

    def _base_state(self) -> ManeuverState:
        return ManeuverState.ENTRY if self.phase_idx == 0 else ManeuverState.EXECUTION

    def _engine_facts(self, facts: dict[str, ObservedValue], t: float) -> dict[str, ObservedValue]:
        f = dict(facts)
        f["time_in_phase"] = ObservedValue(t - self.phase_start, 1.0, t, Provenance.INFERRED, "engine", "s")
        return f

    # ---- main update -----------------------------------------------------------------
    def update(self, facts: dict[str, ObservedValue], t: float) -> ManeuverStatus:
        raw_facts = facts
        facts = self._engine_facts(raw_facts, t)
        details: list[ConditionResult] = []
        d = self.d
        stale = facts.get("observations_stale")
        is_stale = bool(stale and stale.available and stale.value)

        # 1. Stale observations suspend everything, including READY.
        if is_stale:
            self._enter_uncertain(t, "observations are stale")
            return self._status(t, [], ["observations_stale"], None)
        if self.state is ManeuverState.UNCERTAIN and self._resume_state is ManeuverState.READY:
            self._uncertain_since = None
            self._go(ManeuverState.READY, t, "observations resumed")

        if self.state is ManeuverState.READY:
            pre = self._held("pre", d.preconditions, facts, t, details)
            if pre is True and self.auto_start:
                self.start(t)
                facts = self._engine_facts(raw_facts, t)
                details = []
            else:
                self._reason = ("preconditions not yet observed" if pre is not False
                                else "preconditions not met")
                return self._status(t, details, [], pre)

        if self.state is ManeuverState.COMPLETE:
            if self.auto_start and t - self.state_since >= self.COMPLETE_HOLD_S:
                self.reset()
            return self._status(t, [], [], None)

        # 2. Abort conditions are safety-relevant: checked even when target data is missing.
        if self.state is not ManeuverState.RECOVERY:
            if self._held("abort", d.abort_when, facts, t) is True:
                if self.state is ManeuverState.UNCERTAIN:
                    self._unfreeze(t)
                self._go(ManeuverState.RECOVERY, t, "abort condition observed")
                self._holds.pop("abort", None)
        if self.state is ManeuverState.RECOVERY:
            exit_cond = d.recovery.get("exit_when")
            if self._held("recovery_exit", exit_cond, facts, t, details) is True:
                self.phase_idx = d.phase_index(d.recovery.get("resume_phase", d.phases[0].id))
                self.phase_start = t
                self._holds.clear()
                self._go(self._base_state(), t, "recovery conditions met")
            return self._status(t, details, [], None)

        # 3. Required observations for the current phase.
        phase = d.phases[self.phase_idx]
        required = list(dict.fromkeys(d.requires + phase.requires))
        missing = [r for r in required if not usable(facts.get(r))]
        if missing:
            if self._missing_since is None:
                self._missing_since = t
            if self.state is not ManeuverState.UNCERTAIN and t - self._missing_since < self.UNCERTAIN_GRACE_S:
                return self._status(t, [], [], None)   # hold the current state, no transitions
            self._enter_uncertain(t, "missing: " + ", ".join(fact_label(m) for m in missing))
            return self._status(t, [], missing, None)
        self._missing_since = None
        if self.state is ManeuverState.UNCERTAIN:
            self._unfreeze(t)
            self._go(self._resume_state or self._base_state(), t, "required observations available again")
            facts = self._engine_facts(raw_facts, t)   # time_in_phase must reflect the unfrozen timer

        # 4. Adaptation and phase advancement.
        adapt = self._held(f"adapt{self.phase_idx}", phase.adapt_when, facts, t) if phase.adapt_when else None
        if adapt is True and self.state is not ManeuverState.ADAPTATION:
            self._go(ManeuverState.ADAPTATION, t, "observations diverge from the plan")
        elif self.state is ManeuverState.ADAPTATION and adapt is not True:
            if evaluate(phase.adapt_when, facts) is False:
                self._go(self._base_state(), t, "back within plan tolerance")

        adv = self._held(f"adv{self.phase_idx}", phase.advance_when, facts, t, details)
        if adv is True and self.state is not ManeuverState.ADAPTATION:
            if self.phase_idx + 1 >= len(d.phases):
                self._go(ManeuverState.COMPLETE, t, "exit conditions met")
            else:
                self.phase_idx += 1
                self.phase_start = t
                self._holds = {k: v for k, v in self._holds.items() if k == "abort"}  # keep the safety timer
                self._go(self._base_state(), t, f"checkpoint reached: {phase.checkpoint}")
                self._reason = f"entered phase '{d.phases[self.phase_idx].name}'"
            details = []
        return self._status(t, details, [], None)

    def _enter_uncertain(self, t: float, why: str) -> None:
        if self.state is not ManeuverState.UNCERTAIN:
            self._resume_state = self.state
            self._uncertain_since = t
            self._go(ManeuverState.UNCERTAIN, t, why)
        # Keep the abort timer: safety conditions keep accumulating while uncertain.
        abort = self._holds.get("abort")
        self._holds.clear()
        if abort is not None:
            self._holds["abort"] = abort

    def _unfreeze(self, t: float) -> None:
        """Shift the phase timer by the time spent UNCERTAIN so checkpoints don't advance blindly."""
        if self._uncertain_since is not None:
            self.phase_start += t - self._uncertain_since
        self._uncertain_since = None

    def _status(self, t, details, missing, pre) -> ManeuverStatus:
        d = self.d
        phase = d.phases[self.phase_idx]
        state = self.state
        if state is ManeuverState.READY:
            instr = "Waiting for this maneuver's preconditions: " + "; ".join(d.precondition_text)
            why = d.purpose
        elif state is ManeuverState.UNCERTAIN:
            instr = ("Observations are insufficient for this phase -- trajectory guidance suspended. "
                     f"Needed: {', '.join(fact_label(m) for m in missing)}.")
            why = "KAGE does not guess when required observations are missing or stale."
        elif state is ManeuverState.RECOVERY:
            instr = d.recovery.get("instruction", "Recover.")
            why = d.recovery.get("why", "")
        elif state is ManeuverState.ADAPTATION:
            instr = phase.adapt_instruction or phase.instruction
            why = phase.why
        elif state is ManeuverState.COMPLETE:
            nxt = ", ".join(d.transitions) or "none"
            instr = f"Maneuver complete. Possible follow-ups: {nxt}."
            why = "; ".join(d.exit_conditions_text)
        else:
            instr, why = phase.instruction, phase.why
        met = sum(1 for c in details if c.result is True)
        frac = met / len(details) if details else 0.0
        progress = 1.0 if state is ManeuverState.COMPLETE else (self.phase_idx + 0.5 * frac) / len(d.phases)
        return ManeuverStatus(
            d.id, d.name, state, self.phase_idx, phase.id, phase.name, [(p.id, p.name) for p in d.phases],
            instr, why, phase.checkpoint, self._reason, details, list(missing),
            max(0.0, t - self.phase_start) if self._started else 0.0, progress, self.attempt,
            d.screen_guidance.get("type", "none"), list(self.transitions[-8:]), pre, self._forced)


def recognize(defs: dict[str, ManeuverDef], facts: dict[str, ObservedValue], exclude: str = "") -> list[str]:
    """Maneuvers whose preconditions are currently satisfied (by observation, not guesses)."""
    out = []
    for mid in ordered_ids(defs):
        if mid == exclude:
            continue
        m = defs[mid]
        if m.preconditions and evaluate(m.preconditions, facts) is True:
            out.append(mid)
    return out
