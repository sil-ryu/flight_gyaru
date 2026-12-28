"""Confidence propagation helpers.

Rules: a conclusion is never more confident than the weakest evidence it needs
(``combine`` = min), confidence decays with evidence age, and anything below
``MIN_USABLE`` is treated as missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional

from app.common.models import ObservedState, ObservedValue

MIN_USABLE = 0.3


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


def level(conf: float) -> ConfidenceLevel:
    if conf >= 0.7:
        return ConfidenceLevel.HIGH
    if conf >= 0.45:
        return ConfidenceLevel.MEDIUM
    if conf >= MIN_USABLE:
        return ConfidenceLevel.LOW
    return ConfidenceLevel.NONE


def decay(conf: float, age: float, half_life: float = 2.0) -> float:
    if age <= 0:
        return conf
    return conf * 0.5 ** (age / half_life)


def combine(*confs: float) -> float:
    vals = [c for c in confs if c is not None]
    return min(vals) if vals else 0.0


def usable(v: Optional[ObservedValue], min_conf: float = MIN_USABLE) -> bool:
    return v is not None and v.available and v.confidence >= min_conf


@dataclass
class ConfidenceReport:
    overall: float
    level: ConfidenceLevel
    tracking: float
    telemetry: float
    stale: bool
    missing: list[str] = field(default_factory=list)
    low_confidence: list[str] = field(default_factory=list)


KEY_FACTS = ("target_tracked", "target_offset", "target_apparent_speed", "target_expansion_rate",
             "airspeed", "altitude", "airspeed_trend")


def assess(state: ObservedState, keys: Iterable[str] = KEY_FACTS) -> ConfidenceReport:
    missing, low = [], []
    for k in keys:
        f = state.facts.get(k)
        if f is None or not f.available:
            missing.append(k)
        elif f.confidence < MIN_USABLE:
            low.append(k)
    tr = state.facts.get("target_tracked")
    tracking = tr.confidence if (tr is not None and tr.available and tr.value) else 0.0
    tele = [state.facts[k].confidence for k in ("airspeed", "altitude") if usable(state.facts.get(k), 0.0)]
    telemetry = sum(tele) / 2.0 if tele else 0.0
    if state.stale:
        overall = 0.0
    else:
        overall = 0.6 * tracking + 0.4 * telemetry
    return ConfidenceReport(overall, level(overall), tracking, telemetry, state.stale, missing, low)
