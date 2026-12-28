"""Core data types shared across capture, perception, tactics, training and UI.

Every value that reaches the tactical layer is wrapped in an ``ObservedValue``
carrying a confidence, a timestamp and a provenance tag, so downstream code can
always tell a measured value from an inferred, assumed, declared or simulated
one -- and can refuse to act on values that are unavailable.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class Provenance(str, Enum):
    MEASURED = "measured"        # read directly from the frame (OCR, detector)
    INFERRED = "inferred"        # derived from several measurements over time
    ASSUMED = "assumed"          # configuration-based assumption (e.g. aim point)
    DECLARED = "declared"        # stated by the user (e.g. "threat behind me")
    SIMULATED = "simulated"      # ground truth from the synthetic simulator
    UNAVAILABLE = "unavailable"  # no trustworthy value


@dataclass(frozen=True)
class ObservedValue:
    value: Any
    confidence: float
    timestamp: float
    provenance: Provenance
    source: str = ""
    unit: str = ""
    note: str = ""

    @property
    def available(self) -> bool:
        return self.provenance is not Provenance.UNAVAILABLE and self.value is not None

    def age(self, now: float) -> float:
        return max(0.0, now - self.timestamp)

    @staticmethod
    def unavailable(timestamp: float, source: str = "", note: str = "", unit: str = "") -> "ObservedValue":
        return ObservedValue(None, 0.0, timestamp, Provenance.UNAVAILABLE, source, unit, note)

    def to_dict(self) -> dict:
        v = self.value
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float):
            v = round(v, 4)
        return {"value": v, "confidence": round(float(self.confidence), 3), "t": round(self.timestamp, 3),
                "provenance": self.provenance.value, "source": self.source, "unit": self.unit, "note": self.note}


# A "fact" is just an observed value consumed by the tactical layer.
Fact = ObservedValue


class SourceKind(str, Enum):
    LIVE = "live"              # live screen capture
    SIMULATION = "simulation"  # synthetic scenario (explicitly a simulation)
    REPLAY = "replay"          # recorded session frames
    VIDEO = "video"            # external recorded footage


@dataclass
class Frame:
    image: np.ndarray            # BGR uint8
    timestamp: float             # source clock (seconds); monotonic for live capture
    captured_at: float           # time.monotonic() when the frame entered the system
    frame_id: int
    source_kind: SourceKind
    truth: Any = None            # SimTruth for synthetic frames, None otherwise
    hud_regions: Any = None      # optional per-source HUD region override
    mask_rects: Any = None       # optional pixel rects the detector must ignore (source UI elements)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]  # x, y, w, h in pixels
    confidence: float
    timestamp: float
    label: str = "aircraft"
    detector: str = ""

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0


@dataclass(frozen=True)
class TrackSnapshot:
    track_id: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    velocity: tuple[float, float]       # px/s, image space (INFERRED)
    velocity_confidence: float
    confidence: float                   # overall tracking confidence
    detection_confidence: float
    first_seen: float
    last_seen: float
    hits: int
    misses: int
    confirmed: bool
    history: tuple[tuple[float, float, float, float], ...]  # (t, cx, cy, size)
    affiliation: str = "unknown"        # never assumed to be an enemy

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen


@dataclass
class ObservedState:
    timestamp: float
    frame_size: tuple[int, int]
    source_kind: SourceKind
    tracks: list[TrackSnapshot]
    primary_track_id: Optional[int]
    aim_reference: tuple[float, float]           # pixels
    hud: dict[str, ObservedValue]
    facts: dict[str, ObservedValue]
    stale: bool = False
    staleness_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    def fact(self, name: str) -> ObservedValue:
        f = self.facts.get(name)
        return f if f is not None else ObservedValue.unavailable(self.timestamp, note="not computed")

    @property
    def primary_track(self) -> Optional[TrackSnapshot]:
        for t in self.tracks:
            if t.track_id == self.primary_track_id:
                return t
        return None


class Severity(str, Enum):
    INFO = "info"
    GUIDANCE = "guidance"
    CAUTION = "caution"
    WARNING = "warning"


@dataclass(frozen=True)
class Recommendation:
    rule_id: str
    action: str
    reason: str
    evidence: tuple[str, ...]
    confidence: float
    missing: tuple[str, ...] = ()
    invalidated_by: tuple[str, ...] = ()
    severity: Severity = Severity.GUIDANCE
    priority: int = 50
    suggested_maneuver: Optional[str] = None

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "action": self.action, "reason": self.reason,
                "evidence": list(self.evidence), "confidence": round(self.confidence, 3),
                "missing": list(self.missing), "invalidated_by": list(self.invalidated_by),
                "severity": self.severity.value, "suggested_maneuver": self.suggested_maneuver}


def now() -> float:
    return time.monotonic()
