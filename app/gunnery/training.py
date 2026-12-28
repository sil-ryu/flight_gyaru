"""Gunnery coach: lessons, a textbook lead calculator and replay-based burst review.

Nothing here computes a live firing solution from screen pixels. The lead
calculator works only on values *you* enter and states its simplifications.
Burst review classifies recorded "burst" marks qualitatively (aim behind /
ahead of the target's apparent motion) and says when it cannot tell.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    body: str
    diagram: str


LESSONS: list[Lesson] = [
    Lesson("why_lead", "Why moving targets need lead",
           "Bullets take time to reach the target. During that time the target keeps flying. If you aim "
           "directly at it, your bullets arrive where it *was*. Lead means aiming at the point where the target "
           "will be when the bullets arrive.\n\nThe animation shows a target crossing your view: the projectile "
           "fired at the target's current position passes behind it; the one fired at the lead point meets it.",
           "lead_triangle"),
    Lesson("crossing", "Motion across your view",
           "What matters for lead is how fast the target moves *across* your line of sight. A target flying "
           "straight away from you (or straight at you) needs almost no lead; the same target crossing at 90 "
           "degrees needs the most. On screen, crossing motion shows up as the target sliding sideways -- "
           "but remember that your own turn also moves the picture.",
           "crossing"),
    Lesson("range_tof", "Range and flight time",
           "Flight time grows with range, so lead grows with range too. Double the range and you roughly double "
           "the lead (more with drag and bullet drop). This is why long-range shots on crossing targets are "
           "low-percentage: small range errors become large lead errors. KAGE cannot measure range from the "
           "screen, so it never tells you the 'correct' lead in real time.",
           "range_tof"),
    Lesson("closure", "Closure and the firing opportunity",
           "When you are closing fast, range changes quickly, so the required lead changes during the burst. "
           "Low crossing angle and moderate closure give the longest stable firing opportunity. High crossing "
           "angle gives only a brief snapshot window.",
           "closure"),
    Lesson("bursts", "Short practice bursts",
           "Short bursts let you see where the rounds went and correct. Long bursts hide the error: you cannot "
           "tell whether you were behind, ahead, high or low. In practice sessions, fire short bursts and press "
           "'Mark burst' so the review can compare your aim with the target's apparent motion at that moment.",
           "bursts"),
    Lesson("review", "Reviewing shots behind or ahead",
           "If your tracers pass behind the target, you needed more lead; ahead of it, less. In review, KAGE "
           "shows where your aim reference was relative to the target's apparent motion when you marked a burst. "
           "It can say 'behind' with some confidence (always wrong on a crossing target) but cannot say whether "
           "an 'ahead' aim was the right amount without range and projectile data.",
           "review"),
]


@dataclass(frozen=True)
class LeadResult:
    time_of_flight_s: float
    crossing_speed_ms: float
    lead_distance_m: float
    lead_angle_deg: float
    lead_angle_mils: float
    assumptions: tuple[str, ...]


LEAD_ASSUMPTIONS = (
    "Projectile speed is constant (no drag) -- real rounds slow down, so real lead is larger",
    "No gravity drop and no shooter motion added to the projectile",
    "Target flies straight at constant speed during the flight time",
    "Range, target speed and angle are the values you entered, not measurements",
)


def textbook_lead(target_speed_kmh: float, crossing_angle_deg: float, range_m: float,
                  projectile_speed_ms: float) -> LeadResult:
    """First-order lead for a target crossing at ``crossing_angle_deg`` (90 = full deflection)."""
    if target_speed_kmh < 0 or range_m <= 0 or projectile_speed_ms <= 0:
        raise ValueError("speeds and range must be positive")
    vt = target_speed_kmh / 3.6
    cross = vt * math.sin(math.radians(crossing_angle_deg))
    tof = range_m / projectile_speed_ms
    lead_d = cross * tof
    ang = math.atan2(lead_d, range_m)
    return LeadResult(tof, cross, lead_d, math.degrees(ang), ang * 1000.0, LEAD_ASSUMPTIONS)


@dataclass(frozen=True)
class BurstReview:
    verdict: str          # behind | ahead | on_line | insufficient
    message: str
    lead_px: Optional[float]
    confidence: float


def analyze_burst(mark: dict, min_track_conf: float = 0.4, min_speed_px: float = 15.0) -> BurstReview:
    """Classify a recorded burst mark (payload written by the pipeline's ``mark('burst')``)."""
    tgt, vel, aim = mark.get("target"), mark.get("target_velocity"), mark.get("aim")
    conf = float(mark.get("track_conf") or 0.0)
    if not tgt or not vel or not aim or conf < min_track_conf:
        return BurstReview("insufficient", "No reliable target track at the moment of the burst -- cannot review it.",
                           None, 0.0)
    vx, vy = vel
    spd = math.hypot(vx, vy)
    if spd < min_speed_px:
        return BurstReview("insufficient", "The target was barely moving on screen, so lead direction is undefined "
                           "(it may be flying straight toward or away from you).", None, conf * 0.5)
    dx, dy = vx / spd, vy / spd
    lead = (aim[0] - tgt[0]) * dx + (aim[1] - tgt[1]) * dy
    size = mark.get("frame_size") or (1280, 720)
    tol = 0.006 * size[0]
    if lead < -tol:
        return BurstReview("behind", "Your aim was behind the target's apparent motion: these rounds most likely "
                           "passed behind it. Pull more lead.", lead, conf)
    if lead > tol:
        return BurstReview("ahead", "Your aim was ahead of the target's apparent motion (lead applied). Whether "
                           "the amount was right depends on range, which the screen does not reveal -- check where "
                           "the tracers went.", lead, conf * 0.7)
    return BurstReview("on_line", "Your aim was on the target itself (no lead). On a crossing target this misses "
                       "behind; on a straight-away target it can be correct.", lead, conf * 0.8)
