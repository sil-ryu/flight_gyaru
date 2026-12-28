"""Geometry for the instructional gunnery diagrams (pure functions; drawn by the UI).

All coordinates are in a normalised diagram space: x right, y down, 0..1. The
diagrams are illustrative and labelled as such in the UI.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LeadScene:
    shooter: tuple[float, float]
    target_now: tuple[float, float]       # target position at the moment of firing
    target_at_impact: tuple[float, float]
    target_current: tuple[float, float]   # animated target position at phase t
    shot_at_target: tuple[float, float]   # projectile aimed at target_now
    shot_at_lead: tuple[float, float]     # projectile aimed at the lead point
    progress: float                        # 0..1 through the flight time


def lead_scene(phase: float, crossing_deg: float = 90.0, target_speed: float = 0.35,
               projectile_speed: float = 1.2) -> LeadScene:
    """Animated lead triangle. ``phase`` in [0, 1) loops through one projectile flight."""
    shooter = (0.5, 0.92)
    target_now = (0.32, 0.25)
    dist = math.hypot(target_now[0] - shooter[0], target_now[1] - shooter[1])
    tof = dist / projectile_speed
    a = math.radians(crossing_deg)
    los = ((target_now[0] - shooter[0]) / dist, (target_now[1] - shooter[1]) / dist)
    # Target velocity: crossing component perpendicular to line of sight plus an along-LOS component.
    perp = (-los[1], los[0])
    if perp[0] < 0:
        perp = (-perp[0], -perp[1])
    tv = (target_speed * (math.sin(a) * perp[0] + math.cos(a) * los[0]),
          target_speed * (math.sin(a) * perp[1] + math.cos(a) * los[1]))
    impact = (target_now[0] + tv[0] * tof, target_now[1] + tv[1] * tof)
    p = max(0.0, min(1.0, phase))
    cur = (target_now[0] + tv[0] * tof * p, target_now[1] + tv[1] * tof * p)

    def along(dst):
        return (shooter[0] + (dst[0] - shooter[0]) * p, shooter[1] + (dst[1] - shooter[1]) * p)

    return LeadScene(shooter, target_now, impact, cur, along(target_now), along(impact), p)


def lead_vs_range(ranges_m: list[float], target_speed_kmh: float, projectile_speed_ms: float,
                  crossing_deg: float = 90.0) -> list[tuple[float, float]]:
    """(range, lead distance in metres) samples for the range/flight-time diagram."""
    vt = target_speed_kmh / 3.6 * math.sin(math.radians(crossing_deg))
    return [(r, vt * r / projectile_speed_ms) for r in ranges_m]
