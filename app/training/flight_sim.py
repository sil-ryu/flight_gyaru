"""Point-mass flight model and maneuver controllers for SYNTHETIC training scenarios.

This is a deliberately simple, game-agnostic model (lift vector + thrust/drag,
roll-rate and load-factor limits). It exists to generate plausible training
trajectories and camera frames when War Thunder is not running. It is not a
model of any real aircraft or of War Thunder's flight model.

World axes: x east, y north, z up (metres). Velocities in m/s.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

G = 9.81
UP = np.array([0.0, 0.0, 1.0])


def norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class AircraftState:
    p: np.ndarray
    v: np.ndarray
    roll: float = 0.0
    n: float = 1.0

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.v))

    @property
    def forward(self) -> np.ndarray:
        return norm(self.v)

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(forward, body-up, body-right) unit vectors."""
        f = self.forward
        r = UP - float(UP @ f) * f
        if np.linalg.norm(r) < 1e-3:
            r = np.array([0.0, 1.0, 0.0]) - float(f[1]) * f
        r = norm(r)
        right = np.cross(f, r)
        up = math.cos(self.roll) * r + math.sin(self.roll) * right
        right_b = np.cross(f, up)
        return f, up, right_b

    def level_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(forward, world-up perpendicular to forward, level right)."""
        f = self.forward
        r = norm(UP - float(UP @ f) * f)
        return f, r, np.cross(f, r)

    @property
    def heading_deg(self) -> float:
        return math.degrees(math.atan2(self.v[0], self.v[1])) % 360.0

    def copy(self) -> "AircraftState":
        return AircraftState(self.p.copy(), self.v.copy(), self.roll, self.n)


def make_state(pos, heading_deg: float, pitch_deg: float, speed_kmh: float) -> AircraftState:
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    s = speed_kmh / 3.6
    v = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)]) * s
    return AircraftState(np.array(pos, dtype=float), v)


@dataclass
class FlightModel:
    thrust: float = 9.0          # m/s^2 at full throttle
    k0: float = 3.8e-4           # parasitic drag coefficient (per m)
    ki: float = 3750.0           # induced drag coefficient
    stall_speed: float = 42.0    # m/s at 1 g
    n_limit: float = 7.0
    roll_rate: float = math.radians(150)
    n_rate: float = 8.0

    def n_max(self, v: float) -> float:
        return min(self.n_limit, (v / self.stall_speed) ** 2)

    def sustained_n(self, v: float, throttle: float = 1.0) -> float:
        excess = self.thrust * throttle - self.k0 * v * v
        return max(1.0, v * math.sqrt(max(0.0, excess) / self.ki))

    def step(self, s: AircraftState, lift_cmd: np.ndarray, throttle: float, dt: float) -> None:
        f, r, right = s.level_axes()
        a = lift_cmd - float(lift_cmd @ f) * f
        amag = float(np.linalg.norm(a))
        if amag > 0.3 * G:
            roll_des = math.atan2(float(a @ right), float(a @ r))
        else:
            roll_des = s.roll
        err = wrap(roll_des - s.roll)
        s.roll = wrap(s.roll + max(-self.roll_rate * dt, min(self.roll_rate * dt, err)))
        err = abs(wrap(roll_des - s.roll))
        v = max(1.0, s.speed)
        n_des = min(self.n_max(v), amag / G * max(0.0, math.cos(err)))
        s.n += max(-self.n_rate * dt, min(self.n_rate * dt, n_des - s.n))
        _, up, _ = s.axes()
        along = self.thrust * throttle - self.k0 * v * v - self.ki * s.n * s.n / (v * v)
        acc = s.n * G * up - G * UP + f * along
        s.v = s.v + acc * dt
        s.p = s.p + s.v * dt
        if s.p[2] < 30.0:  # keep synthetic aircraft above the ground
            s.p[2] = 30.0
            s.v[2] = max(0.0, s.v[2])


# ---------------------------------------------------------------- controllers

def gravity_comp(s: AircraftState) -> np.ndarray:
    f = s.forward
    return G * (UP - float(UP @ f) * f)


def steer_to(s: AircraftState, direction: np.ndarray, gain: float = 2.5, max_g: float = 99.0) -> np.ndarray:
    """Lift command turning the velocity vector toward ``direction`` (optionally g-limited)."""
    f = s.forward
    d = norm(direction)
    err = d - float(d @ f) * f
    if float(d @ f) < 0:
        e = np.linalg.norm(err)
        err = err / e if e > 1e-6 else gravity_comp(s) / G
    cmd = gain * s.speed * err + gravity_comp(s)
    mag = float(np.linalg.norm(cmd))
    return cmd * (max_g * G / mag) if mag > max_g * G else cmd


def direction_from(heading_deg: float, pitch_deg: float) -> np.ndarray:
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    return np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])


def level_turn(s: AircraftState, n: float, direction: int) -> np.ndarray:
    """Coordinated level turn at load factor n; direction +1 right, -1 left."""
    f, r, right = s.level_axes()
    horiz = G * math.sqrt(max(0.0, n * n - 1.0))
    # Hold altitude: vertical component compensates for any climb/sink.
    return horiz * direction * right + gravity_comp(s) - 0.4 * s.v[2] * r


class Controller:
    """Returns (lift command vector, throttle) for one aircraft."""

    def command(self, t: float, me: AircraftState, other: Optional[AircraftState]) -> tuple[np.ndarray, float]:
        raise NotImplementedError

    def clone(self) -> "Controller":
        return copy.deepcopy(self)


class Pursuit(Controller):
    """lead > 0: lead pursuit, 0: pure pursuit, < 0: lag pursuit."""

    def __init__(self, lead: float = 1.0, throttle: float = 1.0, gain: float = 2.5, max_g: float = 99.0):
        self.lead, self.throttle, self.gain, self.max_g = lead, throttle, gain, max_g

    def aim_point(self, me: AircraftState, other: AircraftState) -> np.ndarray:
        rng = float(np.linalg.norm(other.p - me.p))
        tl = min(2.0, max(0.3, rng / 600.0))
        return other.p + other.v * self.lead * tl

    def command(self, t, me, other):
        if other is None:
            return gravity_comp(me), self.throttle
        return steer_to(me, self.aim_point(me, other) - me.p, self.gain, self.max_g), self.throttle


class Straight(Controller):
    def __init__(self, throttle: float = 1.0):
        self.throttle = throttle

    def command(self, t, me, other):
        return gravity_comp(me) - 0.4 * me.v[2] * UP, self.throttle


class LevelTurn(Controller):
    def __init__(self, g: float = 3.0, direction: int = -1, throttle: float = 1.0):
        self.g, self.direction, self.throttle = g, direction, throttle

    def command(self, t, me, other):
        return level_turn(me, self.g, self.direction), self.throttle


class Weave(Controller):
    def __init__(self, g: float = 3.0, period: float = 6.0, throttle: float = 1.0):
        self.g, self.period, self.throttle = g, period, throttle

    def command(self, t, me, other):
        d = 1 if math.sin(2 * math.pi * t / self.period) >= 0 else -1
        return level_turn(me, self.g, d), self.throttle


class ClimbingTurn(Controller):
    def __init__(self, g: float = 2.5, direction: int = -1, climb: float = 0.6):
        self.g, self.direction, self.climb = g, direction, climb

    def command(self, t, me, other):
        f, r, right = me.level_axes()
        return G * self.g * (self.direction * right * 0.8 + r * (0.6 + self.climb * 0.2)), 1.0


class ThreatBreak(Controller):
    """Target flies straight, then breaks hard when the opponent gets close."""

    def __init__(self, trigger_range: float = 650.0, g: float = 4.5, direction: int = -1):
        self.trigger, self.g, self.direction = trigger_range, g, direction
        self.broken = False

    def command(self, t, me, other):
        if other is not None and np.linalg.norm(other.p - me.p) < self.trigger:
            self.broken = True
        if self.broken:
            return level_turn(me, self.g, self.direction), 1.0
        return gravity_comp(me), 1.0


class ScissorPartner(Controller):
    def __init__(self, period: float = 7.0, g: float = 3.5):
        self.period, self.g = period, g

    def command(self, t, me, other):
        d = 1 if math.sin(2 * math.pi * t / self.period + 0.5) >= 0 else -1
        return level_turn(me, self.g, d), 0.85


class SustainedTurn(Controller):
    """Ideal: the load factor the model can sustain at the current speed."""

    def __init__(self, direction: int = -1, overpull: float = 0.0, correct_after: float = 1e9):
        self.direction, self.overpull, self.correct_after = direction, overpull, correct_after
        self.model = FlightModel()

    def command(self, t, me, other):
        n = self.model.sustained_n(me.speed)
        if t < self.correct_after:
            n *= 1.0 + self.overpull
        return level_turn(me, n, self.direction), 1.0


class Break(Controller):
    """Hard turn toward the attacker; once it is ahead, settle into lag on it."""

    def __init__(self, g: float = 6.0, delay: float = 0.0):
        self.g, self.delay = g, delay
        self.direction = 0
        self.countering = False

    def command(self, t, me, other):
        if other is None or t < self.delay:
            return gravity_comp(me), 1.0
        rel = other.p - me.p
        f, r, right = me.level_axes()
        if self.direction == 0:
            self.direction = 1 if float(rel @ right) > 0 else -1
        # Once the attacker is no longer behind (it overshot), reverse toward it and settle in lag.
        if float(norm(rel) @ f) > -0.1:
            self.countering = True
        if self.countering:
            return Pursuit(-0.4, max_g=self.g).command(t, me, other)
        return level_turn(me, self.g, self.direction), 1.0


class Scissors(Controller):
    """Reverse toward the opponent each time it crosses; stay slower."""

    def __init__(self, g: float = 4.0):
        self.g = g
        self.direction = 0

    def command(self, t, me, other):
        if other is None:
            return gravity_comp(me), 0.7
        f, r, right = me.level_axes()
        side = 1 if float((other.p - me.p) @ right) > 0 else -1
        self.direction = side
        if float(norm(other.p - me.p) @ f) > 0.85:
            return Pursuit(-0.3).command(t, me, other)[0], 0.7
        return level_turn(me, self.g, self.direction), 0.7


class BoomZoom(Controller):
    def __init__(self, pass_range: float = 220.0, zoom_pitch: float = 35.0):
        self.pass_range, self.zoom_pitch = pass_range, zoom_pitch
        self.mode = "dive"
        self.heading = None

    def command(self, t, me, other):
        if other is not None and self.mode == "dive":
            rel = other.p - me.p
            if np.linalg.norm(rel) < self.pass_range or float(norm(rel) @ me.forward) < 0.2:
                self.mode = "zoom"
                self.heading = me.heading_deg
            else:
                return Pursuit(0.7, gain=1.8).command(t, me, other)
        if self.mode == "zoom":
            return steer_to(me, direction_from(self.heading or me.heading_deg, self.zoom_pitch), 1.5), 1.0
        return gravity_comp(me), 1.0


class EnergyRecovery(Controller):
    def __init__(self, dive_deg: float = -7.0):
        self.dive = dive_deg
        self.heading = None

    def command(self, t, me, other):
        if self.heading is None:
            self.heading = me.heading_deg
        pitch = self.dive if me.p[2] > 300 else 0.0
        return steer_to(me, direction_from(self.heading, pitch), 0.8), 1.0


class HeadOn(Controller):
    def __init__(self, offset_deg: float = 28.0):
        self.offset = offset_deg
        self.mode = "offset"
        self.heading = None

    def command(self, t, me, other):
        if other is not None and self.mode == "offset":
            rel = other.p - me.p
            if float(norm(rel) @ me.forward) < 0.0 or np.linalg.norm(rel) < 120:
                self.mode = "extend"
                self.heading = me.heading_deg
            else:
                bearing = math.degrees(math.atan2(rel[0], rel[1]))
                return steer_to(me, direction_from(bearing + self.offset, 0.0), 1.5), 1.0
        if self.mode == "extend":
            return steer_to(me, direction_from(self.heading, 0.0), 1.0), 1.0
        return gravity_comp(me), 1.0


class YoYo(Controller):
    def __init__(self, climb_deg: float = 30.0, duration: float = 3.5):
        self.climb, self.duration = climb_deg, duration
        self.mode = "pursue"
        self.t0 = None

    def command(self, t, me, other):
        if other is None:
            return gravity_comp(me), 1.0
        rel = other.p - me.p
        rng = float(np.linalg.norm(rel))
        closure = -float(rel @ (other.v - me.v)) / max(1.0, rng)
        if self.mode == "pursue" and closure > 40.0 and rng < 900:
            self.mode, self.t0 = "yoyo", t
        if self.mode == "yoyo":
            if t - self.t0 > self.duration:
                self.mode = "lag"
            else:
                return steer_to(me, direction_from(other.heading_deg, self.climb), 1.8), 0.6
        if self.mode == "lag":
            return Pursuit(-0.6).command(t, me, other)
        return Pursuit(0.8).command(t, me, other)


class Student(Controller):
    """Wraps an ideal controller with imperfect, lagged, oscillating inputs."""

    def __init__(self, ideal: Controller, error: float, seed: int = 0):
        self.ideal, self.error = ideal, error
        rng = np.random.default_rng(seed)
        self.phase = float(rng.uniform(0, 2 * math.pi))
        self.freq = float(rng.uniform(0.35, 0.6))
        self._cmd: Optional[np.ndarray] = None

    def command(self, t, me, other):
        cmd, thr = self.ideal.command(t, me, other)
        f, r, right = me.level_axes()
        wobble = self.error * G * 1.6 * math.sin(self.freq * 2 * math.pi * t + self.phase)
        cmd = cmd + wobble * right
        tau = 0.12 + 0.7 * self.error
        if self._cmd is None:
            self._cmd = cmd
        self._cmd = self._cmd + (cmd - self._cmd) * min(1.0, 0.05 / tau)
        return self._cmd, thr


def make_controller(spec: dict) -> Controller:
    kind = spec.get("controller", "straight")
    p = {k: v for k, v in spec.items() if k != "controller"}
    table = {
        "pursuit": Pursuit, "straight": Straight, "level_turn": LevelTurn, "weave": Weave,
        "climbing_turn": ClimbingTurn, "threat_break": ThreatBreak, "scissor_partner": ScissorPartner,
        "sustained_turn": SustainedTurn, "break": Break, "scissors": Scissors, "boom_zoom": BoomZoom,
        "energy_recovery": EnergyRecovery, "head_on": HeadOn, "yoyo": YoYo,
    }
    if kind not in table:
        raise ValueError(f"unknown controller '{kind}'")
    return table[kind](**p)


@dataclass
class Agent:
    state: AircraftState
    controller: Controller
    trail: list = field(default_factory=list)


def predict_path(model: FlightModel, me: AircraftState, other: Optional[AircraftState], my_ctrl: Controller,
                 other_ctrl: Optional[Controller], t0: float, horizon: float = 6.0, dt: float = 0.2
                 ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Forward-simulate both aircraft from their current states (copies)."""
    a, b = me.copy(), other.copy() if other is not None else None
    ca, cb = my_ctrl.clone(), other_ctrl.clone() if other_ctrl is not None else None
    pa, pb = [a.p.copy()], [b.p.copy()] if b is not None else []
    t = t0
    for _ in range(int(horizon / dt)):
        la, ta = ca.command(t, a, b)
        if b is not None and cb is not None:
            lb, tb = cb.command(t, b, a)
            model.step(b, lb, tb, dt)
            pb.append(b.p.copy())
        model.step(a, la, ta, dt)
        pa.append(a.p.copy())
        t += dt
    return pa, pb
