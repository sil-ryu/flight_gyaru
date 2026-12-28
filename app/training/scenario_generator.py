"""Synthetic training scenarios: simulated world, camera renderer and frame source.

Every frame produced here is a SIMULATION. The renderer draws an ordinary
camera image (sky, terrain, aircraft silhouette, HUD text, crosshair) which is
then analysed by the *same* perception pipeline used for live capture, so the
detector, tracker and OCR are genuinely exercised. Ground truth travels with
each frame (``Frame.truth``) for the top-down diagram and for scoring tracking
quality -- it is never fed to the detector.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from app.capture.frame_source import FrameSource, SourceState
from app.common.models import Frame, SourceKind
from app.storage.settings import HudRegion
from app.training.flight_sim import (Agent, AircraftState, Controller, FlightModel, Student, make_controller,
                                     make_state, norm, predict_path)

log = logging.getLogger(__name__)


@dataclass
class ScenarioSpec:
    id: str
    title: str
    maneuver_id: str
    description: str
    own: dict                          # pos, heading, pitch, speed_kmh
    target: Optional[dict]             # range, bearing, rel_alt, rel_heading, pitch, speed_kmh
    target_controller: dict
    student_controller: dict           # ideal behaviour; wrapped in Student with error
    duration_s: float = 40.0
    notes: str = ""


SCENARIOS: dict[str, ScenarioSpec] = {s.id: s for s in [
    ScenarioSpec("lead_pursuit", "Lead pursuit on a turning target", "lead_pursuit",
                 "A target ahead and to the right turns left across your view. Practise pulling lead.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 430},
                 {"range": 900, "bearing": 22, "rel_alt": 20, "rel_heading": -75, "speed_kmh": 380},
                 {"controller": "level_turn", "g": 2.2, "direction": -1},
                 {"controller": "pursuit", "lead": 1.0}, 40.0),
    ScenarioSpec("lag_pursuit", "Lag pursuit behind a turning target", "lag_pursuit",
                 "Follow a target in a steady turn without cutting inside it.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 440},
                 {"range": 700, "bearing": 12, "rel_alt": 0, "rel_heading": -35, "speed_kmh": 400},
                 {"controller": "level_turn", "g": 2.8, "direction": -1},
                 {"controller": "pursuit", "lead": -0.8}, 40.0),
    ScenarioSpec("sustained_turn", "Sustained turn (speed discipline)", "sustained_turn",
                 "Hold a level turn. The simulated student over-pulls at first, then corrects.",
                 {"pos": (0, 0, 2500), "heading": 0, "pitch": 0, "speed_kmh": 460}, None, {},
                 {"controller": "sustained_turn", "direction": -1, "overpull": 0.45, "correct_after": 9.0}, 30.0),
    ScenarioSpec("defensive_break", "Defensive break against an attacker behind", "defensive_break",
                 "An attacker closes from behind. Break toward it and make it overshoot.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 420},
                 {"range": 650, "bearing": 195, "rel_alt": 30, "rel_heading": 5, "speed_kmh": 560},
                 {"controller": "pursuit", "lead": 0.6, "gain": 1.6, "max_g": 3.0},
                 {"controller": "break", "g": 6.0, "delay": 1.5}, 28.0),
    ScenarioSpec("scissors", "Flat scissors", "scissors",
                 "Close alongside an opponent that keeps reversing. Reverse as it crosses and stay slower.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 380},
                 {"range": 260, "bearing": 18, "rel_alt": 0, "rel_heading": -20, "speed_kmh": 390},
                 {"controller": "scissor_partner", "period": 7.0, "g": 3.5},
                 {"controller": "scissors", "g": 4.0}, 40.0),
    ScenarioSpec("boom_and_zoom", "Boom and zoom from altitude", "boom_and_zoom",
                 "You are 1200 m above a target. Dive, make one fast pass, and zoom back up.",
                 {"pos": (0, 0, 3200), "heading": 0, "pitch": -5, "speed_kmh": 460},
                 {"range": 2300, "bearing": 6, "rel_alt": -1200, "rel_heading": 150, "speed_kmh": 330},
                 {"controller": "straight"},
                 {"controller": "boom_zoom", "pass_range": 220.0, "zoom_pitch": 35.0}, 35.0),
    ScenarioSpec("energy_recovery", "Energy recovery after a slow fight", "energy_recovery",
                 "You are slow and climbing. Unload, dive gently, and rebuild speed.",
                 {"pos": (0, 0, 2400), "heading": 0, "pitch": 12, "speed_kmh": 250}, None, {},
                 {"controller": "energy_recovery", "dive_deg": -7.0}, 30.0),
    ScenarioSpec("head_on_disengagement", "Head-on disengagement", "head_on_disengagement",
                 "A target approaches nose-to-nose. Offset, pass, and extend.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 450},
                 {"range": 2600, "bearing": 1.5, "rel_alt": 10, "rel_heading": 180, "speed_kmh": 450},
                 {"controller": "pursuit", "lead": 0.0, "gain": 0.6},
                 {"controller": "head_on", "offset_deg": 28.0}, 26.0),
    ScenarioSpec("overshoot_recovery", "Overshoot recovery (high yo-yo)", "overshoot_recovery",
                 "You approach a slower target much too fast as it breaks. Go out of plane and come back in lag.",
                 {"pos": (0, 0, 2000), "heading": 0, "pitch": 0, "speed_kmh": 580},
                 {"range": 650, "bearing": 6, "rel_alt": 0, "rel_heading": -10, "speed_kmh": 360},
                 {"controller": "threat_break", "trigger_range": 520.0, "g": 4.5, "direction": -1},
                 {"controller": "yoyo", "climb_deg": 30.0, "duration": 3.5}, 30.0),
]}

def load_scenario_file(path) -> ScenarioSpec:
    """Load a custom scenario (JSON with the ScenarioSpec fields; see tests/data/example_scenario.json)."""
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("own",):
        if "pos" in data[key]:
            data[key]["pos"] = tuple(data[key]["pos"])
    spec = ScenarioSpec(**data)
    make_controller(spec.student_controller)   # validate controller names early
    if spec.target is not None:
        make_controller(spec.target_controller)
    return spec


def register_scenario(spec: ScenarioSpec) -> None:
    SCENARIOS[spec.id] = spec


TARGET_BEHAVIORS = {
    "straight": {"controller": "straight"},
    "level_turn": {"controller": "level_turn", "g": 3.0, "direction": -1},
    "weave": {"controller": "weave", "g": 3.0, "period": 6.0},
    "climbing_turn": {"controller": "climbing_turn", "g": 2.5, "direction": -1},
}


# ---------------------------------------------------------------- truth

@dataclass
class SimTruth:
    t: float
    scenario_id: str
    own: AircraftState
    target: Optional[AircraftState]
    own_trail: list
    target_trail: list
    reference_path: list               # recommended own path (selected maneuver's ideal controller)
    reference_target_path: list
    target_bbox: Optional[tuple[float, float, float, float]]
    range_m: Optional[float]
    telemetry: dict                    # airspeed km/h, altitude m, heading deg
    declared: dict                     # simulated stand-ins for user declarations
    reference_maneuver: str = ""


# ---------------------------------------------------------------- renderer

def _aircraft_model() -> list[np.ndarray]:
    """Simple silhouette polygons in body axes (forward, right, up), metres."""
    return [
        np.array([[6.0, -0.45, 0.0], [6.0, 0.45, 0.0], [-5.0, 0.3, 0.0], [-5.0, -0.3, 0.0]]),        # fuselage (plan)
        np.array([[6.0, 0.0, -0.5], [6.0, 0.0, 0.5], [-5.0, 0.0, 0.3], [-5.0, 0.0, -0.3]]),          # fuselage (side)
        np.array([[1.2, -5.6, 0.0], [1.2, 5.6, 0.0], [-0.8, 5.4, 0.0], [-0.8, -5.4, 0.0]]),          # wings
        np.array([[-3.8, -2.0, 0.0], [-3.8, 2.0, 0.0], [-5.0, 2.0, 0.0], [-5.0, -2.0, 0.0]]),        # tailplane
        np.array([[-3.6, 0.0, 0.0], [-5.0, 0.0, 1.8], [-5.2, 0.0, 1.8], [-5.2, 0.0, 0.0]]),          # fin
    ]


class Renderer:
    SKY_ZENITH = np.array([196, 140, 80], np.float32)     # BGR
    SKY_HORIZON = np.array([222, 212, 198], np.float32)
    GROUND = np.array([70, 96, 82], np.float32)

    def __init__(self, width: int = 1280, height: int = 720, fov_deg: float = 75.0, seed: int = 7) -> None:
        self.w, self.h = width, height
        self.f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        gw, gh = width // 4, height // 4
        us = (np.arange(gw) + 0.5) * (width / gw)
        vs = (np.arange(gh) + 0.5) * (height / gh)
        U, V = np.meshgrid(us, vs)
        self._cx = ((U - width / 2.0) / self.f).astype(np.float32)
        self._cy = (-(V - height / 2.0) / self.f).astype(np.float32)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 2.2, (height * 2, width * 2))
        # Saturating uint8 add/subtract of a pre-generated noise texture is ~30x faster than float math.
        self._noise_pos = np.repeat(np.clip(noise, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        self._noise_neg = np.repeat(np.clip(-noise, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        self._model = _aircraft_model()
        self.font_scale = 0.62 * width / 1280.0
        self.line_h = int(round(26 * height / 720.0))
        self.hud_fields = [("airspeed", "SPD"), ("altitude", "ALT"), ("heading", "HDG")]

    def hud_regions(self) -> list[HudRegion]:
        regions = []
        for i, (field, label) in enumerate(self.hud_fields):
            y_base = self.line_h * (i + 1) + 8
            regions.append(HudRegion(field, (0.002, (y_base - self.line_h * 0.85) / self.h, 0.17,
                                             (self.line_h * 1.1) / self.h), True, label))
        return regions

    def mask_rects(self) -> list[tuple[int, int, int, int]]:
        hud_h = self.line_h * (len(self.hud_fields) + 1) + 10
        return [(0, 0, int(0.2 * self.w), hud_h), (self.w - 190, self.h - 40, 190, 40)]

    def project(self, own: AircraftState, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f, up, right = own.axes()
        rel = pts - own.p
        z = rel @ f
        x = rel @ right
        y = rel @ up
        valid = z > 1.0
        zz = np.where(valid, z, 1.0)
        u = self.w / 2.0 + self.f * x / zz
        v = self.h / 2.0 - self.f * y / zz
        return np.stack([u, v], 1), valid

    def _background(self, own: AircraftState) -> np.ndarray:
        f, up, right = (a.astype(np.float32) for a in own.axes())
        d = self._cx[..., None] * right + self._cy[..., None] * up + f
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        dz = d[..., 2]
        sky_t = np.clip(dz * 2.2, 0, 1)[..., None]
        sky = self.SKY_HORIZON * (1 - sky_t) + self.SKY_ZENITH * sky_t
        # Ground: intersect rays with the z = 0 plane for a field texture, then fade into haze.
        dist = np.float32(own.p[2]) / -np.minimum(dz, -1e-3)
        gx = np.float32(own.p[0]) + d[..., 0] * dist
        gy = np.float32(own.p[1]) + d[..., 1] * dist
        tex = 0.5 + 0.25 * np.sin(gx / 900.0) * np.sin(gy / 1300.0) + 0.25 * np.sin((gx + gy) / 2100.0)
        haze = np.clip(dist / 25000.0, 0, 1)[..., None]
        ground = self.GROUND * (0.88 + 0.24 * tex[..., None]) * (1 - haze) + self.SKY_HORIZON * 0.92 * haze
        img = np.where((dz >= 0)[..., None], sky, ground).astype(np.uint8)
        return cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def _draw_aircraft(self, img: np.ndarray, own: AircraftState, tgt: AircraftState
                       ) -> Optional[tuple[float, float, float, float]]:
        f, up, right = tgt.axes()
        basis = np.stack([f, right, up], 0)
        boxes = []
        polys = []
        for poly in self._model:
            world = tgt.p + poly @ basis
            uv, valid = self.project(own, world)
            if not valid.all():
                continue
            polys.append(uv)
            boxes.append(uv)
        if not boxes:
            return None
        allp = np.concatenate(boxes)
        x0, y0 = allp.min(0)
        x1, y1 = allp.max(0)
        if x1 < 0 or y1 < 0 or x0 >= self.w or y0 >= self.h:
            return None
        color = (48, 50, 56)
        if max(x1 - x0, y1 - y0) < 3.0:
            c = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 2, color, -1, cv2.LINE_AA)
            x0, y0, x1, y1 = c[0] - 2, c[1] - 2, c[0] + 2, c[1] + 2
        else:
            for uv in polys:
                cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], color, cv2.LINE_AA, shift=4)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(self.w - 1.0, x1), min(self.h - 1.0, y1)
        return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))

    def render(self, own: AircraftState, targets: list[AircraftState], telemetry: dict, t: float
               ) -> tuple[np.ndarray, list]:
        img = self._background(own)
        ox = int(t * 37) % self.w
        oy = int(t * 23) % self.h
        cv2.add(img, self._noise_pos[oy:oy + self.h, ox:ox + self.w], dst=img)
        cv2.subtract(img, self._noise_neg[oy:oy + self.h, ox:ox + self.w], dst=img)
        bboxes = [self._draw_aircraft(img, own, tg) for tg in targets]
        # HUD text (white with dark outline), similar in spirit to a game HUD.
        vals = {"airspeed": f"SPD {telemetry['airspeed']:.0f} km/h", "altitude": f"ALT {telemetry['altitude']:.0f} m",
                "heading": f"HDG {telemetry['heading']:03.0f}"}
        for i, (field, _label) in enumerate(self.hud_fields):
            org = (8, self.line_h * (i + 1) + 8)
            cv2.putText(img, vals[field], org, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(img, vals[field], org, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (245, 245, 245), 1, cv2.LINE_AA)
        cx, cy = self.w // 2, self.h // 2
        cv2.circle(img, (cx, cy), 14, (235, 235, 235), 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(img, (cx + dx * 20, cy + dy * 20), (cx + dx * 30, cy + dy * 30), (235, 235, 235), 1)
        cv2.putText(img, "SIMULATION", (self.w - 180, self.h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (40, 40, 200), 2, cv2.LINE_AA)
        return img, bboxes


# ---------------------------------------------------------------- world

class SyntheticWorld:
    PHYSICS_DT = 1.0 / 60.0

    def __init__(self, spec: ScenarioSpec, student_error: float = 0.35, seed: int = 7,
                 target_behavior: str = "scenario", target_speed_kmh: float = 0.0, target_turn_g: float = 0.0,
                 width: int = 1280, height: int = 720) -> None:
        self.spec = spec
        self.model = FlightModel()
        self.t = 0.0
        o = spec.own
        own = make_state(o["pos"], o["heading"], o.get("pitch", 0.0), o["speed_kmh"])
        ideal = make_controller(spec.student_controller)
        self.own = Agent(own, Student(ideal, student_error, seed) if student_error > 0 else ideal)
        self.target: Optional[Agent] = None
        if spec.target is not None:
            tg = spec.target
            brg = math.radians(o["heading"] + tg["bearing"])
            pos = np.array(o["pos"], float) + np.array([math.sin(brg) * tg["range"], math.cos(brg) * tg["range"],
                                                        tg["rel_alt"]])
            speed = target_speed_kmh if target_speed_kmh > 0 else tg["speed_kmh"]
            ts = make_state(pos, o["heading"] + tg["rel_heading"], tg.get("pitch", 0.0), speed)
            ctrl_spec = dict(spec.target_controller)
            if target_behavior != "scenario" and target_behavior in TARGET_BEHAVIORS:
                ctrl_spec = dict(TARGET_BEHAVIORS[target_behavior])
            if target_turn_g > 0 and "g" in ctrl_spec:
                ctrl_spec["g"] = target_turn_g
            self.target = Agent(ts, make_controller(ctrl_spec))
        self.renderer = Renderer(width, height, seed=seed)
        self.own_trail: deque = deque(maxlen=80)
        self.target_trail: deque = deque(maxlen=80)
        self._trail_t = -1.0
        self.reference_ctrl: Controller = make_controller(spec.student_controller)
        self.reference_maneuver = spec.maneuver_id
        self._ref_cache: tuple[list, list] = ([], [])
        self._ref_t = -1.0

    def set_reference(self, maneuver_id: str, sim_reference: dict) -> None:
        """Use the selected maneuver's ideal controller for the recommended path."""
        if not sim_reference:
            return
        try:
            self.reference_ctrl = make_controller(sim_reference)
            self.reference_maneuver = maneuver_id
            self._ref_t = -1.0
        except ValueError as exc:
            log.warning("No simulator reference for %s: %s", maneuver_id, exc)

    def step(self, dt: float) -> None:
        n = max(1, int(round(dt / self.PHYSICS_DT)))
        h = dt / n
        for _ in range(n):
            tgt = self.target.state if self.target else None
            lift, thr = self.own.controller.command(self.t, self.own.state, tgt)
            if self.target:
                tl, tt = self.target.controller.command(self.t, self.target.state, self.own.state)
                self.model.step(self.target.state, tl, tt, h)
            self.model.step(self.own.state, lift, thr, h)
            self.t += h
        if self.t - self._trail_t >= 0.2:
            self._trail_t = self.t
            self.own_trail.append(self.own.state.p.copy())
            if self.target:
                self.target_trail.append(self.target.state.p.copy())

    def telemetry(self) -> dict:
        s = self.own.state
        return {"airspeed": s.speed * 3.6, "altitude": float(s.p[2]), "heading": s.heading_deg}

    def declared(self) -> dict:
        out = {"declared_threat_behind": False, "declared_altitude_advantage": False}
        if self.target:
            own, tg = self.own.state, self.target.state
            rel = tg.p - own.p
            rng = float(np.linalg.norm(rel))
            behind = float(norm(rel) @ own.forward) < -0.2
            pointing = float(tg.forward @ norm(-rel)) > 0.7
            out["declared_threat_behind"] = bool(behind and pointing and rng < 1500)
            out["declared_altitude_advantage"] = bool(own.p[2] - tg.p[2] > 300)
        return out

    def reference_path(self) -> tuple[list, list]:
        if self.t - self._ref_t >= 0.3 or self._ref_t < 0:
            self._ref_t = self.t
            tgt = self.target.state if self.target else None
            tctrl = self.target.controller if self.target else None
            self._ref_cache = predict_path(self.model, self.own.state, tgt, self.reference_ctrl, tctrl, self.t)
        return self._ref_cache

    def render(self) -> tuple[np.ndarray, SimTruth]:
        tele = self.telemetry()
        targets = [self.target.state] if self.target else []
        img, boxes = self.renderer.render(self.own.state, targets, tele, self.t)
        ref, ref_t = self.reference_path()
        rng = float(np.linalg.norm(self.target.state.p - self.own.state.p)) if self.target else None
        truth = SimTruth(self.t, self.spec.id, self.own.state.copy(),
                         self.target.state.copy() if self.target else None,
                         list(self.own_trail), list(self.target_trail), ref, ref_t,
                         boxes[0] if boxes else None, rng, tele, self.declared(), self.reference_maneuver)
        return img, truth

    @property
    def finished(self) -> bool:
        return self.t >= self.spec.duration_s


class SyntheticSource(FrameSource):
    """Runs a SyntheticWorld in real time (x speed) and emits rendered frames."""

    kind = SourceKind.SIMULATION
    is_live = False

    def __init__(self, scenario_id: str, frame_rate: float = 15.0, speed: float = 1.0, loop: bool = True,
                 **world_kwargs) -> None:
        super().__init__()
        if scenario_id not in SCENARIOS:
            raise ValueError(f"unknown scenario '{scenario_id}'")
        self.scenario_id = scenario_id
        self.frame_rate = frame_rate
        self.speed = speed
        self.loop = loop
        self.world_kwargs = world_kwargs
        self.name = f"sim-{scenario_id}"
        self.world = SyntheticWorld(SCENARIOS[scenario_id], **world_kwargs)
        self.render_ms = 0.0
        self.restarts = 0
        self._pending_reference: Optional[tuple[str, dict]] = None
        self._last_reference: Optional[tuple[str, dict]] = None

    def set_reference(self, maneuver_id: str, sim_reference: dict) -> None:
        self._pending_reference = (maneuver_id, sim_reference)

    def _restart(self) -> None:
        self.world = SyntheticWorld(SCENARIOS[self.scenario_id], **self.world_kwargs)
        self.restarts += 1
        if self._pending_reference is None and self._last_reference is not None:
            self._pending_reference = self._last_reference

    def _produce(self) -> None:
        if self._pending_reference:
            self.world.set_reference(*self._pending_reference)
            self._last_reference = self._pending_reference
            self._pending_reference = None
        t0 = time.perf_counter()
        img, truth = self.world.render()
        self.render_ms = (time.perf_counter() - t0) * 1000.0
        self._update_status(position=self.world.t, duration=self.world.spec.duration_s)
        r = self.world.renderer
        self._emit(Frame(img, self.world.t, time.monotonic(), self._next_id(), SourceKind.SIMULATION, truth,
                         r.hud_regions(), r.mask_rects()))

    def _run(self) -> None:
        self._set_state(SourceState.RUNNING)
        dt = 1.0 / self.frame_rate
        self._produce()
        next_t = time.monotonic()
        while not self._stop.is_set():
            if self._paused.is_set():
                if self._wait_if_paused():
                    self.world.step(dt)
                    self._produce()
                next_t = time.monotonic()
                continue
            if self.world.finished:
                if not self.loop:
                    self._set_state(SourceState.FINISHED, "scenario complete")
                    while not self._stop.is_set() and self.world.finished:
                        time.sleep(0.1)
                    continue
                self._restart()
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.02, next_t - now))
                continue
            next_t = max(next_t + dt / self.speed, now - 0.5)
            self.world.step(dt)
            self._produce()
