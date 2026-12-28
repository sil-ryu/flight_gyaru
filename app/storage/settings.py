"""Application settings with safe persistence.

Settings are plain dataclasses serialised to JSON. Saving is atomic (write to a
temp file, fsync, ``os.replace``). Loading tolerates missing keys, unknown keys,
wrong types and corrupt files: bad values fall back to defaults and a corrupt
file is preserved as ``settings.json.corrupt`` for diagnosis.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, get_args, get_origin, get_type_hints

from app.common.logging_config import data_dir

log = logging.getLogger(__name__)

SETTINGS_VERSION = 1


@dataclass
class HudRegion:
    field: str                    # airspeed | altitude | heading | throttle
    rect: tuple[float, float, float, float]  # x, y, w, h normalised to frame size
    enabled: bool = True
    label: str = ""


def war_thunder_default_regions() -> list[HudRegion]:
    # Approximate positions of the top-left air HUD text block at 16:9.
    # These MUST be calibrated by the user: they vary with resolution, UI scale and game mode.
    return [
        HudRegion("airspeed", (0.005, 0.030, 0.110, 0.028), True, "IAS / SPD"),
        HudRegion("altitude", (0.005, 0.058, 0.110, 0.028), True, "ALT / H"),
        HudRegion("throttle", (0.005, 0.086, 0.110, 0.028), False, "Throttle"),
    ]


@dataclass
class CaptureSettings:
    mode: str = "monitor"            # monitor | window
    monitor_index: int = 1           # mss index; 1 = primary
    window_title: str = "War Thunder"
    capture_fps: float = 15.0
    max_width: int = 1280            # frames are downscaled to this width for processing


@dataclass
class ProcessingSettings:
    processing_fps: float = 12.0
    detector: str = "auto"           # auto | onnx | heuristic | none
    onnx_model_path: str = "models/aircraft.onnx"
    onnx_use_gpu: bool = True
    detector_conf_threshold: float = 0.35
    ocr_enabled: bool = True
    ocr_rate_hz: float = 4.0
    ocr_min_confidence: float = 0.5
    stale_after_s: float = 1.0
    aim_reference: tuple[float, float] = (0.5, 0.5)  # normalised; ASSUMED crosshair position
    # Normalised rects the detector ignores: your own aircraft in third-person view, minimap, kill feed...
    exclude_rects: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class HudSettings:
    regions: list[HudRegion] = field(default_factory=war_thunder_default_regions)
    speed_unit: str = "km/h"         # km/h | mph | kt  (used when OCR text has no unit)
    altitude_unit: str = "m"         # m | ft


@dataclass
class TrainingSettings:
    min_safe_speed_kmh: float = 280.0
    speed_loss_threshold_kmhps: float = 8.0
    teaching_lead_time_s: float = 0.5    # illustrative lead used in screen-space guidance
    auto_switch_maneuver: bool = False
    selected_maneuver: str = "lead_pursuit"
    learning_mode: bool = False


@dataclass
class SyntheticSettings:
    scenario: str = "lead_pursuit"
    telemetry: str = "ocr"           # ocr | simulator
    frame_rate: float = 15.0
    speed: float = 1.0
    width: int = 1280
    height: int = 720
    target_behavior: str = "scenario"  # scenario | straight | level_turn | weave | climbing_turn
    target_speed_kmh: float = 0.0      # 0 = scenario default
    target_turn_g: float = 0.0         # 0 = scenario default
    student_error: float = 0.35        # 0 = perfect student, 1 = sloppy
    seed: int = 7


@dataclass
class RecordingSettings:
    record_frames: bool = True
    frame_fps: float = 5.0
    frame_width: int = 960
    jpeg_quality: int = 80
    observation_hz: float = 5.0


@dataclass
class UiSettings:
    guidance_window: bool = False
    guidance_always_on_top: bool = True
    show_overlays: bool = True
    window_geometry: str = ""
    window_state: str = ""
    guidance_geometry: str = ""


@dataclass
class OverlaySettings:
    enabled: bool = False            # show the coaching overlay at start-up
    anchor: str = "top-center"       # where the panel docks inside the game area
    opacity: float = 0.9
    scale: float = 1.0
    margin_x: int = 24
    margin_y: int = 90               # below the game's own top-edge UI by default


@dataclass
class LlmSettings:
    enabled: bool = False            # local model only; disabled by default
    endpoint: str = "http://127.0.0.1:11434"
    model: str = "llama3.2"
    timeout_s: float = 6.0


@dataclass
class Settings:
    version: int = SETTINGS_VERSION
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    processing: ProcessingSettings = field(default_factory=ProcessingSettings)
    hud: HudSettings = field(default_factory=HudSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    synthetic: SyntheticSettings = field(default_factory=SyntheticSettings)
    recording: RecordingSettings = field(default_factory=RecordingSettings)
    ui: UiSettings = field(default_factory=UiSettings)
    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    llm: LlmSettings = field(default_factory=LlmSettings)

    def validate(self) -> "Settings":
        c, p = self.capture, self.processing
        c.capture_fps = _clamp(c.capture_fps, 1.0, 60.0)
        c.max_width = int(_clamp(c.max_width, 320, 3840))
        c.monitor_index = max(0, int(c.monitor_index))
        if c.mode not in ("monitor", "window"):
            c.mode = "monitor"
        p.processing_fps = _clamp(p.processing_fps, 1.0, 60.0)
        p.ocr_rate_hz = _clamp(p.ocr_rate_hz, 0.5, 15.0)
        p.stale_after_s = _clamp(p.stale_after_s, 0.2, 10.0)
        p.detector_conf_threshold = _clamp(p.detector_conf_threshold, 0.05, 0.95)
        p.ocr_min_confidence = _clamp(p.ocr_min_confidence, 0.1, 0.99)
        if p.detector not in ("auto", "onnx", "heuristic", "none"):
            p.detector = "auto"
        ax, ay = p.aim_reference
        p.aim_reference = (_clamp(ax, 0.0, 1.0), _clamp(ay, 0.0, 1.0))
        s = self.synthetic
        s.frame_rate = _clamp(s.frame_rate, 2.0, 60.0)
        s.speed = _clamp(s.speed, 0.1, 4.0)
        s.student_error = _clamp(s.student_error, 0.0, 1.0)
        if s.telemetry not in ("ocr", "simulator"):
            s.telemetry = "ocr"
        o = self.overlay
        o.opacity = _clamp(o.opacity, 0.3, 1.0)
        o.scale = _clamp(o.scale, 0.6, 2.5)
        o.margin_x = int(_clamp(o.margin_x, 0, 2000))
        o.margin_y = int(_clamp(o.margin_y, 0, 2000))
        if o.anchor not in ("top-left", "top-center", "top-right", "center-left", "center-right", "bottom-left",
                            "bottom-center", "bottom-right"):
            o.anchor = "top-center"
        self.recording.frame_fps = _clamp(self.recording.frame_fps, 0.5, 30.0)
        self.recording.jpeg_quality = int(_clamp(self.recording.jpeg_quality, 30, 95))
        self.hud.regions = [r for r in self.hud.regions if _valid_rect(r.rect)]
        p.exclude_rects = [tuple(r) for r in p.exclude_rects if _valid_rect(r)][:16]
        return self


def _clamp(v: float, lo: float, hi: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, v))


def _valid_rect(r) -> bool:
    try:
        x, y, w, h = (float(v) for v in r)
    except (TypeError, ValueError):
        return False
    return 0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1


# ---------------------------------------------------------------- (de)serialisation

def to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


def _coerce(tp: Any, value: Any, default: Any) -> Any:
    """Convert a JSON value to the annotated type; return default when impossible."""
    origin = get_origin(tp)
    try:
        if dataclasses.is_dataclass(tp):
            return from_dict(tp, value) if isinstance(value, dict) else default
        if origin is list:
            (item_tp,) = get_args(tp)
            if not isinstance(value, list):
                return default
            out = []
            for v in value:
                c = _coerce(item_tp, v, None)
                if c is not None:
                    out.append(c)
            return out
        if origin is tuple:
            args = get_args(tp)
            if not isinstance(value, (list, tuple)) or len(value) != len(args):
                return default
            return tuple(_coerce(a, v, d) for a, v, d in zip(args, value, default or [None] * len(args)))
        if tp is bool:
            return value if isinstance(value, bool) else default
        if tp is int:
            return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default
        if tp is float:
            return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default
        if tp is str:
            return value if isinstance(value, str) else default
    except (TypeError, ValueError):
        return default
    return value


def _field_default(f: dataclasses.Field) -> Any:
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f.default_factory()  # type: ignore[misc]
    return dataclasses.MISSING


def from_dict(cls: type, data: dict) -> Any:
    """Build ``cls`` from JSON data; returns None if a required field is missing or invalid."""
    hints = get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        default = _field_default(f)
        if f.name in data:
            val = _coerce(hints[f.name], data[f.name], None if default is dataclasses.MISSING else default)
        else:
            val = default
        if val is dataclasses.MISSING or (val is None and default is dataclasses.MISSING):
            return None
        kwargs[f.name] = val
    return cls(**kwargs)


# ---------------------------------------------------------------- store

class SettingsStore:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else data_dir() / "settings.json"

    def load(self) -> Settings:
        if not self.path.exists():
            return Settings().validate()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("settings root is not an object")
        except (OSError, ValueError) as exc:
            log.error("Settings file %s unreadable (%s); using defaults", self.path, exc)
            try:
                os.replace(self.path, self.path.with_suffix(".json.corrupt"))
            except OSError:
                pass
            return Settings().validate()
        settings = from_dict(Settings, data)
        settings.version = SETTINGS_VERSION
        return settings.validate()

    def save(self, settings: Settings) -> None:
        settings.validate()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(to_dict(settings), indent=2)
        fd, tmp = tempfile.mkstemp(prefix="settings.", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
