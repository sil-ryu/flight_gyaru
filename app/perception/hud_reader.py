"""HUD reading: configurable regions -> OCR -> validated, timestamped values.

Parsing is deliberately strict. A value is only reported when the OCR text
contains a single plausible number, the OCR engine is confident, and the value
is consistent with recent readings. Otherwise the field is reported as
UNAVAILABLE with a note explaining why -- a guess is never presented as fact.

OCR runs on its own worker thread at a throttled rate (default 4 Hz), so it
never stalls the frame pipeline; the pipeline always uses the latest result
together with its age.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from app.common.models import ObservedValue, Provenance

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldSpec:
    unit: str
    lo: float
    hi: float
    max_rate: float      # max plausible change per second in canonical units
    slack: float         # tolerance added to rate check
    integer: bool = True


FIELD_SPECS: dict[str, FieldSpec] = {
    "airspeed": FieldSpec("km/h", 0.0, 1500.0, 80.0, 25.0),
    "altitude": FieldSpec("m", 0.0, 15000.0, 220.0, 40.0),
    "heading": FieldSpec("deg", 0.0, 360.0, 1e9, 0.0),
    "throttle": FieldSpec("%", 0.0, 130.0, 1e9, 0.0),
}

_UNIT_PATTERNS = [
    (re.compile(r"km\s*/?\s*h|kph|kmh"), "km/h"),
    (re.compile(r"mph"), "mph"),
    (re.compile(r"\bkts?\b|knots?|\bkn\b"), "kt"),
    (re.compile(r"\bft\b|feet|(?<=\d)ft"), "ft"),
    (re.compile(r"\bm\b|(?<=\d)m\b"), "m"),
]
_TO_CANONICAL = {"km/h": 1.0, "mph": 1.609344, "kt": 1.852, "m": 1.0, "ft": 0.3048, "%": 1.0, "deg": 1.0}
_CONFUSIONS = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "i": "1",
                             "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2"})
# Thousands groups: "1,250" / "1.250" / "1 250" (space only after 1-2 leading digits, so "412 380" stays
# two numbers).
_NUMBER = re.compile(r"(?<![\d.,])(\d{1,3}(?:[,.]\d{3})+|\d{1,2}(?: \d{3})+|\d+(?:\.\d+)?)(?![\d])")


def _normalise_tokens(text: str) -> tuple[str, int]:
    """Fix common OCR digit confusions inside mostly-numeric tokens.

    Returns the normalised text and the number of substitutions made.
    """
    subs = 0
    out = []
    for tok in text.split():
        digits = sum(c.isdigit() for c in tok)
        confusable = sum(c in "OoDIl|iSsBZz" for c in tok)
        if digits >= 1 and (digits + confusable) / len(tok) >= 0.75:
            new = tok.translate(_CONFUSIONS)
            subs += sum(a != b for a, b in zip(tok, new))
            tok = new
        out.append(tok)
    return " ".join(out), subs


def parse_hud_value(field: str, text: str, ocr_conf: float, timestamp: float,
                    default_unit: Optional[str] = None, prev: Optional[ObservedValue] = None,
                    min_conf: float = 0.5, confirm: Optional[tuple[float, float]] = None) -> ObservedValue:
    """Parse one OCR line into a validated value.

    ``prev`` is the last *accepted* reading (continuity anchor). ``confirm`` is the
    previous raw candidate (value, timestamp): a jump away from ``prev`` is accepted
    only when the previous raw reading agrees with it -- two consistent readings
    re-anchor the field, a single outlier does not.
    """
    spec = FIELD_SPECS.get(field)
    src = f"ocr:{field}"
    if spec is None:
        return ObservedValue.unavailable(timestamp, src, f"unknown field '{field}'")
    raw = text or ""
    if not raw.strip():
        return ObservedValue.unavailable(timestamp, src, "no text recognised", spec.unit)
    printable = "".join(c for c in raw if 32 <= ord(c) < 127)
    junk_ratio = 1.0 - len(printable) / max(1, len(raw))
    norm, subs = _normalise_tokens(printable)
    numbers = [m.group(1) for m in _NUMBER.finditer(norm)]
    if not numbers:
        return ObservedValue.unavailable(timestamp, src, f"no number in '{raw}'", spec.unit)
    quality = 1.0
    if len(set(numbers)) > 1:
        quality *= 0.6
    token = max(numbers, key=len)
    if re.fullmatch(r"\d{1,3}(?:[,. ]\d{3})+", token):
        value = float(re.sub(r"[,. ]", "", token))
    else:
        value = float(token)
    quality *= max(0.0, 1.0 - 0.15 * subs) * (1.0 - junk_ratio)

    unit = None
    lowered = norm.lower()
    for pat, u in _UNIT_PATTERNS:
        if pat.search(lowered):
            unit = u
            break
    if field == "throttle":
        unit = "%"
    elif field == "heading":
        unit = "deg"
    if unit is None:
        unit = default_unit or spec.unit
    if field == "airspeed" and unit in ("m", "ft"):
        unit = default_unit or spec.unit   # stray letter, not a unit
    if field == "altitude" and unit in ("km/h", "mph", "kt"):
        unit = default_unit or spec.unit
    value *= _TO_CANONICAL.get(unit, 1.0)

    if not (spec.lo <= value <= spec.hi):
        return ObservedValue.unavailable(timestamp, src, f"implausible value {value:.0f} {spec.unit} from '{raw}'",
                                         spec.unit)
    note = f"'{raw.strip()}'"

    def consistent(ref: float, ref_t: float) -> bool:
        dt = max(0.05, timestamp - ref_t)
        return abs(value - ref) <= spec.max_rate * dt + spec.slack

    if prev is not None and prev.available and spec.max_rate < 1e8 and timestamp - prev.timestamp < 3.0:
        if not consistent(float(prev.value), prev.timestamp):
            if confirm is not None and 0 < timestamp - confirm[1] < 1.5 and consistent(*confirm):
                quality *= 0.9
                note += " (re-anchored: two consistent readings)"
            else:
                quality *= 0.35
                note += f" (jump from {float(prev.value):.0f} rejected as implausible)"
    conf = float(np.clip(ocr_conf * quality, 0.0, 1.0))
    if conf < min_conf:
        return ObservedValue.unavailable(timestamp, src, f"OCR uncertain (conf {conf:.2f}) {note}", spec.unit)
    return ObservedValue(value, conf, timestamp, Provenance.MEASURED, src, spec.unit, note)


# ---------------------------------------------------------------- OCR engines

class OcrEngine(ABC):
    name = "ocr"

    @abstractmethod
    def recognize_line(self, image: np.ndarray) -> tuple[str, float]:
        ...


class RapidOcrEngine(OcrEngine):
    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # optional dependency
        # ONNX Runtime defaults to one spinning thread per core, which starves the UI and capture threads.
        # Two threads are plenty for single-line recognition (~20 ms per HUD field).
        self._engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

    def recognize_line(self, image: np.ndarray) -> tuple[str, float]:
        result, _ = self._engine(image, use_det=False, use_cls=False, use_rec=True)
        if not result:
            return "", 0.0
        text, conf = result[0][0], float(result[0][1])
        return text, conf


OCR_LINE_HEIGHT = 48   # recogniser's native input height; 40 px dropped repeated digits ("442" -> "42")


def prepare_crop(crop: np.ndarray) -> np.ndarray:
    """Normalise a HUD crop to the recogniser's line height (slightly widened) and pad it."""
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    h = crop.shape[0]
    if h != OCR_LINE_HEIGHT:
        s = OCR_LINE_HEIGHT / max(1, h)
        interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s * 1.15)), OCR_LINE_HEIGHT), interpolation=interp)
    border = [int(v) for v in np.median(crop.reshape(-1, 3), axis=0)]
    return cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=border)


def region_pixels(rect: Sequence[float], frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    px, py = int(round(x * frame_w)), int(round(y * frame_h))
    pw, ph = max(4, int(round(w * frame_w))), max(4, int(round(h * frame_h)))
    px, py = min(max(0, px), frame_w - 1), min(max(0, py), frame_h - 1)
    return px, py, min(pw, frame_w - px), min(ph, frame_h - py)


# ---------------------------------------------------------------- reader

class HudReader:
    """Asynchronous, rate-limited HUD OCR with per-field validation."""

    def __init__(self, rate_hz: float = 4.0, min_conf: float = 0.5, speed_unit: str = "km/h",
                 altitude_unit: str = "m", enabled: bool = True, engine: Optional[OcrEngine] = None) -> None:
        self.rate_hz = rate_hz
        self.min_conf = min_conf
        self.default_units = {"airspeed": speed_unit, "altitude": altitude_unit}
        self.enabled = enabled
        self._engine = engine
        self.engine_status = "ready" if engine else ("not loaded" if enabled else "disabled")
        self._values: dict[str, ObservedValue] = {}
        self._accepted: dict[str, ObservedValue] = {}      # continuity anchors
        self._raw: dict[str, tuple[float, float]] = {}     # last raw candidate per field
        self._lock = threading.Lock()
        self._job: Optional[tuple] = None
        self._job_event = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_submit = 0.0
        self.last_ocr_ms = 0.0

    # ---- engine lifecycle -----------------------------------------------------
    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="hud-ocr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._job_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(3.0)

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        self.engine_status = "loading OCR model..."
        try:
            t0 = time.perf_counter()
            self._engine = RapidOcrEngine()
            self.engine_status = "ready"
            log.info("OCR engine loaded in %.1fs", time.perf_counter() - t0)
            return True
        except ImportError:
            self.engine_status = "unavailable: rapidocr_onnxruntime not installed"
        except Exception as exc:  # noqa: BLE001
            self.engine_status = f"unavailable: {exc}"
        log.warning("HUD OCR %s", self.engine_status)
        self.enabled = False
        return False

    # ---- pipeline interface ----------------------------------------------------
    def submit(self, image: np.ndarray, regions, timestamp: float) -> bool:
        """Queue a frame for OCR if the worker is idle and the rate allows. Non-blocking."""
        if not self.enabled or not regions:
            return False
        now = time.monotonic()
        if now - self._last_submit < 1.0 / self.rate_hz or self._job is not None:
            return False
        h, w = image.shape[:2]
        crops = []
        for r in regions:
            if not r.enabled:
                continue
            x, y, cw, ch = region_pixels(r.rect, w, h)
            crops.append((r.field, image[y:y + ch, x:x + cw].copy()))
        if not crops:
            return False
        self._last_submit = now
        self._job = (crops, timestamp)
        self._job_event.set()
        return True

    def latest(self) -> dict[str, ObservedValue]:
        with self._lock:
            return dict(self._values)

    def reset(self) -> None:
        with self._lock:
            self._values.clear()
            self._accepted.clear()
            self._raw.clear()

    def read_sync(self, image: np.ndarray, regions, timestamp: float) -> dict[str, ObservedValue]:
        """Synchronous read (calibration "test OCR", tests)."""
        if not self._ensure_engine():
            return {r.field: ObservedValue.unavailable(timestamp, f"ocr:{r.field}", self.engine_status)
                    for r in regions}
        h, w = image.shape[:2]
        crops = []
        for r in regions:
            if r.enabled:
                x, y, cw, ch = region_pixels(r.rect, w, h)
                crops.append((r.field, image[y:y + ch, x:x + cw].copy()))
        return self._process(crops, timestamp)

    def _process(self, crops, timestamp: float) -> dict[str, ObservedValue]:
        out = {}
        t0 = time.perf_counter()
        for field, crop in crops:
            try:
                text, conf = self._engine.recognize_line(prepare_crop(crop))
            except Exception as exc:  # noqa: BLE001
                out[field] = ObservedValue.unavailable(timestamp, f"ocr:{field}", f"OCR error: {exc}")
                continue
            unit = self.default_units.get(field)
            v = parse_hud_value(field, text, conf, timestamp, unit, self._accepted.get(field), self.min_conf,
                                self._raw.get(field))
            raw = parse_hud_value(field, text, 1.0, timestamp, unit, None, 0.0)   # unvalidated candidate
            if raw.available:
                self._raw[field] = (float(raw.value), timestamp)
            if v.available:
                self._accepted[field] = v
            out[field] = v
        self.last_ocr_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._values.update(out)
        return out

    def _worker(self) -> None:
        if not self._ensure_engine():
            return
        while not self._stop.is_set():
            if not self._job_event.wait(0.2):
                continue
            self._job_event.clear()
            job = self._job
            if job is None:
                continue
            try:
                self._process(*job)
            except Exception:  # noqa: BLE001
                log.exception("HUD OCR job failed")
            finally:
                self._job = None
