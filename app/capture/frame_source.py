"""Frame-source abstraction and the latest-frame hand-off slot.

All frame producers (live screen capture, synthetic simulator, session replay,
video files) run on their own thread and push frames into a ``LatestFrameSlot``.
The slot holds exactly one frame: if the consumer falls behind, older frames are
overwritten (and counted as dropped) so latency can never grow without bound.
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.common.models import Frame, SourceKind

log = logging.getLogger(__name__)


class LatestFrameSlot:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Optional[Frame] = None
        self._seq = 0
        self.put_count = 0
        self.dropped = 0

    def put(self, frame: Frame) -> None:
        with self._cond:
            if self._frame is not None:
                self.dropped += 1  # previous frame was never consumed
            self._frame = frame
            self._seq += 1
            self.put_count += 1
            self._cond.notify_all()

    def take(self, timeout: Optional[float] = None) -> Optional[Frame]:
        """Return the newest unconsumed frame, waiting up to ``timeout`` seconds."""
        with self._cond:
            if self._frame is None:
                self._cond.wait(timeout)
            frame, self._frame = self._frame, None
            return frame

    def clear(self) -> None:
        with self._cond:
            self._frame = None


class SourceState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING = "waiting"          # e.g. target window minimised / not found
    ERROR = "error"
    FINISHED = "finished"        # replay / video reached its end
    STOPPED = "stopped"


@dataclass
class SourceStatus:
    state: SourceState
    message: str = ""
    fps: float = 0.0
    frames: int = 0
    errors: int = 0
    resolution: tuple[int, int] = (0, 0)
    position: float = 0.0        # replay/video position (s)
    duration: float = 0.0


class FrameSource(ABC):
    """Base class for threaded frame producers."""

    kind: SourceKind = SourceKind.LIVE
    #: Live sources go stale when they stop producing; recorded/simulated ones only pause.
    is_live: bool = False
    name: str = "source"

    def __init__(self) -> None:
        self._slot: Optional[LatestFrameSlot] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._step = threading.Event()
        self._lock = threading.Lock()
        self._status = SourceStatus(SourceState.IDLE)
        self._frame_id = 0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0

    # ---- lifecycle --------------------------------------------------------------
    def start(self, slot: LatestFrameSlot) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._slot = slot
        self._stop.clear()
        self._paused.clear()
        self._set_state(SourceState.STARTING)
        self._thread = threading.Thread(target=self._run_guarded, name=f"src-{self.name}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._paused.clear()
        self._step.set()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.warning("Source thread %s did not stop within %.1fs", self.name, timeout)
        self._set_state(SourceState.STOPPED)

    def pause(self) -> None:
        self._paused.set()
        self._set_state(SourceState.PAUSED)

    def resume(self) -> None:
        self._paused.clear()
        self._set_state(SourceState.RUNNING)

    def step(self) -> None:
        """Advance one frame while paused (supported by simulated/recorded sources)."""
        self._step.set()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> SourceStatus:
        with self._lock:
            s = self._status
            return SourceStatus(s.state, s.message, s.fps, s.frames, s.errors, s.resolution, s.position, s.duration)

    # ---- helpers for subclasses ----------------------------------------------------
    def _set_state(self, state: SourceState, message: str = "") -> None:
        with self._lock:
            if self._status.state is not state or self._status.message != message:
                if state in (SourceState.ERROR, SourceState.WAITING):
                    log.warning("%s: %s %s", self.name, state.value, message)
            self._status.state = state
            self._status.message = message

    def _update_status(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)

    def _emit(self, frame: Frame) -> None:
        self._fps_n += 1
        t = time.monotonic()
        dt = t - self._fps_t0
        with self._lock:
            self._status.frames += 1
            self._status.resolution = frame.size
            if dt >= 1.0:
                self._status.fps = self._fps_n / dt
                self._fps_t0, self._fps_n = t, 0
        assert self._slot is not None
        self._slot.put(frame)

    def _next_id(self) -> int:
        self._frame_id += 1
        return self._frame_id

    def _wait_if_paused(self) -> bool:
        """Block while paused. Returns True if a single step was requested."""
        while self._paused.is_set() and not self._stop.is_set():
            if self._step.wait(0.1):
                self._step.clear()
                return True
        return False

    def _run_guarded(self) -> None:
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 - report any producer failure to the UI
            log.exception("Frame source %s crashed", self.name)
            self._set_state(SourceState.ERROR, f"source crashed: {exc}")

    @abstractmethod
    def _run(self) -> None:
        ...
