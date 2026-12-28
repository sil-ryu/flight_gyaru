"""Replay sources: recorded session frames and external video files.

Both feed frames through the normal pipeline (detector, tracker, OCR, engine),
so replay analysis works the same way for KAGE recordings and for gameplay
footage recorded with other tools (e.g. an .mp4 from a screen recorder).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2

from app.capture.frame_source import FrameSource, SourceState
from app.capture.screen_capture import downscale
from app.common.models import Frame, SourceKind
from app.storage.session_store import SessionStore

log = logging.getLogger(__name__)


class _TimedPlayback(FrameSource):
    """Shared pacing / pause / step / seek logic for recorded media."""

    is_live = False

    def __init__(self, speed: float = 1.0, loop: bool = False) -> None:
        super().__init__()
        self.speed = speed
        self.loop = loop
        self._seek_to: Optional[float] = None

    def seek(self, t: float) -> None:
        self._seek_to = t

    # subclasses implement
    def _open(self) -> None: ...
    def _close(self) -> None: ...
    def _read(self) -> Optional[tuple[float, "cv2.Mat"]]: ...
    def _seek(self, t: float) -> None: ...

    def _run(self) -> None:
        try:
            self._open()
        except Exception as exc:  # noqa: BLE001
            self._set_state(SourceState.ERROR, f"cannot open media: {exc}")
            return
        self._set_state(SourceState.RUNNING)
        wall0 = media0 = None
        try:
            while not self._stop.is_set():
                stepping = False
                if self._paused.is_set():
                    stepping = self._wait_if_paused()
                    if not stepping:
                        continue
                    wall0 = None
                if self._seek_to is not None:
                    self._seek(self._seek_to)
                    self._seek_to = None
                    wall0 = None
                item = self._read()
                if item is None:
                    if self.loop:
                        self._seek(0.0)
                        wall0 = None
                        continue
                    self._set_state(SourceState.FINISHED, "end of recording")
                    while not self._stop.is_set() and self._seek_to is None:
                        time.sleep(0.1)
                    if self._seek_to is not None:
                        self._set_state(SourceState.RUNNING)
                    continue
                t, img = item
                if not stepping:
                    if wall0 is None:
                        wall0, media0 = time.monotonic(), t
                    due = wall0 + (t - media0) / self.speed
                    while not self._stop.is_set() and time.monotonic() < due and not self._paused.is_set():
                        time.sleep(min(0.02, due - time.monotonic()))
                self._update_status(position=t)
                self._emit(Frame(img, t, time.monotonic(), self._next_id(), self.kind))
        finally:
            self._close()


class SessionReplaySource(_TimedPlayback):
    kind = SourceKind.REPLAY

    def __init__(self, store: SessionStore, session_id: int, speed: float = 1.0, loop: bool = False) -> None:
        super().__init__(speed, loop)
        self.store = store
        self.session_id = session_id
        self.name = f"replay-{session_id}"
        self._frames: list[dict] = []
        self._idx = 0

    def _open(self) -> None:
        self._frames = self.store.frames(self.session_id)
        if not self._frames:
            raise FileNotFoundError("this session has no recorded frames (frame recording was off)")
        dur = self._frames[-1]["t"] - self._frames[0]["t"]
        self._update_status(duration=dur)
        self._idx = 0

    def _read(self):
        while self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            img = cv2.imread(f["path"])
            if img is None:
                log.warning("Missing replay frame %s", f["path"])
                continue
            return f["t"], img
        return None

    def _seek(self, t: float) -> None:
        self._idx = next((i for i, f in enumerate(self._frames) if f["t"] >= t), len(self._frames))


class VideoFileSource(_TimedPlayback):
    kind = SourceKind.VIDEO

    def __init__(self, path: str | Path, speed: float = 1.0, loop: bool = False, max_width: int = 1280) -> None:
        super().__init__(speed, loop)
        self.path = Path(path)
        self.max_width = max_width
        self.name = f"video-{self.path.name}"
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps = 30.0

    def _open(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise IOError(f"OpenCV cannot decode {self.path.name}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        self._update_status(duration=n / self._fps if n > 0 else 0.0)

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def _read(self):
        ok, img = self._cap.read()
        if not ok:
            return None
        t = (self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
        return t, downscale(img, self.max_width)

    def _seek(self, t: float) -> None:
        self._cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
