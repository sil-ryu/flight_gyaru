"""Live desktop capture (monitor or application window) using ``mss``.

``mss`` uses GDI BitBlt on Windows: it is dependency-light, works on Windows 10
and 11 and needs no special permissions. Window mode captures the window's
client area *as it appears on screen*, so overlapping windows are captured too
(a Windows Graphics Capture backend would avoid that; see README "Future work").

The capture thread never touches the game process: it only reads screen pixels.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.capture.frame_source import FrameSource, SourceState
from app.common.models import Frame, SourceKind

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"


class WindowMinimized(Exception):
    pass


class WindowNotFound(Exception):
    pass


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str


def _mss_factory():
    import mss
    factory = getattr(mss, "MSS", None) or mss.mss
    return factory()


def list_monitors() -> list[dict]:
    try:
        with _mss_factory() as sct:
            return [dict(m) for m in sct.monitors]
    except Exception as exc:  # noqa: BLE001
        log.error("Unable to enumerate monitors: %s", exc)
        return []


def list_windows() -> list[WindowInfo]:
    """Visible top-level windows with a title (Windows only)."""
    if not IS_WINDOWS:
        return []
    user32 = ctypes.windll.user32
    out: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n > 0:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                out.append(WindowInfo(int(hwnd), buf.value))
        return True

    user32.EnumWindows(cb, 0)
    return out


def find_window(title_substring: str) -> Optional[WindowInfo]:
    needle = title_substring.strip().lower()
    if not needle:
        return None
    matches = [w for w in list_windows() if needle in w.title.lower()]
    # Prefer exact match, then shortest title (avoids e.g. browser tabs mentioning the game).
    matches.sort(key=lambda w: (w.title.lower() != needle, len(w.title)))
    return matches[0] if matches else None


def window_client_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Client area of ``hwnd`` in screen pixels (left, top, width, height)."""
    user32 = ctypes.windll.user32
    if not user32.IsWindow(hwnd):
        raise WindowNotFound("window handle no longer valid")
    if user32.IsIconic(hwnd):
        raise WindowMinimized("window is minimised")
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise WindowNotFound("GetClientRect failed")
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        raise WindowMinimized("window has an empty client area")
    return pt.x, pt.y, w, h


def downscale(image: np.ndarray, max_width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / float(w)
    return cv2.resize(image, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


class ScreenCaptureSource(FrameSource):
    kind = SourceKind.LIVE
    is_live = True

    def __init__(self, mode: str = "monitor", monitor_index: int = 1, window_title: str = "",
                 fps: float = 15.0, max_width: int = 1280) -> None:
        super().__init__()
        self.mode = mode
        self.monitor_index = monitor_index
        self.window_title = window_title
        self.fps = fps
        self.max_width = max_width
        self.name = f"screen-{mode}"
        self.grab_ms = 0.0
        self._hwnd: Optional[int] = None
        self._last_res: Optional[tuple[int, int]] = None

    def set_rate(self, fps: float) -> None:
        self.fps = max(1.0, float(fps))

    def _region(self, sct) -> dict:
        if self.mode == "window":
            if self._hwnd is None:
                info = find_window(self.window_title)
                if info is None:
                    raise WindowNotFound(f"no visible window title contains '{self.window_title}'")
                self._hwnd = info.hwnd
                log.info("Capturing window '%s' (hwnd=%s)", info.title, info.hwnd)
            try:
                x, y, w, h = window_client_rect(self._hwnd)
            except WindowNotFound:
                self._hwnd = None
                raise
            return {"left": x, "top": y, "width": w, "height": h}
        monitors = sct.monitors
        idx = self.monitor_index if 0 <= self.monitor_index < len(monitors) else 1
        return dict(monitors[idx])

    def _run(self) -> None:
        sct = None
        backoff = 0.25
        self._set_state(SourceState.RUNNING)
        next_t = time.monotonic()
        try:
            while not self._stop.is_set():
                if self._paused.is_set():
                    time.sleep(0.05)
                    next_t = time.monotonic()
                    continue
                now = time.monotonic()
                if now < next_t:
                    time.sleep(min(0.05, next_t - now))
                    continue
                next_t = max(next_t + 1.0 / self.fps, now)  # never accumulate a backlog
                try:
                    if sct is None:
                        sct = _mss_factory()
                    region = self._region(sct)
                    t0 = time.perf_counter()
                    shot = sct.grab(region)
                    img = np.asarray(shot)[:, :, :3]  # BGRA -> BGR view
                    img = downscale(img, self.max_width)
                    if not img.flags["C_CONTIGUOUS"]:
                        img = np.ascontiguousarray(img)
                    self.grab_ms = (time.perf_counter() - t0) * 1000.0
                    res = (img.shape[1], img.shape[0])
                    if self._last_res is not None and res != self._last_res:
                        log.info("Capture resolution changed %s -> %s", self._last_res, res)
                    self._last_res = res
                    ts = time.monotonic()
                    self._emit(Frame(img, ts, ts, self._next_id(), SourceKind.LIVE))
                    if self.status().state is not SourceState.RUNNING:
                        self._set_state(SourceState.RUNNING)
                    backoff = 0.25
                except WindowMinimized as exc:
                    self._set_state(SourceState.WAITING, str(exc))
                    time.sleep(0.5)
                except WindowNotFound as exc:
                    self._set_state(SourceState.WAITING, str(exc))
                    time.sleep(1.0)
                except Exception as exc:  # noqa: BLE001 - device/driver failures: recreate and back off
                    self._update_status(errors=self.status().errors + 1)
                    self._set_state(SourceState.ERROR, f"capture failed: {exc}")
                    try:
                        if sct is not None:
                            sct.close()
                    except Exception:  # noqa: BLE001
                        pass
                    sct = None
                    time.sleep(backoff)
                    backoff = min(2.0, backoff * 2)
        finally:
            if sct is not None:
                try:
                    sct.close()
                except Exception:  # noqa: BLE001
                    pass
