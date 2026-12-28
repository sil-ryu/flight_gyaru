"""System-wide hotkeys (Windows RegisterHotKey) so KAGE can be controlled while the game has focus.

Hotkeys only control KAGE itself (overlay, pause, markers). KAGE never sends
input to the game.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QObject
from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)

MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
WM_HOTKEY = 0x0312

DEFAULT_HOTKEYS = {          # Ctrl+Alt+<key>
    "K": "toggle overlay",
    "P": "pause / resume",
    "B": "mark burst",
    "R": "start / stop recording (Ctrl+Alt+E if R is taken)",
    "T": "declare threat behind (toggle)",
}


class _Filter(QAbstractNativeEventFilter):
    def __init__(self, owner: "GlobalHotkeys") -> None:
        super().__init__()
        self.owner = owner

    def nativeEventFilter(self, event_type, message):
        if event_type in (b"windows_generic_MSG", "windows_generic_MSG"):
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                self.owner._fire(int(msg.wParam))
                return True, 0
        return False, 0


class GlobalHotkeys(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._actions: dict[int, Callable[[], None]] = {}
        self.registered: list[str] = []
        self.failed: list[str] = []
        self._filter = _Filter(self)
        self._next_id = 0x4B00
        if sys.platform == "win32":
            QApplication.instance().installNativeEventFilter(self._filter)

    def register(self, key: str, action: Callable[[], None], *alternates: str) -> bool:
        """Register Ctrl+Alt+key, falling back to the alternates if another program owns it."""
        for k in (key, *alternates):
            if self._register_one(k, action):
                return True
        return False

    def _register_one(self, key: str, action: Callable[[], None]) -> bool:
        if sys.platform != "win32":
            return False
        hid = self._next_id
        self._next_id += 1
        ok = bool(ctypes.windll.user32.RegisterHotKey(None, hid, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord(key.upper())))
        if ok:
            self._actions[hid] = action
            self.registered.append(f"Ctrl+Alt+{key.upper()}")
        else:
            self.failed.append(f"Ctrl+Alt+{key.upper()}")
            log.warning("Hotkey Ctrl+Alt+%s is already in use by another program", key)
        return ok

    def _fire(self, hid: int) -> None:
        fn = self._actions.get(hid)
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("Hotkey action failed")

    def unregister_all(self) -> None:
        if sys.platform == "win32":
            for hid in list(self._actions):
                ctypes.windll.user32.UnregisterHotKey(None, hid)
        self._actions.clear()
        app = QApplication.instance()
        if app is not None and sys.platform == "win32":
            app.removeNativeEventFilter(self._filter)
