"""Training-session storage (SQLite + JPEG frames on disk).

The recorder writes on a background thread through a bounded queue: if the
disk cannot keep up, records are dropped (and counted) rather than stalling the
frame pipeline.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import queue
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.common.logging_config import data_dir

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    source_kind TEXT NOT NULL,
    scenario TEXT,
    maneuver TEXT,
    frames_dir TEXT,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL,
    maneuver TEXT, state TEXT, phase TEXT,
    primary_track INTEGER,
    overall_conf REAL,
    latency_ms REAL,
    facts_json TEXT,
    top_rec TEXT,
    eval_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL,
    frame_id INTEGER,
    path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_obs_session ON observations(session_id, t);
CREATE INDEX IF NOT EXISTS ix_evt_session ON events(session_id, t);
CREATE INDEX IF NOT EXISTS ix_frames_session ON frames(session_id, t);
"""

# Facts persisted per observation (compact; enough for review and replay analysis).
RECORDED_FACTS = ("target_tracked", "target_offset", "target_offset_x", "target_offset_y", "target_apparent_speed",
                  "target_lateral_rate", "target_expansion_rate", "aim_lead_error", "airspeed", "airspeed_trend",
                  "altitude", "altitude_trend", "speed_low", "losing_speed", "overshoot_risk", "head_on_geometry",
                  "observations_stale")


class SessionStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else data_dir() / "sessions.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    @property
    def sessions_dir(self) -> Path:
        d = self.db_path.parent / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def _query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def create_session(self, source_kind: str, scenario: str = "", maneuver: str = "") -> int:
        now = _dt.datetime.now().isoformat(timespec="seconds")
        cur = self._exec("INSERT INTO sessions(started_at, source_kind, scenario, maneuver) VALUES (?,?,?,?)",
                         (now, source_kind, scenario, maneuver))
        sid = int(cur.lastrowid)
        fdir = self.sessions_dir / f"{sid:05d}"
        fdir.mkdir(parents=True, exist_ok=True)
        self._exec("UPDATE sessions SET frames_dir=? WHERE id=?", (str(fdir), sid))
        return sid

    def end_session(self, sid: int, summary: Optional[dict] = None) -> None:
        now = _dt.datetime.now().isoformat(timespec="seconds")
        self._exec("UPDATE sessions SET ended_at=?, summary_json=? WHERE id=?",
                   (now, json.dumps(summary) if summary is not None else None, sid))

    def save_summary(self, sid: int, summary: dict) -> None:
        self._exec("UPDATE sessions SET summary_json=? WHERE id=?", (json.dumps(summary), sid))

    def insert_many(self, table: str, rows: list[tuple]) -> None:
        if not rows:
            return
        cols = {"observations": "(session_id, t, maneuver, state, phase, primary_track, overall_conf, latency_ms, "
                                "facts_json, top_rec, eval_json)",
                "events": "(session_id, t, kind, payload_json)",
                "frames": "(session_id, t, frame_id, path)"}[table]
        n = cols.count(",") + 1
        with self._lock:
            self._conn.executemany(f"INSERT INTO {table} {cols} VALUES ({','.join('?' * n)})", rows)
            self._conn.commit()

    def list_sessions(self) -> list[dict]:
        rows = self._query("SELECT s.*, (SELECT COUNT(*) FROM observations o WHERE o.session_id=s.id) AS n_obs, "
                           "(SELECT COUNT(*) FROM frames f WHERE f.session_id=s.id) AS n_frames "
                           "FROM sessions s ORDER BY s.id DESC")
        for r in rows:
            r["summary"] = json.loads(r["summary_json"]) if r.get("summary_json") else None
        return rows

    def get_session(self, sid: int) -> Optional[dict]:
        rows = self._query("SELECT * FROM sessions WHERE id=?", (sid,))
        if not rows:
            return None
        r = rows[0]
        r["summary"] = json.loads(r["summary_json"]) if r.get("summary_json") else None
        return r

    def observations(self, sid: int) -> list[dict]:
        rows = self._query("SELECT * FROM observations WHERE session_id=? ORDER BY t", (sid,))
        for r in rows:
            r["facts"] = json.loads(r.pop("facts_json") or "{}")
            r["eval"] = json.loads(r.pop("eval_json") or "null")
        return rows

    def events(self, sid: int) -> list[dict]:
        rows = self._query("SELECT * FROM events WHERE session_id=? ORDER BY t, id", (sid,))
        for r in rows:
            r["payload"] = json.loads(r.pop("payload_json") or "null")
        return rows

    def frames(self, sid: int) -> list[dict]:
        return self._query("SELECT t, frame_id, path FROM frames WHERE session_id=? ORDER BY t", (sid,))

    def delete_session(self, sid: int) -> None:
        s = self.get_session(sid)
        for table in ("observations", "events", "frames"):
            self._exec(f"DELETE FROM {table} WHERE session_id=?", (sid,))
        self._exec("DELETE FROM sessions WHERE id=?", (sid,))
        if s and s.get("frames_dir"):
            shutil.rmtree(s["frames_dir"], ignore_errors=True)


class SessionRecorder:
    """Rate-limited, non-blocking recorder for one session."""

    def __init__(self, store: SessionStore, session_id: int, frames_dir: Path, record_frames: bool = True,
                 frame_fps: float = 5.0, frame_width: int = 960, jpeg_quality: int = 80,
                 observation_hz: float = 5.0) -> None:
        self.store = store
        self.session_id = session_id
        self.frames_dir = Path(frames_dir)
        self.record_frames = record_frames
        self.frame_period = 1.0 / frame_fps
        self.frame_width = frame_width
        self.jpeg_quality = jpeg_quality
        self.obs_period = 1.0 / observation_hz
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._last_obs = -1e9
        self._last_frame = -1e9
        self.dropped = 0
        self.n_obs = 0
        self.n_frames = 0
        self._thread = threading.Thread(target=self._writer, name="session-writer", daemon=True)
        self._thread.start()

    def _put(self, item: tuple) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def event(self, t: float, kind: str, payload: Any = None) -> None:
        self._put(("events", (self.session_id, t, kind, json.dumps(payload, default=str))))

    def observe(self, t: float, row: dict, image: Optional[np.ndarray] = None, frame_id: int = 0) -> None:
        if t - self._last_obs >= self.obs_period or t < self._last_obs:
            self._last_obs = t
            self.n_obs += 1
            self._put(("observations", (self.session_id, t, row.get("maneuver"), row.get("state"), row.get("phase"),
                                        row.get("primary_track"), row.get("overall_conf"), row.get("latency_ms"),
                                        json.dumps(row.get("facts", {}), default=str), row.get("top_rec"),
                                        json.dumps(row.get("eval"), default=str))))
        if self.record_frames and image is not None and (t - self._last_frame >= self.frame_period or t < self._last_frame):
            self._last_frame = t
            h, w = image.shape[:2]
            if w > self.frame_width:
                image = cv2.resize(image, (self.frame_width, int(h * self.frame_width / w)), interpolation=cv2.INTER_AREA)
            else:
                image = image.copy()
            self.n_frames += 1
            self._put(("frame", (t, frame_id, image)))

    def _writer(self) -> None:
        pending: dict[str, list] = {"observations": [], "events": [], "frames": []}
        last_flush = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                item = None
            if item is not None and item[0] == "stop":
                break
            if item is not None:
                kind, data = item
                if kind == "frame":
                    t, fid, img = data
                    path = self.frames_dir / f"{fid:07d}_{int(t * 1000):09d}.jpg"
                    try:
                        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                        pending["frames"].append((self.session_id, t, fid, str(path)))
                    except Exception:  # noqa: BLE001
                        log.exception("Failed to write frame %s", path)
                else:
                    pending[kind].append(data)
            if time.monotonic() - last_flush > 1.0 or sum(len(v) for v in pending.values()) > 100:
                self._flush(pending)
                last_flush = time.monotonic()
        self._flush(pending)

    def _flush(self, pending: dict[str, list]) -> None:
        for table, rows in pending.items():
            if rows:
                try:
                    self.store.insert_many(table, rows)
                except sqlite3.Error:
                    log.exception("Failed to write %d %s rows", len(rows), table)
                rows.clear()

    def close(self, timeout: float = 5.0) -> None:
        while True:
            try:
                self._q.put(("stop", None), timeout=timeout)
                break
            except queue.Full:
                continue
        self._thread.join(timeout)
