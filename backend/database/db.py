"""SQLite persistence (standard library only). Swap DB_PATH / this module for PostgreSQL in production."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from backend import config

_lock = threading.RLock()
SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
  id TEXT PRIMARY KEY, name TEXT, location TEXT, source_type TEXT, source TEXT,
  enabled INTEGER DEFAULT 1, created_at REAL);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, filename TEXT, path TEXT, camera_id TEXT, status TEXT, progress REAL DEFAULT 0,
  message TEXT, created_at REAL, finished_at REAL, summary TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL, camera_id TEXT, location TEXT, level TEXT, event TEXT,
  risk_score REAL, confidence REAL, observed TEXT, recommended TEXT, source TEXT, job_id TEXT, video_time REAL,
  clip TEXT, tracking_ids TEXT, status TEXT DEFAULT 'NEW', updated_at REAL, note TEXT);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
"""


class DB:
    def __init__(self, path: Path = config.DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with _lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def q(self, sql, args=()):
        with _lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def all(self, sql, args=()):
        with _lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql, args=()):
        r = self.all(sql, args)
        return r[0] if r else None

    # ---------------------------------------------------------------- cameras
    def add_camera(self, cid, name, location, source_type, source):
        self.q("INSERT OR REPLACE INTO cameras VALUES (?,?,?,?,?,1,?)", (cid, name, location, source_type, source, time.time()))

    def cameras(self):
        return self.all("SELECT * FROM cameras ORDER BY id")

    def delete_camera(self, cid):
        self.q("DELETE FROM cameras WHERE id=?", (cid,))

    # ---------------------------------------------------------------- jobs
    def add_job(self, jid, filename, path, camera_id):
        self.q("INSERT INTO jobs (id, filename, path, camera_id, status, progress, message, created_at) "
               "VALUES (?,?,?,?, 'uploaded', 0, 'Uploaded', ?)", (jid, filename, path, camera_id, time.time()))

    def update_job(self, jid, **kw):
        if "summary" in kw and not isinstance(kw["summary"], str):
            kw["summary"] = json.dumps(kw["summary"])
        sets = ", ".join(f"{k}=?" for k in kw)
        self.q(f"UPDATE jobs SET {sets} WHERE id=?", (*kw.values(), jid))

    def job(self, jid):
        j = self.one("SELECT * FROM jobs WHERE id=?", (jid,))
        if j and j.get("summary"):
            j["summary"] = json.loads(j["summary"])
        return j

    def jobs(self):
        out = self.all("SELECT * FROM jobs ORDER BY created_at DESC")
        for j in out:
            if j.get("summary"):
                j["summary"] = json.loads(j["summary"])
        return out

    # ---------------------------------------------------------------- alerts
    def add_alert(self, a: dict) -> int:
        cur = self.q("INSERT INTO alerts (created_at, camera_id, location, level, event, risk_score, confidence, observed,"
                     " recommended, source, job_id, video_time, clip, tracking_ids, status, updated_at)"
                     " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'NEW', ?)",
                     (a["created_at"], a["camera_id"], a.get("location", ""), a["level"], a["event"], a.get("risk_score", 0),
                      a.get("confidence", 0), json.dumps(a.get("observed", [])), a.get("recommended", ""),
                      a.get("source", "live"), a.get("job_id"), a.get("video_time"), a.get("clip"),
                      json.dumps(a.get("tracking_ids", [])), a["created_at"]))
        return cur.lastrowid

    def alerts(self, status=None, level=None, limit=200):
        sql, args = "SELECT * FROM alerts WHERE 1=1", []
        if status:
            sql += " AND status=?"; args.append(status)
        if level:
            sql += " AND level=?"; args.append(level)
        sql += " ORDER BY created_at DESC LIMIT ?"; args.append(limit)
        return [self._alert(r) for r in self.all(sql, args)]

    def alert(self, aid):
        r = self.one("SELECT * FROM alerts WHERE id=?", (aid,))
        return self._alert(r) if r else None

    @staticmethod
    def _alert(r):
        r["observed"] = json.loads(r["observed"] or "[]")
        r["tracking_ids"] = json.loads(r["tracking_ids"] or "[]")
        return r

    def set_alert_status(self, aid, status, note=None):
        self.q("UPDATE alerts SET status=?, updated_at=?, note=COALESCE(?, note) WHERE id=?", (status, time.time(), note, aid))

    def set_alert_clip(self, aid, clip):
        self.q("UPDATE alerts SET clip=? WHERE id=?", (clip, aid))
