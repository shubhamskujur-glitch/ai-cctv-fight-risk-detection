"""Alert creation, de-duplication, WebSocket broadcast and optional e-mail / Telegram notifications.

Alerts are advisory. They ask a human operator to *review* footage; they never trigger automated action.
"""
from __future__ import annotations

import asyncio
import json
import logging
import smtplib
import threading
import time
import urllib.parse
import urllib.request
from email.message import EmailMessage

from backend import config
from backend.database.db import DB

log = logging.getLogger("had.alerts")
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


class WSHub:
    """Thread-safe broadcast to connected WebSocket clients."""
    def __init__(self):
        self.clients = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    async def register(self, ws):
        self.loop = asyncio.get_running_loop()
        self.clients.add(ws)

    def unregister(self, ws):
        self.clients.discard(ws)

    async def _send_all(self, msg: str):
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def publish(self, kind: str, payload: dict):
        if not self.loop or not self.clients:
            return
        msg = json.dumps({"type": kind, "data": payload}, default=float)
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(msg), self.loop)
        except RuntimeError:
            pass


def format_alert_text(a: dict) -> str:
    when = time.strftime("%I:%M:%S %p", time.localtime(a["created_at"]))
    icon = "🚨" if a["level"] == "CRITICAL" else "⚠️"
    lines = [f"{icon} {a['level']} PRIORITY ALERT", "", f"Camera: {a['camera_id']}"]
    if a.get("location"):
        lines.append(f"Location: {a['location']}")
    lines.append(f"Time: {when}" + (f" (video {a['video_time']:.1f}s)" if a.get("video_time") is not None else ""))
    lines += ["", "Detection:", a["event"]]
    if a.get("observed"):
        lines += ["", "Observed indicators:"] + [f"- {o}" for o in a["observed"]]
    lines += ["", f"Risk Score: {a.get('risk_score', 0):.0f}/100", "", "Recommended Action:", a.get("recommended", ""),
              "", "Advisory only – a human operator must verify before any intervention."]
    return "\n".join(lines)


class AlertManager:
    def __init__(self, db: DB, hub: WSHub):
        self.db, self.hub = db, hub
        self._last: dict[tuple, float] = {}
        self._lock = threading.Lock()

    def channels(self) -> dict:
        return {"websocket": True,
                "email": bool(config.SMTP_HOST and config.ALERT_EMAIL_TO),
                "telegram": bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID),
                "email_min_level": config.ALERT_EMAIL_MIN_LEVEL, "telegram_min_level": config.TELEGRAM_MIN_LEVEL}

    def raise_alert(self, a: dict, dedupe=True) -> int | None:
        a.setdefault("created_at", time.time())
        key = (a["camera_id"], a["event"], a.get("job_id"))
        with self._lock:
            last = self._last.get(key)
            if dedupe and last and a["created_at"] - last < config.ALERT_COOLDOWN_S and a.get("source") == "live":
                return None
            self._last[key] = a["created_at"]
        aid = self.db.add_alert(a)
        full = self.db.alert(aid)
        self.hub.publish("alert", full)
        threading.Thread(target=self._notify, args=(full,), daemon=True).start()
        return aid

    def _notify(self, a: dict, force=False):
        text = format_alert_text(a)
        ch = self.channels()
        if ch["email"] and (force or LEVEL_RANK[a["level"]] >= LEVEL_RANK.get(config.ALERT_EMAIL_MIN_LEVEL, 2)):
            try:
                self.send_email(f"[{a['level']}] {a['event']} – {a['camera_id']}", text)
            except Exception as exc:
                log.warning("email failed: %s", exc)
        if ch["telegram"] and (force or LEVEL_RANK[a["level"]] >= LEVEL_RANK.get(config.TELEGRAM_MIN_LEVEL, 2)):
            try:
                self.send_telegram(text)
            except Exception as exc:
                log.warning("telegram failed: %s", exc)

    @staticmethod
    def send_email(subject: str, body: str):
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, config.SMTP_FROM, config.ALERT_EMAIL_TO
        msg.set_content(body)
        if config.SMTP_PORT == 465:
            ctx = smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, timeout=15)
        else:
            ctx = smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15)
        with ctx as s:
            s.ehlo()
            if config.SMTP_PORT != 465 and s.has_extn("starttls"):
                s.starttls(); s.ehlo()
            if config.SMTP_USER:
                s.login(config.SMTP_USER, config.SMTP_PASSWORD)
            s.send_message(msg)

    @staticmethod
    def send_telegram(text: str):
        url = f"{config.TELEGRAM_API_BASE}/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": config.TELEGRAM_CHAT_ID, "text": text}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15).read()

    def test(self) -> dict:
        a = {"created_at": time.time(), "camera_id": "TEST", "location": "Test", "level": "HIGH",
             "event": "Test notification", "risk_score": 0, "observed": ["This is a test"],
             "recommended": "No action – test message", "video_time": None}
        result = {}
        ch = self.channels()
        for name, fn in (("email", lambda: self.send_email("[TEST] Surveillance alert channel", format_alert_text(a))),
                         ("telegram", lambda: self.send_telegram(format_alert_text(a)))):
            if not ch[name]:
                result[name] = "not configured"
                continue
            try:
                fn(); result[name] = "sent"
            except Exception as exc:
                result[name] = f"failed: {exc}"
        self.hub.publish("alert_test", a)
        result["websocket"] = f"broadcast to {len(self.hub.clients)} client(s)"
        return result
