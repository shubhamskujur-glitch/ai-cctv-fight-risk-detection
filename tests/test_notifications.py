"""Notification channels tested against local mock SMTP and Telegram-API servers (no external network)."""
import importlib
import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class _SMTPHandler(socketserver.StreamRequestHandler):
    received = []

    def handle(self):
        w = lambda s: self.wfile.write((s + "\r\n").encode())  # noqa: E731
        w("220 mock ESMTP")
        data_mode, buf = False, []
        while True:
            line = self.rfile.readline().decode(errors="ignore")
            if not line:
                return
            if data_mode:
                if line.strip() == ".":
                    _SMTPHandler.received.append("".join(buf)); data_mode = False; buf = []; w("250 OK")
                else:
                    buf.append(line)
                continue
            cmd = line.strip().upper()
            if cmd.startswith("EHLO"):
                self.wfile.write(b"250-mock\r\n250 AUTH PLAIN\r\n")
            elif cmd.startswith("AUTH"):
                w("235 ok")
            elif cmd == "DATA":
                w("354 go"); data_mode = True
            elif cmd == "QUIT":
                w("221 bye"); return
            else:
                w("250 OK")


class _TGHandler(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        _TGHandler.received.append((self.path, self.rfile.read(n).decode()))
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"ok": True}).encode())

    def log_message(self, *a):
        pass


def test_email_and_telegram(monkeypatch, tmp_path):
    smtp = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _SMTPHandler)
    tg = HTTPServer(("127.0.0.1", 0), _TGHandler)
    for srv in (smtp, tg):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    env = {"SMTP_HOST": "127.0.0.1", "SMTP_PORT": str(smtp.server_address[1]), "SMTP_USER": "u", "SMTP_PASSWORD": "p",
           "SMTP_FROM": "cctv@example.org", "ALERT_EMAIL_TO": "guard@example.org", "TELEGRAM_BOT_TOKEN": "T0K",
           "TELEGRAM_CHAT_ID": "42", "TELEGRAM_API_BASE": f"http://127.0.0.1:{tg.server_address[1]}",
           "HAD_DB_PATH": str(tmp_path / "t.db")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from backend import config
    importlib.reload(config)
    from backend.alerts import manager
    importlib.reload(manager)
    from backend.database.db import DB
    am = manager.AlertManager(DB(tmp_path / "t.db"), manager.WSHub())
    assert am.channels()["email"] and am.channels()["telegram"]
    aid = am.raise_alert({"camera_id": "CAM_04", "location": "Main Entrance", "level": "HIGH",
                          "event": "Possible escalation", "risk_score": 86, "observed": ["Rapid approach"],
                          "recommended": "Request security personnel to review the footage."})
    assert aid
    for _ in range(50):
        if _SMTPHandler.received and _TGHandler.received:
            break
        time.sleep(0.1)
    assert "Possible escalation" in _SMTPHandler.received[0] and "CAM_04" in _SMTPHandler.received[0]
    path, body = _TGHandler.received[0]
    assert path == "/botT0K/sendMessage" and "chat_id=42" in body
    # LOW alerts are below the configured minimum level -> no e-mail
    n = len(_SMTPHandler.received)
    am.raise_alert({"camera_id": "CAM_04", "level": "LOW", "event": "Unusual movement noted", "observed": []})
    time.sleep(0.5)
    assert len(_SMTPHandler.received) == n
    smtp.shutdown(); tg.shutdown()
    for k in env:
        monkeypatch.delenv(k)
    importlib.reload(config); importlib.reload(manager)
