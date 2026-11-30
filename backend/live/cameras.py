"""Live camera workers. A camera source can be an RTSP/HTTP URL, a webcam index, or a video file that is
looped in real time (CCTV simulation when no physical camera is available)."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from backend import config
from backend.alerts.manager import AlertManager, WSHub
from backend.database.db import DB
from backend.prediction.engine import ModelBundle, StreamAnalyzer
from backend.video_processing.analyzer import classify_window, fmt_ts, to_browser_mp4

log = logging.getLogger("had.live")
CLIP_SECONDS = 8


class CameraWorker(threading.Thread):
    def __init__(self, cam: dict, alerts: AlertManager, hub: WSHub):
        super().__init__(daemon=True, name=f"cam-{cam['id']}")
        self.cam, self.alerts, self.hub = cam, alerts, hub
        self.stop_evt = threading.Event()
        self.jpeg: bytes | None = None
        self.jpeg_lock = threading.Lock()
        self.status = {"camera_id": cam["id"], "state": "starting", "fps": 0.0}
        self.ring = deque(maxlen=int(CLIP_SECONDS * config.ANALYSIS_FPS))
        self.history = deque(maxlen=240)  # last ~2 min of window summaries for charts

    def _open(self):
        st, src = self.cam["source_type"], self.cam["source"]
        if st == "webcam":
            return cv2.VideoCapture(int(src))
        if st == "file":
            p = Path(src)
            if not p.is_absolute():
                p = config.ROOT / p
            return cv2.VideoCapture(str(p))
        return cv2.VideoCapture(src)  # rtsp:// http:// etc.

    def run(self):
        try:
            sa = StreamAnalyzer(ModelBundle.get())
        except Exception as exc:
            self.status.update(state="error", error=str(exc))
            return
        is_file = self.cam["source_type"] == "file"
        while not self.stop_evt.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.status.update(state="error", error="cannot open source; retrying in 5 s")
                self.stop_evt.wait(5)
                continue
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
            src_fps = src_fps if 1 <= src_fps <= 120 else 25
            sa.fe.reset(); sa.buf.clear(); sa.n = 0
            self.status.update(state="live", error=None)
            t0, idx, next_an, n_an, tick = time.time(), 0, 0.0, 0, time.time()
            while not self.stop_evt.is_set():
                ok = cap.grab()
                if not ok:
                    break
                t_video = idx / src_fps
                idx += 1
                if is_file:  # pace file playback to real time
                    lag = t_video - (time.time() - t0)
                    if lag > 0:
                        time.sleep(min(lag, 0.5))
                if t_video + 1e-6 < next_an and is_file:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                if not is_file and time.time() - tick < 1.0 / config.ANALYSIS_FPS:
                    continue
                tick = time.time()
                next_an += 1.0 / config.ANALYSIS_FPS
                t_rel = time.time() - t0
                wr = sa.push(frame, t_rel)
                ann = sa.annotate(frame, time.strftime("%H:%M:%S"), self.cam["id"])
                h, w = ann.shape[:2]
                s = min(1.0, 960 / max(h, w))
                small = cv2.resize(ann, (int(w * s), int(h * s))) if s < 1 else ann
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.jpeg_lock:
                        self.jpeg = buf.tobytes()
                self.ring.append(small)
                n_an += 1
                if wr is not None:
                    self._on_window(wr, sa)
                if n_an % 8 == 0:
                    self.status["fps"] = round(n_an / max(time.time() - t0, 1e-3), 2)
            cap.release()
            if not is_file:
                self.status.update(state="reconnecting")
                self.stop_evt.wait(2)
        self.status.update(state="stopped")

    def _on_window(self, wr, sa):
        d = wr.as_dict()
        d["camera_id"] = self.cam["id"]; d["time"] = time.time()
        self.status.update(state="live", last=d, n_persons=wr.n_persons, risk_score=wr.risk["risk_score"],
                           risk_level=wr.risk["risk_level"], fight_prob=wr.fight_prob, anomaly_pct=wr.anomaly_pct)
        self.history.append({"time": d["time"], "risk_score": d["risk_score"], "fight_prob": d["fight_prob"],
                             "anomaly_pct": d["anomaly_pct"], "n_persons": d["n_persons"],
                             "motion": d["motion_intensity"]})
        self.hub.publish("camera_status", self.public_status())
        c = classify_window(wr, None)
        level, event = None, None
        if c:
            event, level = c
        elif wr.anomaly_pct >= 0.995:
            event, level = "Unusual movement noted", "LOW"
        if level is None:
            return
        aid = self.alerts.raise_alert({
            "camera_id": self.cam["id"], "location": self.cam.get("location", ""), "level": level, "event": event,
            "risk_score": wr.risk["risk_score"], "confidence": wr.fight_prob if wr.fight_detected else wr.risk["risk_score"] / 100,
            "observed": wr.risk["observed_behaviour"], "recommended": wr.risk["recommended_action"], "source": "live",
            "tracking_ids": wr.involved_ids})
        if aid and level in ("HIGH", "CRITICAL", "MEDIUM"):
            frames = list(self.ring)
            threading.Thread(target=self._save_clip, args=(aid, frames), daemon=True).start()

    def _save_clip(self, aid, frames):
        if not frames:
            return
        d = config.OUTPUTS_DIR / "alert_clips"; d.mkdir(parents=True, exist_ok=True)
        raw, mp4 = d / f"alert_{aid}.avi", d / f"alert_{aid}.mp4"
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), config.ANALYSIS_FPS, (w // 2 * 2, h // 2 * 2))
        for f in frames:
            vw.write(cv2.resize(f, (w // 2 * 2, h // 2 * 2)))
        vw.release()
        name = mp4.name if to_browser_mp4(raw, mp4) else raw.name
        if name == mp4.name:
            raw.unlink(missing_ok=True)
        self.alerts.db.set_alert_clip(aid, name)

    def public_status(self):
        s = {k: v for k, v in self.status.items() if k != "last"}
        s.update({"name": self.cam["name"], "location": self.cam.get("location", ""),
                  "source_type": self.cam["source_type"]})
        last = self.status.get("last")
        if last:
            s.update({"observed_behaviour": last["observed_behaviour"], "indicators": last["indicators"],
                      "involved_ids": last["involved_ids"], "track_ids": last["track_ids"],
                      "motion_intensity": last["motion_intensity"], "max_speed": last["max_speed"],
                      "states": last["states"], "recommended_action": last["recommended_action"]})
        return s

    def get_jpeg(self):
        with self.jpeg_lock:
            return self.jpeg


class CameraManager:
    def __init__(self, db: DB, alerts: AlertManager, hub: WSHub):
        self.db, self.alerts, self.hub = db, alerts, hub
        self.workers: dict[str, CameraWorker] = {}

    def start(self, cid):
        cam = next((c for c in self.db.cameras() if c["id"] == cid), None)
        if not cam:
            raise KeyError(cid)
        if cid in self.workers and self.workers[cid].is_alive():
            return
        w = CameraWorker(cam, self.alerts, self.hub)
        self.workers[cid] = w
        w.start()

    def stop(self, cid):
        w = self.workers.pop(cid, None)
        if w:
            w.stop_evt.set()

    def stop_all(self):
        for cid in list(self.workers):
            self.stop(cid)

    def status(self):
        out = []
        for c in self.db.cameras():
            w = self.workers.get(c["id"])
            st = w.public_status() if w and w.is_alive() else {"camera_id": c["id"], "state": "stopped", "name": c["name"],
                                                               "location": c["location"], "source_type": c["source_type"]}
            st["source"] = c["source"]
            out.append(st)
        return out

    def placeholder(self, text="Camera offline"):
        img = np.full((360, 640, 3), 30, np.uint8)
        cv2.putText(img, text, (170, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
        return cv2.imencode(".jpg", img)[1].tobytes()
