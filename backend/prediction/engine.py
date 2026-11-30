"""Shared model bundle + incremental stream analyzer (used by offline video analysis AND live cameras)."""
from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend import config
from backend.detection.detector import build_detector
from backend.features.extractor import Embedder, FeatureExtractor, FrameResult
from backend.prediction.anomaly import AnomalyModel
from backend.prediction.fight import FightModel
from backend.prediction.risk import RiskEngine, RiskState

log = logging.getLogger("had.engine")


class ModelBundle:
    """Loads every model once; ONNX sessions are shared (thread-safe) across streams."""
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        missing = [p for p in (config.FIGHT_MODEL, config.ANOMALY_MODEL) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Trained model files missing: {missing}. Run the training pipeline first.")
        self.detector = build_detector()
        self.embedder = Embedder()
        self.fight = FightModel(config.FIGHT_MODEL)
        self.anomaly = AnomalyModel(config.ANOMALY_MODEL)
        self.risk = RiskEngine(config.RISK_CONFIG)
        log.info("models loaded: fight=%s anomaly=%s risk=%s", self.fight.meta.get("name"),
                 self.anomaly.meta.get("name"), self.risk.cfg.get("meta", {}).get("mode", "default"))

    @classmethod
    def get(cls) -> "ModelBundle":
        with cls._lock:
            if cls._instance is None:
                cls._instance = ModelBundle()
            return cls._instance

    def info(self) -> dict:
        return {"fight_model": self.fight.meta.get("name"), "fight_threshold": self.fight.threshold,
                "fight_test_metrics": self.fight.meta.get("test_metrics_clip"),
                "anomaly_model": self.anomaly.meta.get("name"), "detector": self.detector.name,
                "risk_mode": self.risk.cfg.get("meta", {}).get("mode", "default"),
                "risk_levels": self.risk.cfg["levels"]}


@dataclass
class WindowResult:
    t_start: float
    t_end: float
    fight_prob: float
    fight_detected: bool
    anomaly_pct: float
    risk: dict
    n_persons: int
    track_ids: list
    involved_ids: list
    max_speed: float
    motion_intensity: float
    states: dict = field(default_factory=dict)

    def as_dict(self):
        return {"t_start": round(self.t_start, 2), "t_end": round(self.t_end, 2),
                "fight_prob": round(self.fight_prob, 4), "fight_detected": self.fight_detected,
                "anomaly_pct": round(self.anomaly_pct, 4), "risk_score": self.risk["risk_score"],
                "risk_level": self.risk["risk_level"], "indicators": self.risk["indicators"],
                "observed_behaviour": self.risk["observed_behaviour"],
                "recommended_action": self.risk["recommended_action"], "n_persons": self.n_persons,
                "track_ids": self.track_ids, "involved_ids": self.involved_ids,
                "max_speed": round(self.max_speed, 3), "motion_intensity": round(self.motion_intensity, 4),
                "states": self.states}


LEVEL_COLORS = {"LOW": (80, 200, 80), "MEDIUM": (0, 190, 255), "HIGH": (0, 110, 255), "CRITICAL": (40, 40, 230)}


class StreamAnalyzer:
    """Feed frames (already resampled to ANALYSIS_FPS) one by one; emits a WindowResult every WINDOW_STRIDE frames."""

    def __init__(self, bundle: ModelBundle | None = None):
        self.b = bundle or ModelBundle.get()
        self.fe = FeatureExtractor(detector=self.b.detector, embedder=self.b.embedder)
        self.win, self.stride = config.WINDOW_FRAMES, config.WINDOW_STRIDE
        self.buf: deque[FrameResult] = deque(maxlen=self.win)
        self.n = 0
        self.risk_state = RiskState()
        self.prev_fight_hit = False
        self.last: WindowResult | None = None
        self.last_frame_result: FrameResult | None = None

    def push(self, frame: np.ndarray, t: float) -> WindowResult | None:
        r = self.fe.step(frame, t)
        if r.scene_cut:  # never mix two scenes in one temporal window
            self.buf.clear()
            self.n = 0
            self.prev_fight_hit = False
        self.buf.append(r)
        self.last_frame_result = r
        self.n += 1
        # score only full 2-s windows (the classifiers were trained on full windows); then every `stride` frames
        if self.n < self.win or (self.n - self.win) % self.stride != 0:
            return None
        return self._score()

    def flush(self) -> WindowResult | None:
        """Score a partial window at the end of a very short clip (>= half a window, nothing scored yet)."""
        if self.last is None and len(self.buf) >= self.win // 2:
            return self._score()
        return None

    def _score(self) -> WindowResult:
        frames = list(self.buf)
        H = np.stack([f.hand for f in frames])
        G = np.stack([f.emb_global for f in frames]); F = np.stack([f.emb_focus for f in frames])
        fp = self.b.fight.predict_proba(H, G, F)
        hit = fp >= self.b.fight.threshold
        detected = hit and self.prev_fight_hit       # two consecutive windows (~0.5 s apart) -> fight
        self.prev_fight_hit = hit
        ap, _ = self.b.anomaly.score(H)
        tracks_seq = [f.tracks for f in frames]
        risk = self.b.risk.assess(self.risk_state, H, fp, ap, detected, tracks_seq)
        ids = sorted({t.id for f in frames for t in f.tracks})
        inv = sorted({i for f in frames[-4:] for p in f.close_pairs for i in p[:2]})
        if risk["indicators"].get("chasing", 0) >= 0.5:
            inv = sorted(set(inv) | {t.id for t in frames[-1].tracks if t.speed > 1.6})
        states = {str(t.id): t.state for t in frames[-1].tracks}
        wr = WindowResult(frames[0].t, frames[-1].t, fp, detected, ap, risk, len(frames[-1].tracks), ids, inv,
                          float(H[:, 9].max()), float(H[:, 6].mean()), states)
        self.last = wr
        return wr

    # ------------------------------------------------------------------ overlay
    def annotate(self, frame: np.ndarray, timestamp_text: str = "", camera: str = "") -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        sc = max(0.5, min(w, h) / 720)
        r, last = self.last_frame_result, self.last
        lvl = last.risk["risk_level"] if last else "LOW"
        inv = set(last.involved_ids) if last and lvl != "LOW" else set()
        if r is not None:
            for t in r.tracks:
                x1, y1, x2, y2 = map(int, t.box)
                col = LEVEL_COLORS[lvl] if t.id in inv else (80, 200, 80)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, int(2 * sc)))
                label = f"ID {t.id} {t.state}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, 1)
                cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), col, -1)
                cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, (255, 255, 255), 1,
                            cv2.LINE_AA)
        bar_h = int(34 * sc)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
        img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)
        txt = f"{camera}  {timestamp_text}  persons:{len(r.tracks) if r else 0}"
        if last:
            txt += f"  fight:{last.fight_prob:.2f}  anomaly:{last.anomaly_pct:.2f}"
        cv2.putText(img, txt, (8, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, (235, 235, 235), 1, cv2.LINE_AA)
        if last:
            tag = f"{lvl} {last.risk['risk_score']:.0f}"
            if last.fight_detected:
                tag = "FIGHT DETECTED"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * sc, 2)
            cv2.rectangle(img, (w - tw - 16, 3), (w - 4, bar_h - 3), LEVEL_COLORS[lvl], -1)
            cv2.putText(img, tag, (w - tw - 10, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * sc, (255, 255, 255),
                        2, cv2.LINE_AA)
            if lvl in ("HIGH", "CRITICAL"):
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), LEVEL_COLORS[lvl], max(3, int(5 * sc)))
        return img
