"""Escalation-risk estimation (Module D).

IMPORTANT – what this score is and is not
-----------------------------------------
* It is a **behavioural escalation score (0–100)** built from observable interaction indicators
  (rapid approach, repeated physical contact, escalating motion intensity, chasing, sudden aggressive
  movement, falls) plus the fight classifier probability and the anomaly percentile.
* Indicator thresholds are *learned from normal footage* (percentiles of non-fight training windows) and the
  fusion weights are tuned on the validation split (see training/train_risk_model.py).
* It is **not** a validated probability that a fight will occur: none of the datasets available to this build
  contain annotated pre-fight periods. ``training/train_risk_model.py --annotations`` trains a genuine
  pre-event model once temporally annotated data (e.g. NTU CCTV-Fights, UCF-Crime) is supplied.
* Crowd density, appearance, clothing, age, gender or ethnicity are never inputs. The number of people is
  used only to require ≥ 2 people for interaction indicators.
* Alerts are advisory; a human operator must review footage and authorise any intervention.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.features.extractor import HAND_NAMES

IX = {n: i for i, n in enumerate(HAND_NAMES)}

DEFAULT_CONFIG = {
    # indicator thresholds (overwritten by training/train_risk_model.py with percentiles of normal data)
    "thr": {"closing_speed": 0.8, "contact_iou": 0.15, "contact_dist": 0.6, "contact_frac": 0.25, "interact_flow": 0.3,
            "motion_slope": 0.05, "accel": 3.0, "aspect_rate": 1.0, "run_speed": 1.6},
    # noisy-OR weights
    "w": {"fight": 0.95, "rapid_approach": 0.30, "repeated_contact": 0.35, "intense_interaction": 0.30,
          "escalating_motion": 0.25, "sudden_aggressive": 0.25, "chasing": 0.45, "fall_struggle": 0.35,
          "anomaly": 0.30},
    "levels": {"medium": 40.0, "high": 70.0},
    "ema": 0.5,
}

LABELS = {
    "rapid_approach": "Rapid approach between individuals",
    "repeated_contact": "Repeated physical contact",
    "intense_interaction": "High-intensity motion during close interaction",
    "escalating_motion": "Escalating movement intensity",
    "sudden_aggressive": "Sudden aggressive movement",
    "chasing": "Chasing / pursuit movement",
    "fall_struggle": "Fall or struggle (low posture)",
    "anomaly": "Unusual movement pattern for this scene",
    "fight": "Fight-like motion pattern (classifier)",
}

RECOMMEND = {
    "CRITICAL": "Physical confrontation detected – security operator should review live footage immediately "
                "and dispatch personnel if confirmed.",
    "HIGH": "Request security personnel to review the footage.",
    "MEDIUM": "Monitor this camera; review if the pattern continues.",
    "LOW": "No action required.",
}


def _ramp(x, thr, span=1.0):
    """0 below thr, rising linearly to 1 at thr*(1+span)."""
    if thr <= 0:
        return float(x > 0)
    return float(np.clip((x - thr) / (thr * span), 0, 1))


@dataclass
class RiskState:
    ema: float = 0.0
    history: list = field(default_factory=list)


class RiskEngine:
    def __init__(self, path: str | Path | None = None):
        self.cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if path and Path(path).exists():
            loaded = json.loads(Path(path).read_text())
            for k in ("thr", "w", "levels"):
                self.cfg[k].update(loaded.get(k, {}))
            self.cfg["ema"] = loaded.get("ema", self.cfg["ema"])
            self.cfg["meta"] = loaded.get("meta", {})

    # ---------------------------------------------------------------- indicators
    def indicators(self, hand_seq: np.ndarray, tracks_seq: list | None = None) -> dict[str, float]:
        h = np.asarray(hand_seq, np.float32)
        T = self.cfg["thr"]
        n = h[:, IX["n_persons"]]
        multi = (n >= 2).mean() > 0.3
        out = {k: 0.0 for k in LABELS if k not in ("fight", "anomaly")}
        if multi:
            close = h[:, IX["min_pair_dist"]]
            out["rapid_approach"] = _ramp(h[:, IX["closing_speed_max"]].max(), T["closing_speed"]) * float(close.min() < 1.2)
            contact = (h[:, IX["max_pair_iou"]] > T["contact_iou"]) | (close < T["contact_dist"])
            onsets = int(np.sum(np.diff(contact.astype(int)) == 1) + int(contact[0]))
            frac = float(contact.mean())
            # strength grows with how much more contact there is than in normal interactions (contact_frac =
            # high percentile of normal windows) and with repeated make/break contact cycles
            over = (frac - T["contact_frac"]) / max(1.0 - T["contact_frac"], 1e-3)
            out["repeated_contact"] = float(np.clip(2.0 * over + 0.2 * max(onsets - 1, 0), 0, 1)) if over > 0 else 0.0
            inter = h[:, IX["interact_flow"]]
            out["intense_interaction"] = _ramp(inter[inter > 0].mean() if (inter > 0).any() else 0.0, T["interact_flow"])
            t = np.arange(len(h)); t = (t - t.mean()) / (t.std() + 1e-9)
            m = h[:, IX["flow_in_persons_max"]]
            slope = float((t * (m - m.mean())).mean())
            out["escalating_motion"] = _ramp(slope, T["motion_slope"]) * float(close.min() < 1.5)
        acc = h[:, IX["accel_max"]].max()
        asp = h[:, IX["aspect_change_max"]].max()
        out["sudden_aggressive"] = max(_ramp(acc, T["accel"]), _ramp(asp, T["aspect_rate"])) * float(multi)
        if tracks_seq:
            out["chasing"] = self._chasing(tracks_seq, T["run_speed"])
            out["fall_struggle"] = self._fall(tracks_seq)
        return out

    @staticmethod
    def _chasing(tracks_seq, run_speed) -> float:
        """Two tracks both moving fast in a similar direction, close to each other, for >= ~1 s."""
        count = {}
        for frame_tracks in tracks_seq:
            fast = [t for t in frame_tracks if t.speed > run_speed]
            for i in range(len(fast)):
                for j in range(i + 1, len(fast)):
                    a, b = fast[i], fast[j]
                    if np.cos(a.heading - b.heading) < 0.7:
                        continue
                    ha, hb = a.box[3] - a.box[1], b.box[3] - b.box[1]
                    ca = np.array([(a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2])
                    cb = np.array([(b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2])
                    if np.linalg.norm(ca - cb) / ((ha + hb) / 2) < 4.0:
                        k = (min(a.id, b.id), max(a.id, b.id))
                        count[k] = count.get(k, 0) + 1
        best = max(count.values(), default=0)
        return float(np.clip((best - 4) / 4, 0, 1))  # >= 8 analysed frames (1 s) -> full strength

    @staticmethod
    def _fall(tracks_seq) -> float:
        low = {}
        for frame_tracks in tracks_seq:
            for t in frame_tracks:
                if t.state.startswith("fallen"):
                    low[t.id] = low.get(t.id, 0) + 1
        return float(np.clip((max(low.values(), default=0) - 2) / 4, 0, 1))

    # ---------------------------------------------------------------- fusion
    def fuse(self, ind: dict, fight_prob: float, anomaly_pct: float) -> float:
        w = self.cfg["w"]
        terms = [w["fight"] * fight_prob, w["anomaly"] * float(np.clip((anomaly_pct - 0.9) / 0.1, 0, 1))]
        terms += [w[k] * v for k, v in ind.items()]
        return 100.0 * (1.0 - float(np.prod([1 - min(t, 0.999) for t in terms])))

    def level(self, score: float, fight_detected: bool) -> str:
        if fight_detected:
            return "CRITICAL"
        L = self.cfg["levels"]
        return "HIGH" if score >= L["high"] else ("MEDIUM" if score >= L["medium"] else "LOW")

    def assess(self, state: RiskState, hand_seq, fight_prob: float, anomaly_pct: float, fight_detected: bool,
               tracks_seq=None) -> dict:
        ind = self.indicators(hand_seq, tracks_seq)
        raw = self.fuse(ind, fight_prob, anomaly_pct)
        a = self.cfg["ema"]
        state.ema = raw if not state.history else a * raw + (1 - a) * state.ema
        state.history.append(state.ema)
        trend = float(state.ema - state.history[-3]) if len(state.history) >= 3 else 0.0
        score = float(np.clip(state.ema, 0, 100))
        lvl = self.level(score, fight_detected)
        observed = [LABELS[k] for k, v in sorted(ind.items(), key=lambda kv: -kv[1]) if v >= 0.5]
        if fight_prob >= 0.5:
            observed.insert(0, LABELS["fight"])
        if anomaly_pct >= 0.99:
            observed.append(LABELS["anomaly"])
        return {"risk_score": round(score, 1), "risk_level": lvl, "raw_score": round(raw, 1), "trend": round(trend, 1),
                "indicators": {k: round(v, 3) for k, v in ind.items()}, "observed_behaviour": observed,
                "recommended_action": RECOMMEND[lvl]}
