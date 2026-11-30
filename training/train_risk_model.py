"""Escalation-risk model: calibration (default) and supervised pre-event training (--annotations).

Default mode (what the shipped risk_config.json comes from)
-----------------------------------------------------------
1. Indicator thresholds = high percentiles of the same quantity on NORMAL (non-fight) *training* windows,
   so an indicator only fires when behaviour is rarer than ~95-99 % of normal interactions.
2. The noisy-OR weights' global scale and the MEDIUM/HIGH cut-offs are tuned on the VALIDATION split so that
   at most 5 % of normal validation windows reach HIGH while maximising the share of fight windows that do.
3. Reported on the TEST split: level distribution for normal clips (incl. the AIRTLab hard negatives such as
   hugs and high-fives), for fight clips, and for dense-crowd normal footage (UCSD Ped2 normal frames) to check
   that density alone does not raise the risk.
Because no reachable dataset contains annotated *pre-fight* periods, this is reported as a behavioural
escalation score – NOT as a validated probability of a future fight.

Supervised pre-event mode
-------------------------
    python training/train_risk_model.py --annotations my_events.csv [--horizon 10]
CSV columns: ``video_path,event_start_s,event_end_s`` (one row per event; videos without events may appear
with empty start/end to provide negatives). Windows that END in [start-horizon, start-gap) are positives
(strictly before onset); windows ending more than ``--far`` seconds from any event are controls. Split by video.
Reports ROC/PR-AUC, and lead time = how early before onset the score first crosses the threshold.
``--smoke-test-ucsd`` runs this exact code path on UCSD Ped2 anomaly onsets to verify it (NOT a fight result).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import RESULTS, ROOT, binary_metrics, build_windows, dump, load_clip, load_manifest, plt
from backend import config
from backend.features.extractor import HAND_NAMES
from backend.features.window import aggregate_hand, make_windows
from backend.prediction.anomaly import AnomalyModel
from backend.prediction.fight import FightModel
from backend.prediction.risk import DEFAULT_CONFIG, IX, RiskEngine, RiskState

OUT = RESULTS / "risk"
MODEL_DIR = ROOT / "models" / "risk_prediction"
log = logging.getLogger("train_risk")


def window_quantities(h):
    """The scalar quantities each indicator thresholds on (mirrors RiskEngine.indicators)."""
    t = np.arange(len(h)); t = (t - t.mean()) / (t.std() + 1e-9)
    m = h[:, IX["flow_in_persons_max"]]
    inter = h[:, IX["interact_flow"]]
    contact = (h[:, IX["max_pair_iou"]] > DEFAULT_CONFIG["thr"]["contact_iou"]) | \
              (h[:, IX["min_pair_dist"]] < DEFAULT_CONFIG["thr"]["contact_dist"])
    return {"closing_speed": h[:, IX["closing_speed_max"]].max(), "contact_frac": float(contact.mean()),
            "interact_flow": inter[inter > 0].mean() if (inter > 0).any() else 0.0,
            "motion_slope": float((t * (m - m.mean())).mean()),
            "accel": h[:, IX["accel_max"]].max(), "aspect_rate": h[:, IX["aspect_change_max"]].max(),
            "multi": (h[:, IX["n_persons"]] >= 2).mean() > 0.3}


def score_windows(engine, W, fm, am):
    out = []
    for w in W:
        fp = fm.predict_proba(w["hand"], w["emb_g"], w["emb_f"])
        ap, _ = am.score(w["hand"])
        ind = engine.indicators(w["hand"])
        out.append((engine.fuse(ind, fp, ap), fp >= fm.threshold, ind))
    return out


def calibrate(a):
    fm = FightModel(config.FIGHT_MODEL)
    am = AnomalyModel(config.ANOMALY_MODEL)
    rows = load_manifest("fight_detection")
    lab = lambda r: 1 if r["label"] == "fight" else 0  # noqa: E731
    W = {s: build_windows([r for r in rows if r["split"] == s], lab, config.WINDOW_FRAMES, config.WINDOW_STRIDE)
         for s in ("train", "val", "test")}
    # 1. thresholds from normal training windows (multi-person windows only for interaction quantities)
    q = [window_quantities(w["hand"]) for w in W["train"] if w["y"] == 0]
    qm = [x for x in q if x["multi"]]
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    pct = {"closing_speed": 97, "contact_frac": 95, "interact_flow": 95, "motion_slope": 95, "accel": 99,
           "aspect_rate": 99}
    for k, p in pct.items():
        src = qm if k in ("closing_speed", "contact_frac", "interact_flow", "motion_slope") else q
        vals = np.array([x[k] for x in src], float)
        cfg["thr"][k] = float(max(np.percentile(vals, p), 1e-3)) if len(vals) else cfg["thr"][k]
    cfg["thr"]["contact_frac"] = float(min(cfg["thr"]["contact_frac"], 0.9))
    log.info("indicator thresholds from normal train windows: %s", json.dumps(cfg["thr"]))
    path = MODEL_DIR / "risk_config.json"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 2a. evidence check on VALIDATION: an indicator that fires at least as often on normal windows as on fight
    #     windows carries no evidence on this data -> its weight is reduced to a floor (kept as an explanation).
    path.write_text(json.dumps(cfg))
    eng0 = RiskEngine(path)
    yv = np.array([w["y"] for w in W["val"]])
    ind_v = [eng0.indicators(w["hand"]) for w in W["val"]]
    evidence = {}
    for k in ind_v[0]:
        fr_f = float(np.mean([d[k] >= 0.5 for d, y in zip(ind_v, yv) if y == 1]))
        fr_n = float(np.mean([d[k] >= 0.5 for d, y in zip(ind_v, yv) if y == 0]))
        evidence[k] = {"fire_rate_fight_val": fr_f, "fire_rate_normal_val": fr_n}
        if fr_f + fr_n > 0.01:  # indicator observed on validation -> scale by its discriminative power
            ratio = float(np.clip((fr_f - fr_n) / max(fr_f, 1e-6), 0.0, 1.0))
            cfg["w"][k] = round(max(0.05, cfg["w"][k] * ratio), 4)
        evidence[k]["weight"] = cfg["w"][k]
    log.info("indicator evidence on validation: %s", json.dumps(evidence))

    # 2b. tune weight scale for behavioural indicators + level cut-offs on validation
    best = None
    base_w = dict(cfg["w"])
    for scale in (0.6, 0.8, 1.0, 1.2):
        cfg["w"] = {k: (v if k == "fight" else min(v * scale, 0.9)) for k, v in base_w.items()}
        path.write_text(json.dumps(cfg))
        eng = RiskEngine(path)
        sv = score_windows(eng, W["val"], fm, am)
        s = np.array([x[0] for x in sv]); y = np.array([w["y"] for w in W["val"]])
        hi = float(np.percentile(s[y == 0], 95))  # HIGH cut-off: <= 5 % normal val windows
        hi = float(np.clip(max(hi, 55.0), 55.0, 90.0))
        med = float(np.clip(np.percentile(s[y == 0], 80), 25.0, hi - 10))
        tpr = float((s[y == 1] >= hi).mean())
        log.info("scale %.1f -> HIGH cut %.1f MEDIUM cut %.1f | val fight windows >= HIGH: %.3f", scale, hi, med, tpr)
        if best is None or tpr > best[0] + 1e-9:
            best = (tpr, scale, hi, med, dict(cfg["w"]))
    _, scale, hi, med, w = best
    cfg["w"], cfg["levels"] = w, {"medium": med, "high": hi}
    cfg["meta"] = {"mode": "calibrated_indicator_fusion", "validated_pre_fight_probability": False,
                   "weight_scale": scale, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "note": "Thresholds from normal training windows; cut-offs tuned on validation. Not a "
                           "probability of a future fight (no pre-event annotations available)."}
    path.write_text(json.dumps(cfg, indent=2))
    eng = RiskEngine(path)

    # 3. test-set evaluation
    rows_te = {r["clip_id"]: r for r in rows if r["split"] == "test"}
    st = score_windows(eng, W["test"], fm, am)
    res = {"levels": cfg["levels"], "weights": cfg["w"], "thresholds": cfg["thr"], "indicator_evidence_val": evidence}

    def dist(scores, fights):
        lv = np.array([eng.level(s, f) for s, f in zip(scores, fights)])
        return {L: float((lv == L).mean()) for L in ("LOW", "MEDIUM", "HIGH", "CRITICAL")}

    yt = np.array([w["y"] for w in W["test"]])
    s = np.array([x[0] for x in st]); f = np.array([x[1] for x in st])
    res["test_normal_windows"] = dist(s[yt == 0], f[yt == 0])
    res["test_fight_windows"] = dist(s[yt == 1], f[yt == 1])
    hard = np.array([w["dataset"] == "airtlab" and w["y"] == 0 for w in W["test"]])
    res["test_airtlab_hard_negatives(hug/highfive/...)"] = dist(s[hard], f[hard])
    res["test_window_count"] = {"normal": int((yt == 0).sum()), "fight": int((yt == 1).sum()), "hard_neg": int(hard.sum())}
    res["risk_score_auc_fight_vs_normal_windows"] = binary_metrics(yt, s, hi).get("roc_auc")
    # indicator firing rates
    names = list(st[0][2].keys())
    res["indicator_fire_rate(>=0.5)"] = {
        n: {"normal": float(np.mean([x[2][n] >= 0.5 for x, y in zip(st, yt) if y == 0])),
            "fight": float(np.mean([x[2][n] >= 0.5 for x, y in zip(st, yt) if y == 1]))} for n in names}
    # dense-crowd footage NEVER seen in training: UCSD Ped2 TEST videos (pedestrian crowds; the only anomalies
    # are bikes/skaters/carts – none are fights) – crowd density must not raise the risk level
    crowd = [r for r in load_manifest("crowd_anomaly") if r["split"] == "test"]
    Wc = build_windows(crowd, lambda r: 0, config.WINDOW_FRAMES, config.WINDOW_STRIDE)
    sc = score_windows(eng, Wc, fm, am)
    res["ucsd_test_crowd_windows(no fights)"] = dist([x[0] for x in sc], [x[1] for x in sc])
    res["ucsd_mean_persons_per_frame"] = float(np.mean([w["hand"][:, 0].mean() for w in Wc]))
    # plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s[yt == 0], bins=25, alpha=0.6, density=True, label="non-fight test windows")
    ax.hist(s[yt == 1], bins=25, alpha=0.6, density=True, label="fight test windows")
    ax.hist([x[0] for x in sc], bins=25, alpha=0.5, density=True, label="UCSD test crowd windows (no fights)")
    ax.axvline(med, color="orange", ls="--", label=f"MEDIUM ≥ {med:.0f}")
    ax.axvline(hi, color="red", ls="--", label=f"HIGH ≥ {hi:.0f}")
    ax.set(xlabel="escalation risk score (0–100)", ylabel="density", title="Risk score distribution (test)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT / "risk_score_distribution.png", dpi=130)
    plt.close(fig)
    dump(res, OUT / "metrics.json")
    log.info(json.dumps(res, indent=2))


# ------------------------------------------------------------------------ supervised pre-event mode
def pre_event_dataset(items, horizon, gap, far, fm, am, win=config.WINDOW_FRAMES, stride=config.WINDOW_STRIDE):
    """items: list of (video_key, cached clip dict, [ (start_s, end_s), ... ]). Returns X, y, groups, meta."""
    X, y, g, info = [], [], [], []
    for key, c, events in items:
        n = len(c["hand"])
        for s, e in make_windows(n, win, stride, win):
            tend = float(c["t"][e - 1])
            label = None
            if not events:
                label = 0
            else:
                for (a, b) in events:
                    if a - horizon <= tend < a - gap:
                        label = 1
                if label is None and all(abs(tend - a) > far and abs(tend - b) > far and not (a <= tend <= b)
                                         for a, b in events):
                    label = 0
            if label is None:
                continue
            h = c["hand"][s:e]
            fp = fm.predict_proba(h, c["emb_g"][s:e].astype(np.float32), c["emb_f"][s:e].astype(np.float32)) if fm else 0.0
            ap = am.score(h)[0] if am else 0.0
            X.append(np.concatenate([aggregate_hand(h), [fp, ap]])); y.append(label); g.append(key)
            info.append((key, tend, events))
    return np.array(X, np.float32), np.array(y), np.array(g), info


def supervised(items, horizon, gap, far, tag):
    fm = FightModel(config.FIGHT_MODEL) if config.FIGHT_MODEL.exists() else None
    am = AnomalyModel(config.ANOMALY_MODEL) if config.ANOMALY_MODEL.exists() else None
    X, y, g, info = pre_event_dataset(items, horizon, gap, far, fm, am)
    keys = sorted(set(g))
    rng = np.random.default_rng(0)
    pos_keys = sorted({k for k, yy in zip(g, y) if yy == 1}); neg_keys = [k for k in keys if k not in pos_keys]
    rng.shuffle(pos_keys); rng.shuffle(neg_keys)
    te_keys = set(pos_keys[: max(1, len(pos_keys) // 3)] + neg_keys[: max(1, len(neg_keys) // 3)])
    te = np.array([k in te_keys for k in g])
    if y[~te].sum() == 0 or y[te].sum() == 0:
        raise SystemExit("not enough pre-event windows in train/test – need more annotated events")
    sc = StandardScaler().fit(X[~te])
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(sc.transform(X[~te]), y[~te])
    p = clf.predict_proba(sc.transform(X[te]))[:, 1]
    thr = 0.5
    met = binary_metrics(y[te], p, thr)
    # lead time per test event: earliest pre-event window (before onset) with p >= thr
    leads = {}
    for (key, tend, events), pi, yy in zip([i for i, t in zip(info, te) if t], p, y[te]):
        if yy == 1 and pi >= thr:
            a = min(ev[0] for ev in events if ev[0] - horizon <= tend < ev[0] - gap)
            leads[(key, a)] = max(leads.get((key, a), 0.0), a - tend)
    n_events = len({(k, ev[0]) for (k, t, evs), tt in zip(info, te) if tt for ev in evs})
    out = {"mode": tag, "horizon_s": horizon, "gap_s": gap, "train_windows": int((~te).sum()),
           "test_windows": int(te.sum()), "test_positive_windows": int(y[te].sum()), "metrics": met,
           "events_in_test": n_events, "events_warned_before_onset": len(leads),
           "lead_time_s": {"mean": float(np.mean(list(leads.values()))) if leads else None,
                           "max": float(np.max(list(leads.values()))) if leads else None}}
    feat_names = [f"{n}__{s}" for s in ("mean", "std", "max", "slope") for n in HAND_NAMES] + ["fight_prob", "anomaly_pct"]
    coef = sorted(zip(feat_names, clf.coef_[0]), key=lambda kv: -abs(kv[1]))[:10]
    out["top_coefficients"] = [(n, float(c)) for n, c in coef]
    return out, (sc, clf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=str)
    ap.add_argument("--smoke-test-ucsd", action="store_true")
    ap.add_argument("--horizon", type=float, default=10.0)
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--far", type=float, default=20.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "training_log.txt", "a")])
    if a.smoke_test_ucsd:
        items = []
        for r in load_manifest("crowd_anomaly"):
            c = load_clip(r["clip_id"])
            ev = [(x / 10.0, y / 10.0) for x, y in json.loads(r["meta"]).get("anomaly_ranges", [])]
            # only events with a genuine pre-onset period (onset after 2.5 s) or normal clips are usable
            if c is not None and (not ev or ev[0][0] >= 2.5):
                items.append((r["clip_id"], c, ev))
        res, _ = supervised(items, horizon=a.horizon if a.horizon < 10 else 4.0, gap=0.5, far=3.0,
                            tag="SMOKE TEST on UCSD Ped2 anomaly onsets (pipeline verification only – not fights)")
        dump(res, OUT / "smoke_test_ucsd_pre_event.json")
        log.info(json.dumps(res, indent=2))
        return
    if a.annotations:
        from backend.features.extractor import FeatureExtractor, iter_video_frames
        fe = FeatureExtractor()
        ev = {}
        for row in csv.DictReader(open(a.annotations, encoding="utf-8")):
            lst = ev.setdefault(row["video_path"], [])
            if row.get("event_start_s"):
                lst.append((float(row["event_start_s"]), float(row["event_end_s"])))
        items = []
        for vp, events in ev.items():
            fe.reset()
            H, G, F, T = [], [], [], []
            for t, frame, _ in iter_video_frames(vp):
                r = fe.step(frame, t)
                H.append(r.hand); G.append(r.emb_global); F.append(r.emb_focus); T.append(t)
            items.append((vp, {"hand": np.array(H), "emb_g": np.array(G), "emb_f": np.array(F), "t": np.array(T)}, events))
        res, (sc, clf) = supervised(items, a.horizon, a.gap, a.far, "supervised pre-event model")
        np.savez(MODEL_DIR / "pre_event_model.npz", mean=sc.mean_, scale=sc.scale_, coef=clf.coef_[0],
                 intercept=clf.intercept_)
        dump(res, OUT / "pre_event_metrics.json")
        log.info(json.dumps(res, indent=2))
        return
    calibrate(a)


if __name__ == "__main__":
    main()
