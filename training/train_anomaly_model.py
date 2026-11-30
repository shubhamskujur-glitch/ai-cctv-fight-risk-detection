"""Train and evaluate the unsupervised crowd/behaviour anomaly models.

Experiment A – scene-specific benchmark (UCSD Ped2):
    fit on Ped2 *training* clips (normal only), threshold from 3 held-out normal training clips,
    evaluate frame-level ROC-AUC / PR-AUC on the 12 official test clips (bikes, skaters, carts).

Experiment B – generic deployable model (shipped with the app):
    fit on pooled normal windows: Ped2 train + non-fight clips (SCFD, AIRTLab) of the *train* split.
    evaluated (i) cross-scene on Ped2 test frames, (ii) on fight vs non-fight *test* clips (fights treated as
    anomalies), and (iii) false-alarm rate on held-out normal windows.

Candidates: Mahalanobis (Ledoit-Wolf covariance), k-NN distance, PCA reconstruction error.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA as SkPCA
from sklearn.preprocessing import StandardScaler

from common import (RESULTS, ROOT, binary_metrics, build_windows, dump, load_clip, load_manifest, plot_curves,
                    plt)
from backend import config
from backend.features.window import aggregate_hand
from backend.prediction.anomaly import AnomalyModel
from backend.prediction.nn import save_npz

OUT = RESULTS / "anomaly"
MODEL_DIR = ROOT / "models" / "anomaly_detection"
log = logging.getLogger("train_anomaly")
WIN = 8  # 1 s trailing window for frame-level scoring
SEED = 3


def clip_frame_feats(clip_id, use_grid, win=WIN):
    """Trailing-window features for every analysed frame of a clip."""
    c = load_clip(clip_id)
    if c is None:
        return None, None
    X = []
    for i in range(len(c["hand"])):
        s = max(0, i - win + 1)
        x = aggregate_hand(c["hand"][s:i + 1])
        if use_grid:
            g = c["grid"][s:i + 1]
            x = np.concatenate([x, g.mean(0), g.max(0)])
        X.append(x)
    return np.array(X, np.float32), c["src"]


def fit_model(kind, Xtr, k=5, n_pca=12):
    sc = StandardScaler().fit(Xtr)
    scale = np.where(sc.scale_ == 0, 1, sc.scale_)
    Z = (Xtr - sc.mean_) / scale
    keep = np.where(Z.std(0) > 1e-6)[0]
    Z = Z[:, keep]
    arr = {"mean": sc.mean_.astype(np.float32), "scale": scale.astype(np.float32), "cols": keep.astype(np.int64)}
    meta = {"type": kind}
    if kind == "mahalanobis":
        lw = LedoitWolf().fit(Z)
        arr.update(mu=lw.location_.astype(np.float32), precision=lw.precision_.astype(np.float32))
    elif kind == "knn":
        rng = np.random.default_rng(SEED)
        bank = Z if len(Z) <= 4000 else Z[rng.choice(len(Z), 4000, replace=False)]
        arr["bank"] = bank.astype(np.float32); meta["k"] = k
    elif kind == "pca":
        p = SkPCA(min(n_pca, Z.shape[1] - 1), random_state=SEED).fit(Z)
        arr.update(pmean=p.mean_.astype(np.float32), components=p.components_.astype(np.float32))
    return meta, arr


def build(meta, arr, ref_raw_fn, tmp):
    arr = dict(arr); arr["ref_scores"] = np.zeros(1, np.float32)
    save_npz(tmp, meta, arr)
    m = AnomalyModel(tmp)
    ref = ref_raw_fn(m)
    arr["ref_scores"] = np.sort(ref).astype(np.float32)
    save_npz(tmp, meta, arr)
    return AnomalyModel(tmp), arr


def ucsd_eval(model, rows, use_grid, smooth=2.0):
    ys, ss = [], []
    per_clip = []
    for r in rows:
        X, src = clip_frame_feats(r["clip_id"], use_grid)
        if X is None:
            continue
        meta = json.loads(r["meta"])
        lab = np.zeros(int(r["frames"]) + 1, int)
        for a, b in meta.get("anomaly_ranges", []):
            lab[a - 1:b] = 1  # .m files are 1-based inclusive
        y = lab[src]
        s = model.raw(X)
        s = gaussian_filter1d(s, smooth) if smooth else s
        ys.append(y); ss.append(s); per_clip.append((r["clip_id"], y, s))
    return np.concatenate(ys), np.concatenate(ss), per_clip


def main():
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "training_log.txt", "w")])
    t0 = time.time()
    crowd = load_manifest("crowd_anomaly")
    tr = [r for r in crowd if r["split"] == "train"]; va = [r for r in crowd if r["split"] == "val"]
    te = [r for r in crowd if r["split"] == "test"]
    results = {"A_ucsd_scene_specific": {}, "B_generic": {}}
    tmp = OUT / "_tmp.npz"

    # ---------------- Experiment A
    curvesA = {}
    for use_grid in (False, True):
        Xtr = np.concatenate([clip_frame_feats(r["clip_id"], use_grid)[0] for r in tr])
        Xva = np.concatenate([clip_frame_feats(r["clip_id"], use_grid)[0] for r in va])
        for kind in ("mahalanobis", "knn", "pca"):
            meta, arr = fit_model(kind, Xtr)
            meta["use_grid"] = use_grid
            model, _ = build(meta, arr, lambda m: m.raw(Xva), tmp)
            y, s, _ = ucsd_eval(model, te, use_grid)
            thr = float(model.ref[int(0.99 * (len(model.ref) - 1))])
            name = f"{kind}{'+grid' if use_grid else ''}"
            met = binary_metrics(y, s, thr)
            results["A_ucsd_scene_specific"][name] = met
            curvesA[name] = (y, s)
            log.info("A %-18s frame ROC-AUC %.3f PR-AUC %.3f (thr@99%% normal-val: rec %.3f fpr %.3f)",
                     name, met["roc_auc"], met["pr_auc"], met["recall"], met["fpr"])
    plot_curves(curvesA, OUT / "ucsd_ped2_roc_pr.png", "UCSD Ped2 frame-level (scene-specific)")

    # ---------------- Experiment B (generic, deployable)
    fight = load_manifest("fight_detection")
    lab = lambda r: 1 if r["label"] == "fight" else 0  # noqa: E731
    normal_tr = [r for r in fight if r["split"] == "train" and r["label"] == "non_fight"]
    normal_va = [r for r in fight if r["split"] == "val" and r["label"] == "non_fight"]
    Wn_tr = build_windows(normal_tr, lab, config.WINDOW_FRAMES, 4)
    Wn_va = build_windows(normal_va, lab, config.WINDOW_FRAMES, 4)
    Wte = build_windows([r for r in fight if r["split"] == "test"], lab, config.WINDOW_FRAMES, 4)
    Uw_tr = build_windows(tr, lambda r: 0, config.WINDOW_FRAMES, 8)
    Uw_va = build_windows(va, lambda r: 0, config.WINDOW_FRAMES, 8)
    Xg_tr = np.stack([aggregate_hand(w["hand"]) for w in Wn_tr + Uw_tr])
    Xg_va = np.stack([aggregate_hand(w["hand"]) for w in Wn_va + Uw_va])
    Xte = np.stack([aggregate_hand(w["hand"]) for w in Wte]); yte = np.array([w["y"] for w in Wte])
    best, curvesB = None, {}
    for kind in ("mahalanobis", "knn", "pca"):
        meta, arr = fit_model(kind, Xg_tr)
        meta.update({"use_grid": False, "threshold_percentile": 0.99})
        model, arr2 = build(meta, arr, lambda m: m.raw(Xg_va), tmp)
        # clip-level fight-vs-normal on the TEST split (fights as anomalies)
        sw = model.raw(Xte)
        d = {}
        for w, s in zip(Wte, sw):
            d.setdefault(w["clip_id"], [w["y"], []])[1].append(s)
        yc = np.array([v[0] for v in d.values()]); sc = np.array([np.mean(v[1]) for v in d.values()])
        y, s, _ = ucsd_eval(model, te, False)
        thr = float(model.ref[int(0.99 * (len(model.ref) - 1))])
        normal_te = sw[yte == 0]
        res = {"fight_vs_normal_test_clips": binary_metrics(yc, sc, thr),
               "ucsd_ped2_cross_scene_frames": binary_metrics(y, s, thr),
               "false_alarm_rate_normal_test_windows@p99": float((normal_te > thr).mean()),
               "false_alarm_rate_normal_test_windows@p95": float(
                   (normal_te > float(model.ref[int(0.95 * (len(model.ref) - 1))])).mean())}
        results["B_generic"][kind] = res
        curvesB[f"{kind} fight-vs-normal"] = (yc, sc)
        # selection uses VALIDATION only: separation of val fight windows vs val normal
        Wv = build_windows([r for r in fight if r["split"] == "val"], lab, config.WINDOW_FRAMES, 4)
        from sklearn.metrics import roc_auc_score
        sv = model.raw(np.stack([aggregate_hand(w["hand"]) for w in Wv]))
        vscore = roc_auc_score([w["y"] for w in Wv], sv)
        res["val_selection_auc"] = float(vscore)
        log.info("B %-12s val-sel AUC %.3f | test fight-vs-normal AUC %.3f | Ped2 cross-scene AUC %.3f | FAR@p99 %.3f",
                 kind, vscore, res["fight_vs_normal_test_clips"]["roc_auc"],
                 res["ucsd_ped2_cross_scene_frames"]["roc_auc"], res["false_alarm_rate_normal_test_windows@p99"])
        if best is None or vscore > best[0]:
            best = (vscore, kind, meta, arr2)
    plot_curves(curvesB, OUT / "generic_fight_vs_normal_roc_pr.png", "generic anomaly model (test clips)")
    _, kind, meta, arr = best
    meta.update({"name": f"generic_{kind}", "analysis_fps": config.ANALYSIS_FPS, "window_frames": config.WINDOW_FRAMES,
                 "trained_on": "normal windows: UCSD Ped2 train + SCFD/AIRTLab non-fight train split",
                 "created": time.strftime("%Y-%m-%d %H:%M:%S"), "test_results": results["B_generic"][kind]})
    save_npz(MODEL_DIR / "anomaly_model.npz", meta, arr)
    tmp.unlink(missing_ok=True)

    # score distribution plot for the selected generic model
    m = AnomalyModel(MODEL_DIR / "anomaly_model.npz")
    p_n = m.percentile(m.raw(Xte[yte == 0])); p_f = m.percentile(m.raw(Xte[yte == 1]))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(p_n, bins=20, alpha=0.6, label="non-fight test windows", density=True)
    ax.hist(p_f, bins=20, alpha=0.6, label="fight test windows", density=True)
    ax.axvline(0.99, color="k", ls="--", lw=1, label="alert threshold (p99 of normal val)")
    ax.set(xlabel="anomaly percentile", ylabel="density", title=f"Generic anomaly model ({kind}) – test windows")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT / "anomaly_score_distribution.png", dpi=130)
    plt.close(fig)
    results["selected_generic"] = kind
    results["runtime_s"] = time.time() - t0
    dump(results, OUT / "metrics.json")
    log.info("selected generic anomaly model: %s", kind)


if __name__ == "__main__":
    main()
