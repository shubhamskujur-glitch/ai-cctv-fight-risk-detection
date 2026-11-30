"""Train, compare, calibrate and export the fight-detection model.

Candidates (all trained on the same group-level train split, selected on val, reported on test):
  lr_hand     – motion/interaction statistics -> logistic regression
  hgb_hand    – motion/interaction statistics -> gradient-boosted trees
  lr_cnn      – MobileNetV2 frame features, temporal pooling (CNN + pooling) -> logistic regression
  mlp_fusion  – hand + CNN(frame) + CNN(interaction region) -> MLP
  gru_seq     – per-frame sequence (hand + CNN features) -> GRU (CNN + GRU), NumPy BPTT
  ensemble    – average logit of the two best members

    python training/train_fight_model.py            # full run (≈10 min on 2 CPU cores)
    python training/train_fight_model.py --resume   # resume an interrupted GRU run from its checkpoint
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
from sklearn.decomposition import PCA as SkPCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from common import (RESULTS, ROOT, agg_arrays, binary_metrics, build_windows, dump, load_manifest,
                    pick_thresholds, plot_confusion, plot_curves, report_text, plt)
from backend import config
from backend.features.window import density_invariant, hand_window_names
from backend.prediction.fight import CLIP, FightModel
from backend.prediction.nn import GRUClassifier, save_npz, sigmoid

OUT = RESULTS / "fight"
MODEL_DIR = ROOT / "models" / "fight_detection"
CKPT = MODEL_DIR / "checkpoints"
log = logging.getLogger("train_fight")
SEED = 7
WIN, TRAIN_STRIDE, EVAL_STRIDE = config.WINDOW_FRAMES, 8, config.WINDOW_STRIDE


# --------------------------------------------------------------------------- preprocessing
class Pre:
    """Fitted preprocessing for all blocks (exported with prefix ``pre_``)."""
    def fit(self, Wtr, Htr, Gtr, Ftr, n_g=96, n_f=48, s_g=48, s_f=24):
        self.hs = StandardScaler().fit(Htr)
        self.pg = SkPCA(n_g, random_state=SEED).fit(Gtr)
        self.pf = SkPCA(n_f, random_state=SEED).fit(Ftr)
        self.sg = StandardScaler().fit(self.pg.transform(Gtr))
        self.sf = StandardScaler().fit(self.pf.transform(Ftr))
        fh = np.concatenate([density_invariant(w["hand"]) for w in Wtr]); fg = np.concatenate([w["emb_g"] for w in Wtr])
        ff = np.concatenate([w["emb_f"] for w in Wtr])
        self.qh = StandardScaler().fit(fh)
        self.qg = SkPCA(s_g, random_state=SEED).fit(fg)
        self.qf = SkPCA(s_f, random_state=SEED).fit(ff)
        seq = np.concatenate([self.qh.transform(fh), self.qg.transform(fg), self.qf.transform(ff)], 1)
        self.qp = StandardScaler().fit(seq)
        return self

    def arrays(self):
        sc = lambda s: np.where(s.scale_ == 0, 1, s.scale_).astype(np.float32)  # noqa: E731
        return {
            "pre_hand_mean": self.hs.mean_, "pre_hand_scale": sc(self.hs),
            "pre_embg_mean": self.pg.mean_, "pre_embg_comp": self.pg.components_,
            "pre_embg_smean": self.sg.mean_, "pre_embg_sscale": sc(self.sg),
            "pre_embf_mean": self.pf.mean_, "pre_embf_comp": self.pf.components_,
            "pre_embf_smean": self.sf.mean_, "pre_embf_sscale": sc(self.sf),
            "pre_seqh_mean": self.qh.mean_, "pre_seqh_scale": sc(self.qh),
            "pre_seqg_mean": self.qg.mean_, "pre_seqg_comp": self.qg.components_,
            "pre_seqf_mean": self.qf.mean_, "pre_seqf_comp": self.qf.components_,
            "pre_seqp_mean": self.qp.mean_, "pre_seqp_scale": sc(self.qp),
        }

    def blocks(self, H, G, F):
        c = lambda x: np.clip(x, -CLIP, CLIP)  # noqa: E731  (same input clipping as at inference)
        return {"hand": c(self.hs.transform(H)), "embg": c(self.sg.transform(self.pg.transform(G))),
                "embf": c(self.sf.transform(self.pf.transform(F)))}

    def seq(self, W, T=WIN):
        D = self.qp.mean_.shape[0]
        X = np.zeros((len(W), T, D), np.float32)
        M = np.zeros((len(W), T), np.float32)
        for i, w in enumerate(W):
            s = np.concatenate([self.qh.transform(density_invariant(w["hand"])), self.qg.transform(w["emb_g"]),
                                self.qf.transform(w["emb_f"])], 1)
            s = np.clip(self.qp.transform(s), -CLIP, CLIP)
            n = min(len(s), T)
            X[i, :n] = s[:n]; M[i, :n] = 1
        return X, M


# --------------------------------------------------------------------------- GRU training
def train_gru(Xtr, Mtr, ytr, Xva, Mva, yva, hidden=32, epochs=80, lr=3e-3, wd=1e-4, patience=12,
              resume=False, tag="gru"):
    rng = np.random.default_rng(SEED)
    P = GRUClassifier.init(Xtr.shape[2], hidden, rng)
    m = {k: np.zeros_like(v) for k, v in P.items()}; v = {k: np.zeros_like(v) for k, v in P.items()}
    start, best, best_P, bad, hist, step = 0, -1, None, 0, [], 0
    ck = CKPT / f"{tag}_last.npz"
    if resume and ck.exists():
        z = np.load(ck, allow_pickle=False)
        st = json.loads(str(z["__state__"]))
        P = {k[2:]: z[k] for k in z.files if k.startswith("P_")}
        m = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        v = {k[2:]: z[k] for k in z.files if k.startswith("v_")}
        best_P = {k[2:]: z[k] for k in z.files if k.startswith("B_")} or None
        start, best, bad, hist, step = st["epoch"], st["best"], st["bad"], st["hist"], st["step"]
        log.info("resumed %s from epoch %d", tag, start)
    pos_w = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    b1, b2, bs = 0.9, 0.999, 64
    from sklearn.metrics import roc_auc_score
    for ep in range(start, epochs):
        idx = rng.permutation(len(Xtr)); tl = 0.0
        for s in range(0, len(idx), bs):
            j = idx[s:s + bs]
            x = Xtr[j] + rng.normal(0, 0.15, Xtr[j].shape).astype(np.float32)   # feature noise augmentation
            mk = Mtr[j] * (rng.random(Mtr[j].shape) > 0.1)                         # random frame drop-out
            mk[:, 0] = Mtr[j][:, 0]
            y = ytr[j]
            lg, cache = GRUClassifier.forward(P, x, mk.astype(np.float32), cache=True)
            p = sigmoid(lg)
            w = np.where(y == 1, pos_w, 1.0)
            tl += float(-(w * (y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7))).sum())
            G = GRUClassifier.backward(P, (w * (p - y) / len(j)).astype(np.float32), cache, mk.astype(np.float32))
            step += 1
            for k in P:
                g = np.clip(G[k] + wd * P[k], -5, 5)
                m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g
                P[k] -= lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + 1e-8)
        lv, _ = GRUClassifier.forward(P, Xva, Mva)
        pv = sigmoid(lv)
        vl = float(-(yva * np.log(pv + 1e-7) + (1 - yva) * np.log(1 - pv + 1e-7)).mean())
        va = float(roc_auc_score(yva, pv))
        hist.append({"epoch": ep + 1, "train_loss": tl / len(Xtr), "val_loss": vl, "val_auc": va})
        if va > best + 1e-4:
            best, best_P, bad = va, {k: x.copy() for k, x in P.items()}, 0
        else:
            bad += 1
        CKPT.mkdir(parents=True, exist_ok=True)
        np.savez(ck, __state__=np.array(json.dumps({"epoch": ep + 1, "best": best, "bad": bad, "hist": hist,
                                                     "step": step})),
                 **{f"P_{k}": x for k, x in P.items()}, **{f"m_{k}": x for k, x in m.items()},
                 **{f"v_{k}": x for k, x in v.items()}, **{f"B_{k}": x for k, x in (best_P or {}).items()})
        log.info("[%s] epoch %d train_loss %.4f val_loss %.4f val_auc %.4f", tag, ep + 1, tl / len(Xtr), vl, va)
        if bad >= patience:
            log.info("[%s] early stopping at epoch %d (best val AUC %.4f)", tag, ep + 1, best)
            break
    return best_P, hist


# --------------------------------------------------------------------------- export helpers
def export_member(kind, model, prefix):
    if kind == "logreg":
        return {f"{prefix}coef": model.coef_.ravel().astype(np.float32),
                f"{prefix}intercept": model.intercept_.astype(np.float32)}
    if kind == "mlp":
        a = {}
        for i, (W, b) in enumerate(zip(model.coefs_, model.intercepts_)):
            a[f"{prefix}W{i}"], a[f"{prefix}b{i}"] = W.astype(np.float32), b.astype(np.float32)
        return a
    if kind == "hgb":
        nodes, roots, off = [], [], 0
        for it in model._predictors:
            nd = it[0].nodes
            roots.append(off)
            nd = nd.copy()
            nd["left"] = np.where(nd["is_leaf"], 0, nd["left"] + off)
            nd["right"] = np.where(nd["is_leaf"], 0, nd["right"] + off)
            nodes.append(nd); off += len(nd)
        n = np.concatenate(nodes)
        return {f"{prefix}feature": n["feature_idx"].astype(np.int64), f"{prefix}threshold": n["num_threshold"],
                f"{prefix}left": n["left"].astype(np.int64), f"{prefix}right": n["right"].astype(np.int64),
                f"{prefix}is_leaf": n["is_leaf"].astype(bool), f"{prefix}value": n["value"],
                f"{prefix}missing_left": n["missing_go_to_left"].astype(bool),
                f"{prefix}roots": np.array(roots, np.int64),
                f"{prefix}baseline": np.ravel(model._baseline_prediction).astype(np.float64)}
    if kind == "gru":
        return {f"{prefix}{k}": v for k, v in model.items()}
    raise ValueError(kind)


def clip_scores(W, p):
    """Aggregate window probabilities to a clip score (mean)."""
    d = {}
    for w, pi in zip(W, p):
        d.setdefault(w["clip_id"], [w["y"], w["dataset"], []])[2].append(pi)
    ids = sorted(d)
    return ids, np.array([d[i][0] for i in ids]), np.array([np.mean(d[i][2]) for i in ids]), [d[i][1] for i in ids]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--no-aug", action="store_true", help="ignore augmented training copies")
    ap.add_argument("--no-crowd", action="store_true", help="do not add UCSD Ped2 crowd clips as non-fight data")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "training_log.txt", "w")])
    t_start = time.time()
    rows = load_manifest("fight_detection")
    if not a.no_crowd:
        # UCSD Ped2 pedestrian crowds = dense, calm, non-fight scenes (official train/val/test split kept)
        crowd = [dict(r, label="non_fight") for r in load_manifest("crowd_anomaly")]
        rows = rows + crowd
    lab = lambda r: 1 if r["label"] == "fight" else 0  # noqa: E731
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    Wtr = build_windows(split["train"], lab, WIN, TRAIN_STRIDE, include_aug=not a.no_aug)
    Wva = build_windows(split["val"], lab, WIN, EVAL_STRIDE)
    Wte = build_windows(split["test"], lab, WIN, EVAL_STRIDE)
    log.info("windows train/val/test = %d/%d/%d (clips %d/%d/%d; %d augmented train windows)", len(Wtr), len(Wva),
             len(Wte), *[len(split[s]) for s in ("train", "val", "test")], sum(w["aug"] for w in Wtr))
    ytr, yva, yte = (np.array([w["y"] for w in W], np.float32) for W in (Wtr, Wva, Wte))
    Htr, Gtr, Ftr = agg_arrays(Wtr); Hva, Gva, Fva = agg_arrays(Wva); Hte, Gte, Fte = agg_arrays(Wte)

    pre = Pre().fit(Wtr, Htr, Gtr, Ftr)
    Btr, Bva, Bte = pre.blocks(Htr, Gtr, Ftr), pre.blocks(Hva, Gva, Fva), pre.blocks(Hte, Gte, Fte)
    cat = lambda B, names: np.concatenate([B[n] for n in names], 1)  # noqa: E731
    from sklearn.metrics import average_precision_score, roc_auc_score

    def val_score(p):
        _, yc, pc, _ = clip_scores(Wva, p)
        return 0.5 * (roc_auc_score(yc, pc) + average_precision_score(yc, pc))

    cands = {}
    # ---- logistic regression on hand features
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Btr["hand"], ytr)
        s = val_score(m.decision_function(Bva["hand"]))
        if best is None or s > best[0]:
            best = (s, C, m)
    cands["lr_hand"] = {"kind": "logreg", "blocks": ["hand"], "model": best[2], "hp": {"C": best[1]}}
    # ---- gradient boosting on hand features
    best = None
    for lr_ in (0.05, 0.1):
        for depth in (3, 5):
            m = HistGradientBoostingClassifier(learning_rate=lr_, max_depth=depth, max_iter=200, l2_regularization=1.0,
                                               class_weight="balanced", random_state=SEED).fit(Btr["hand"], ytr)
            s = val_score(m.decision_function(Bva["hand"]))
            if best is None or s > best[0]:
                best = (s, {"learning_rate": lr_, "max_depth": depth}, m)
    cands["hgb_hand"] = {"kind": "hgb", "blocks": ["hand"], "model": best[2], "hp": best[1]}
    # ---- CNN + temporal pooling
    best = None
    for C in (0.003, 0.01, 0.03, 0.1):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Btr["embg"], ytr)
        s = val_score(m.decision_function(Bva["embg"]))
        if best is None or s > best[0]:
            best = (s, C, m)
    cands["lr_cnn"] = {"kind": "logreg", "blocks": ["embg"], "model": best[2], "hp": {"C": best[1]}}
    # ---- fusion MLP
    fb = ["hand", "embg", "embf"]
    best = None
    for hid in ((64,), (128, 32)):
        for alpha in (1e-3, 1e-2, 1e-1):
            m = MLPClassifier(hid, alpha=alpha, max_iter=400, learning_rate_init=1e-3, random_state=SEED)
            # class balance via sample duplication of the minority class
            Xb, yb = cat(Btr, fb), ytr
            minority = 1 if yb.sum() < len(yb) / 2 else 0
            extra = int(abs((yb == minority).sum() - (yb != minority).sum()))
            idx_min = np.where(yb == minority)[0]
            dup = np.random.default_rng(SEED).choice(idx_min, extra, replace=True) if extra else np.array([], int)
            m.fit(np.concatenate([Xb, Xb[dup]]), np.concatenate([yb, yb[dup]]))
            s = val_score(m.predict_proba(cat(Bva, fb))[:, 1])
            if best is None or s > best[0]:
                best = (s, {"hidden": hid, "alpha": alpha}, m)
    cands["mlp_fusion"] = {"kind": "mlp", "blocks": fb, "model": best[2], "hp": best[1]}
    # ---- CNN + GRU
    Xtr, Mtr = pre.seq(Wtr); Xva, Mva = pre.seq(Wva); Xte, Mte = pre.seq(Wte)
    gP, ghist = train_gru(Xtr, Mtr, ytr, Xva, Mva, yva, resume=a.resume)
    cands["gru_seq"] = {"kind": "gru", "blocks": ["seq"], "model": gP, "hp": {"hidden": 32, "epochs_run": len(ghist)}}

    # ---- logits for every candidate via the exported NumPy inference path (guarantees train/deploy parity)
    pre_arrays = pre.arrays()

    def to_model(names):
        meta, arrays = {"members": [], "calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5}, dict(pre_arrays)
        for i, n in enumerate(names):
            c = cands[n]
            pfx = f"m{i}_"
            mm = {"name": n, "type": c["kind"], "blocks": c["blocks"], "prefix": pfx}
            if c["kind"] == "mlp":
                mm["n_layers"] = len(c["model"].coefs_)
            meta["members"].append(mm)
            arrays.update(export_member(c["kind"], c["model"], pfx))
        return meta, arrays

    def logits_of(meta, arrays, W):
        tmp = OUT / "_tmp_model.npz"
        save_npz(tmp, meta, arrays)
        fm = FightModel(tmp)
        return np.array([fm.raw_logit(w["hand"], w["emb_g"], w["emb_f"]) for w in W])

    # parity check sklearn vs numpy for tree + mlp
    for n in ("hgb_hand", "mlp_fusion"):
        meta, arr = to_model([n])
        lg = logits_of(meta, arr, Wva[:50])
        if n == "hgb_hand":
            ref = cands[n]["model"].decision_function(Bva["hand"][:50])
            assert np.allclose(lg, ref, atol=1e-3), f"export parity failed for {n}: {np.abs(lg - ref).max()}"
        else:  # compare probabilities (logits of saturated predictions are not recoverable from predict_proba)
            ref = cands[n]["model"].predict_proba(cat(Bva, fb)[:50])[:, 1]
            assert np.allclose(sigmoid(lg), ref, atol=1e-4), f"export parity failed for {n}: {np.abs(sigmoid(lg) - ref).max()}"
    log.info("export parity checks passed (HGB, MLP)")

    val_logits, results = {}, {}
    for n in cands:
        meta, arr = to_model([n])
        val_logits[n] = logits_of(meta, arr, Wva)
        results[n] = {"val_score": float(val_score(val_logits[n])), "hp": cands[n]["hp"]}
    ranked = sorted(results, key=lambda k: -results[k]["val_score"])
    ens = ranked[:2]
    meta_e, arr_e = to_model(ens)
    val_logits["ensemble"] = logits_of(meta_e, arr_e, Wva)
    results["ensemble"] = {"val_score": float(val_score(val_logits["ensemble"])), "hp": {"members": ens}}
    chosen = max(results, key=lambda k: results[k]["val_score"])
    log.info("validation ranking: %s", json.dumps({k: round(v["val_score"], 4) for k, v in results.items()}))
    log.info("selected: %s", chosen)

    # ---- evaluate all candidates on val/test (clip-level + window-level), calibrated individually
    comparison, test_curves = [], {}
    final = None
    for n in list(cands) + ["ensemble"]:
        meta, arr = to_model(ens if n == "ensemble" else [n])
        lv = val_logits[n]
        cal = LogisticRegression(C=1e4).fit(lv[:, None], yva)
        ca, cb = float(cal.coef_[0, 0]), float(cal.intercept_[0])
        pv = sigmoid(ca * lv + cb)
        _, ycv, pcv, _ = clip_scores(Wva, pv)
        t_f1, t_rec = pick_thresholds(ycv, pcv, 0.9)
        lt = logits_of(meta, arr, Wte)
        pt = sigmoid(ca * lt + cb)
        ids, yct, pct, dsets = clip_scores(Wte, pt)
        row = {"model": n, "val_score": results[n]["val_score"], "hp": results[n]["hp"],
               "test_clip": binary_metrics(yct, pct, t_f1),
               "test_clip_high_recall": binary_metrics(yct, pct, t_rec),
               "test_window": binary_metrics(yte, pt, t_f1),
               "val_clip": binary_metrics(ycv, pcv, t_f1)}
        comparison.append(row)
        test_curves[n] = (yct, pct)
        if n == chosen:
            meta["calibration"] = {"a": ca, "b": cb}
            meta["threshold"], meta["threshold_high_recall"] = t_f1, t_rec
            final = (meta, arr, ids, yct, pct, dsets, pt, row)

    # ---- export chosen model
    meta, arr, ids, yct, pct, dsets, pt, row = final
    meta.update({"name": chosen, "analysis_fps": config.ANALYSIS_FPS, "window_frames": WIN,
                 "detector": config.DETECTOR_NAME, "hand_features": hand_window_names(),
                 "trained_on": ["scfd", "airtlab"] + ([] if a.no_crowd else ["ucsd_ped2 (non-fight crowds)"]), "augmented": not a.no_aug, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "test_metrics_clip": row["test_clip"]})
    save_npz(MODEL_DIR / "fight_model.npz", meta, arr)
    # reload and verify the saved file reproduces the reported numbers
    fm = FightModel(MODEL_DIR / "fight_model.npz")
    p_chk = np.array([fm.predict_proba(w["hand"], w["emb_g"], w["emb_f"]) for w in Wte])
    assert np.allclose(p_chk, pt, atol=1e-5), "saved model does not reproduce evaluation"
    (OUT / "_tmp_model.npz").unlink(missing_ok=True)

    # ---- per-dataset breakdown, reports, plots
    per_ds = {}
    for d in sorted(set(dsets)):
        k = np.array([x == d for x in dsets])
        per_ds[d] = binary_metrics(yct[k], pct[k], meta["threshold"])
    (OUT / "classification_report.txt").write_text(
        f"Selected model: {chosen}\nThreshold (F1-optimal on val): {meta['threshold']:.4f}\n\n"
        f"TEST – clip level\n{report_text(yct, pct, meta['threshold'])}\n"
        f"TEST – clip level, high-recall threshold {meta['threshold_high_recall']:.4f}\n"
        f"{report_text(yct, pct, meta['threshold_high_recall'])}\n"
        f"TEST – window level (2 s windows)\n{report_text(yte, pt, meta['threshold'])}")
    plot_confusion(row["test_clip"]["confusion_matrix"], OUT / "confusion_matrix_test.png",
                   f"Fight detector ({chosen}) – test clips")
    plot_confusion(row["test_clip_high_recall"]["confusion_matrix"], OUT / "confusion_matrix_test_high_recall.png",
                   f"{chosen} – high-recall threshold")
    plot_curves(test_curves, OUT / "roc_pr_test.png", "fight detection (test clips)")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    e = [h["epoch"] for h in ghist]
    ax[0].plot(e, [h["train_loss"] for h in ghist], label="train (weighted BCE)")
    ax[0].plot(e, [h["val_loss"] for h in ghist], label="validation BCE")
    ax[0].set(xlabel="epoch", ylabel="loss", title="CNN+GRU training / validation loss"); ax[0].legend()
    ax[1].plot(e, [h["val_auc"] for h in ghist], color="C2"); ax[1].set(xlabel="epoch", ylabel="ROC-AUC",
                                                                         title="CNN+GRU validation ROC-AUC (windows)")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "gru_training_curves.png", dpi=130); plt.close(fig)
    mlp = cands["mlp_fusion"]["model"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(mlp.loss_curve_); ax.set(xlabel="iteration", ylabel="training loss", title="Fusion MLP training loss")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT / "mlp_training_curve.png", dpi=130); plt.close(fig)

    # ---- grouped 5-fold CV on train+val (robustness of the model comparison)
    cv = {}
    if not a.no_cv:
        Wtv = Wtr + build_windows(split["val"], lab, WIN, TRAIN_STRIDE, include_aug=not a.no_aug)
        Htv, Gtv, Ftv = agg_arrays(Wtv)
        ytv = np.array([w["y"] for w in Wtv]); gtv = np.array([w["group"] for w in Wtv])
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        for n in ("lr_hand", "hgb_hand", "lr_cnn", "mlp_fusion"):
            aucs = []
            for tr, te in skf.split(Htv, ytv, gtv):
                Wa = [Wtv[i] for i in tr]
                pr = Pre().fit(Wa, Htv[tr], Gtv[tr], Ftv[tr])
                B1, B2 = pr.blocks(Htv[tr], Gtv[tr], Ftv[tr]), pr.blocks(Htv[te], Gtv[te], Ftv[te])
                c = cands[n]
                if c["kind"] == "logreg":
                    m = LogisticRegression(C=c["hp"]["C"], class_weight="balanced", max_iter=3000)
                elif c["kind"] == "hgb":
                    m = HistGradientBoostingClassifier(**c["hp"], max_iter=200, l2_regularization=1.0,
                                                       class_weight="balanced", random_state=SEED)
                else:
                    m = MLPClassifier(c["hp"]["hidden"], alpha=c["hp"]["alpha"], max_iter=400, random_state=SEED)
                m.fit(cat(B1, c["blocks"]), ytv[tr])
                te = np.array([i for i in te if not Wtv[i]["aug"]])  # evaluate on original clips only
                B2 = pr.blocks(Htv[te], Gtv[te], Ftv[te])
                p = m.predict_proba(cat(B2, c["blocks"]))[:, 1]
                _, yc, pc, _ = clip_scores([Wtv[i] for i in te], p)
                aucs.append(roc_auc_score(yc, pc))
            cv[n] = {"clip_roc_auc_mean": float(np.mean(aucs)), "clip_roc_auc_std": float(np.std(aucs)),
                     "folds": [float(x) for x in aucs]}
            log.info("5-fold grouped CV %s: %.3f ± %.3f", n, np.mean(aucs), np.std(aucs))

    dump({"selected": chosen, "threshold": meta["threshold"], "threshold_high_recall": meta["threshold_high_recall"],
          "calibration": meta["calibration"], "comparison": comparison, "per_dataset_test": per_ds,
          "grouped_cv_trainval": cv, "gru_history": ghist,
          "data": {"windows": [len(Wtr), len(Wva), len(Wte)], "clips": [len(split[s]) for s in ("train", "val", "test")]},
          "runtime_s": time.time() - t_start}, OUT / "metrics.json")
    with open(ROOT / "predictions_test_tmp.csv", "w") as f:
        f.write("clip_id,dataset,label,prob\n")
        for i, d, y, p in zip(ids, dsets, yct, pct):
            f.write(f"{i},{d},{int(y)},{p:.5f}\n")
    (ROOT / "predictions_test_tmp.csv").replace(OUT / "test_predictions.csv")
    # comparison table (markdown)
    lines = ["| Model | Val score | Test ROC-AUC | Test PR-AUC | Acc | Precision | Recall | F1 | FPR | FNR |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in comparison:
        t = r["test_clip"]
        lines.append(f"| {r['model']}{' **(selected)**' if r['model'] == chosen else ''} | {r['val_score']:.3f} | "
                     f"{t.get('roc_auc', float('nan')):.3f} | {t.get('pr_auc', float('nan')):.3f} | {t['accuracy']:.3f} | "
                     f"{t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {t['fpr']:.3f} | {t['fnr']:.3f} |")
    (OUT / "model_comparison.md").write_text("\n".join(lines) + "\n")
    log.info("\n" + "\n".join(lines))
    log.info("done in %.0fs", time.time() - t_start)


if __name__ == "__main__":
    main()
