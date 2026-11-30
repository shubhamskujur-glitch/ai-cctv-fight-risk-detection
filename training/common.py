"""Shared helpers for the training scripts: data loading, windowing, metrics and plots."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
                             classification_report)

from backend.features.window import aggregate_emb, aggregate_hand, make_windows  # noqa: E402

CACHE = ROOT / "datasets" / "processed" / "features"
RESULTS = ROOT / "outputs" / "training_results"


def load_manifest(task: str):
    return list(csv.DictReader(open(ROOT / "datasets" / task / "manifest.csv", encoding="utf-8")))


def load_clip(clip_id: str):
    f = CACHE / f"{clip_id}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def build_windows(rows, label_fn, win=16, stride=8, min_len=8, include_aug=False):
    """Returns list of window dicts with hand/emb sequences and metadata.
    include_aug: also add windows of the augmented copy (``<clip_id>__aug``) when it exists (training only)."""
    out = []
    for r in rows:
      for aug in ((False, True) if include_aug else (False,)):
        c = load_clip(r["clip_id"] + ("__aug" if aug else ""))
        if c is None:
            continue
        n = len(c["hand"])
        for s, e in make_windows(n, win, stride, min_len):
            out.append({
                "clip_id": r["clip_id"], "aug": aug, "dataset": r["dataset"], "group": r["group"], "split": r["split"],
                "y": label_fn(r), "hand": c["hand"][s:e], "emb_g": c["emb_g"][s:e].astype(np.float32),
                "emb_f": c["emb_f"][s:e].astype(np.float32), "t0": float(c["t"][s]), "t1": float(c["t"][e - 1]),
            })
    return out


def agg_arrays(W):
    H = np.stack([aggregate_hand(w["hand"]) for w in W])
    G = np.stack([aggregate_emb(w["emb_g"]) for w in W])
    F = np.stack([aggregate_emb(w["emb_f"]) for w in W])
    return H, G, F


def binary_metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)), "positives": int(y.sum()), "threshold": float(thr),
        "accuracy": float(accuracy_score(y, yh)), "precision": float(precision_score(y, yh, zero_division=0)),
        "recall": float(recall_score(y, yh, zero_division=0)), "f1": float(f1_score(y, yh, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)), "fnr": float(fn / max(fn + tp, 1)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    return out


def pick_thresholds(y, p, min_recall=0.9):
    """F1-optimal threshold and the highest threshold that still achieves ``min_recall`` (high-recall mode)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    t_f1 = float(thr[int(np.argmax(f1))])
    ok = np.where(rec[:-1] >= min_recall)[0]
    t_rec = float(thr[ok[-1]]) if len(ok) else float(thr[0])
    return t_f1, t_rec


def plot_curves(curves: dict, path: Path, title: str):
    """curves: name -> (y, p). ROC + PR side by side."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (y, p) in curves.items():
        if 0 < np.sum(y) < len(y):
            fpr, tpr, _ = roc_curve(y, p)
            ax[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
            pr, rc, _ = precision_recall_curve(y, p)
            ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC – {title}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision–Recall – {title}")
    for a in ax:
        a.legend(fontsize=8, loc="lower right" if a is ax[0] else "lower left"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(cm, path: Path, title: str, labels=("non-fight", "fight")):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def report_text(y, p, thr, names=("non_fight", "fight")):
    return classification_report(np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int),
                                 target_names=list(names), digits=3, zero_division=0)


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
