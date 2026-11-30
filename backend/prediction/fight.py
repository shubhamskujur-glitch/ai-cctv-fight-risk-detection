"""Fight / violence classifier (inference side).

A trained model file (``models/fight_detection/fight_model.npz``) contains one or more *members*; each member
declares the input blocks it consumes:

* ``hand``  – aggregated motion/interaction statistics of the window (80-d, standardised)
* ``embg``  – MobileNetV2 whole-frame embeddings, temporally pooled, PCA-reduced
* ``embf``  – MobileNetV2 embeddings of the interaction ("focus") region, pooled, PCA-reduced
* ``seq``   – per-frame sequence [hand | PCA(embg) | PCA(embf)] for the GRU

Member logits are averaged and Platt-calibrated on the validation split, giving a probability in [0, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.features.window import aggregate_emb, aggregate_hand, density_invariant

CLIP = 6.0
from backend.prediction.nn import (GRUClassifier, MLP, PCA, LogReg, Standardizer, TreeEnsemble,
                                   load_npz, sigmoid)


class BlockTransforms:
    """Holds fitted preprocessing for every block; shared by all members of a model."""
    def __init__(self, arrays: dict, prefix: str = "pre_"):
        a = {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}
        self.hand_std = Standardizer(a["hand_mean"], a["hand_scale"]) if "hand_mean" in a else None
        self.embg_pca = PCA(a["embg_mean"], a["embg_comp"]) if "embg_mean" in a else None
        self.embf_pca = PCA(a["embf_mean"], a["embf_comp"]) if "embf_mean" in a else None
        self.embg_std = Standardizer(a["embg_smean"], a["embg_sscale"]) if "embg_smean" in a else None
        self.embf_std = Standardizer(a["embf_smean"], a["embf_sscale"]) if "embf_smean" in a else None
        self.seq_h = Standardizer(a["seqh_mean"], a["seqh_scale"]) if "seqh_mean" in a else None
        self.seq_g = PCA(a["seqg_mean"], a["seqg_comp"]) if "seqg_mean" in a else None
        self.seq_f = PCA(a["seqf_mean"], a["seqf_comp"]) if "seqf_mean" in a else None
        self.seq_post = Standardizer(a["seqp_mean"], a["seqp_scale"]) if "seqp_mean" in a else None

    def block(self, name: str, hand_seq, embg_seq, embf_seq):
        # inputs are clipped to +-CLIP standard deviations: an out-of-distribution scene cannot push the
        # classifiers to extreme outputs by extrapolation
        if name == "hand":
            return np.clip(self.hand_std(aggregate_hand(hand_seq)), -CLIP, CLIP)
        if name == "embg":
            return np.clip(self.embg_std(self.embg_pca(aggregate_emb(embg_seq))), -CLIP, CLIP)
        if name == "embf":
            return np.clip(self.embf_std(self.embf_pca(aggregate_emb(embf_seq))), -CLIP, CLIP)
        if name == "seq":
            h = density_invariant(hand_seq)
            s = np.concatenate([self.seq_h(h), self.seq_g(embg_seq), self.seq_f(embf_seq)], 1)
            return np.clip(self.seq_post(s), -CLIP, CLIP)
        raise KeyError(name)


def _member(meta: dict, arrays: dict):
    p = meta["prefix"]
    a = {k[len(p):]: v for k, v in arrays.items() if k.startswith(p)}
    t = meta["type"]
    if t == "logreg":
        return LogReg(a["coef"], a["intercept"])
    if t == "mlp":
        n = meta["n_layers"]
        return MLP([a[f"W{i}"] for i in range(n)], [a[f"b{i}"] for i in range(n)])
    if t == "hgb":
        return TreeEnsemble(a["feature"], a["threshold"], a["left"], a["right"], a["is_leaf"], a["value"],
                            a["missing_left"], a["roots"], a["baseline"][0])
    if t == "gru":
        return GRUClassifier({k: v for k, v in a.items()})
    raise ValueError(t)


class FightModel:
    def __init__(self, path: str | Path):
        self.meta, arrays = load_npz(path)
        self.pre = BlockTransforms(arrays)
        self.members = [(m, _member(m, arrays)) for m in self.meta["members"]]
        self.calib_a, self.calib_b = self.meta["calibration"]["a"], self.meta["calibration"]["b"]
        self.threshold = float(self.meta["threshold"])
        self.threshold_high_recall = float(self.meta.get("threshold_high_recall", self.threshold))

    def raw_logit(self, hand_seq, embg_seq, embf_seq) -> float:
        logits = []
        for m, model in self.members:
            if m["type"] == "gru":
                x = self.pre.block("seq", hand_seq, embg_seq, embf_seq)
                logits.append(float(model.logit(x[None])[0]))
            else:
                x = np.concatenate([self.pre.block(b, hand_seq, embg_seq, embf_seq) for b in m["blocks"]])
                logits.append(float(np.ravel(model.logit(x[None]))[0]))
        return float(np.mean(logits))

    def predict_proba(self, hand_seq, embg_seq, embf_seq) -> float:
        lg = self.raw_logit(np.asarray(hand_seq, np.float32), np.asarray(embg_seq, np.float32),
                            np.asarray(embf_seq, np.float32))
        return float(sigmoid(self.calib_a * lg + self.calib_b))
