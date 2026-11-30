"""Unsupervised behavioural anomaly model (inference side).

Trained only on *normal* footage. The raw novelty score (distance from the normal manifold) is converted to
an interpretable value in [0, 1] = the fraction of held-out normal windows that scored lower
(empirical percentile). 0.99 therefore means "more unusual than 99 % of normal validation windows".
This is an *anomaly score*, not a probability of violence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.features.window import aggregate_hand
from backend.prediction.nn import load_npz


class AnomalyModel:
    def __init__(self, path: str | Path):
        self.meta, a = load_npz(path)
        self.kind = self.meta["type"]
        self.mean, self.scale = a["mean"], a["scale"]
        self.cols = a["cols"].astype(int) if "cols" in a else None
        if self.kind == "mahalanobis":
            self.mu, self.prec = a["mu"], a["precision"]
        elif self.kind == "knn":
            self.bank, self.k = a["bank"], int(self.meta["k"])
        elif self.kind == "pca":
            self.pmean, self.comp = a["pmean"], a["components"]
        self.ref = np.sort(a["ref_scores"])  # normal validation scores
        self.threshold = float(self.meta.get("threshold_percentile", 0.99))

    def features(self, hand_seq, grid_seq=None):
        x = aggregate_hand(hand_seq)
        if self.meta.get("use_grid") and grid_seq is not None:
            g = np.asarray(grid_seq, np.float32)
            x = np.concatenate([x, g.mean(0), g.max(0)])
        return x

    def raw(self, X):
        X = (np.atleast_2d(X) - self.mean) / self.scale
        if self.cols is not None:
            X = X[:, self.cols]
        if self.kind == "mahalanobis":
            d = X - self.mu
            return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d).clip(0))
        if self.kind == "knn":
            out = []
            for i in range(0, len(X), 512):
                d = np.sqrt(((X[i:i + 512, None, :] - self.bank[None]) ** 2).sum(-1))
                out.append(np.sort(d, 1)[:, :self.k].mean(1))
            return np.concatenate(out)
        if self.kind == "pca":
            Z = (X - self.pmean) @ self.comp.T
            R = Z @ self.comp + self.pmean
            return np.sqrt(((X - R) ** 2).sum(1))
        raise ValueError(self.kind)

    def percentile(self, raw):
        return np.searchsorted(self.ref, np.atleast_1d(raw), side="right") / len(self.ref)

    def score(self, hand_seq, grid_seq=None) -> tuple[float, float]:
        """Returns (anomaly percentile in [0,1], raw distance)."""
        r = float(self.raw(self.features(hand_seq, grid_seq)[None])[0])
        return float(self.percentile(r)[0]), r
