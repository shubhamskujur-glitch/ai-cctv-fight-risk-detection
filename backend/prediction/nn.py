"""Dependency-free (NumPy) model components used at inference AND for training the GRU.

Every trained model is exported to a single ``.npz`` file, so the deployed application needs neither
PyTorch nor scikit-learn and is not tied to a particular scikit-learn pickle version.
"""
from __future__ import annotations

import json

import numpy as np


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))  # numerically stable


# ----------------------------------------------------------------------------- preprocessing
class Standardizer:
    def __init__(self, mean, scale):
        self.mean, self.scale = np.asarray(mean, np.float32), np.asarray(scale, np.float32)

    def __call__(self, x):
        return (np.asarray(x, np.float32) - self.mean) / self.scale


class PCA:
    def __init__(self, mean, components):
        self.mean, self.components = np.asarray(mean, np.float32), np.asarray(components, np.float32)

    def __call__(self, x):
        return (np.asarray(x, np.float32) - self.mean) @ self.components.T


# ----------------------------------------------------------------------------- heads
class LogReg:
    def __init__(self, coef, intercept):
        self.coef, self.intercept = np.asarray(coef, np.float32).ravel(), float(np.ravel(intercept)[0])

    def logit(self, x):
        return x @ self.coef + self.intercept


class MLP:
    """ReLU MLP exported from sklearn.neural_network.MLPClassifier (binary, logistic output)."""
    def __init__(self, weights, biases):
        self.W, self.b = [np.asarray(w, np.float32) for w in weights], [np.asarray(b, np.float32) for b in biases]

    def logit(self, x):
        h = x
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(h @ W + b, 0)
        return (h @ self.W[-1] + self.b[-1]).ravel()


class TreeEnsemble:
    """Exported sklearn HistGradientBoostingClassifier (binary). Nodes from ``_predictors``."""
    def __init__(self, feature, threshold, left, right, is_leaf, value, missing_left, roots, baseline):
        self.feature, self.threshold = feature.astype(np.int64), threshold.astype(np.float64)
        self.left, self.right = left.astype(np.int64), right.astype(np.int64)
        self.is_leaf, self.value = is_leaf.astype(bool), value.astype(np.float64)
        self.missing_left, self.roots = missing_left.astype(bool), roots.astype(np.int64)
        self.baseline = float(baseline)

    def logit(self, x):
        x = np.atleast_2d(np.asarray(x, np.float64))
        out = np.full(len(x), self.baseline)
        for root in self.roots:
            node = np.full(len(x), root)
            active = ~self.is_leaf[node]
            while active.any():
                idx = np.where(active)[0]
                nd = node[idx]
                v = x[idx, self.feature[nd]]
                go_left = np.where(np.isnan(v), self.missing_left[nd], v <= self.threshold[nd])
                node[idx] = np.where(go_left, self.left[nd], self.right[nd])
                active = ~self.is_leaf[node]
            out += self.value[node]
        return out


class GRUClassifier:
    """Single-layer GRU over a (B, T, D) sequence, masked mean-pooling, linear logit."""
    def __init__(self, params: dict):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}

    @staticmethod
    def init(d_in, hidden, rng):
        s = 1.0 / np.sqrt(hidden)
        P = {}
        for g in ("z", "r", "n"):
            P["W" + g] = rng.uniform(-s, s, (d_in, hidden)).astype(np.float32)
            P["U" + g] = rng.uniform(-s, s, (hidden, hidden)).astype(np.float32)
            P["b" + g] = np.zeros(hidden, np.float32)
        P["w_out"] = rng.uniform(-s, s, hidden).astype(np.float32)
        P["b_out"] = np.zeros(1, np.float32)
        return P

    @staticmethod
    def forward(P, x, mask, cache=False):
        B, T, _ = x.shape
        H = P["Uz"].shape[0]
        h = np.zeros((B, H), np.float32)
        hs, steps = [], []
        for t in range(T):
            xt, m = x[:, t], mask[:, t:t + 1]
            z = sigmoid(xt @ P["Wz"] + h @ P["Uz"] + P["bz"])
            r = sigmoid(xt @ P["Wr"] + h @ P["Ur"] + P["br"])
            hu = h @ P["Un"]
            n = np.tanh(xt @ P["Wn"] + P["bn"] + r * hu)
            hn = (1 - z) * n + z * h
            hn = m * hn + (1 - m) * h
            if cache:
                steps.append((xt, m, h, z, r, hu, n))
            h = hn
            hs.append(h)
        hs = np.stack(hs, 1)
        L = mask.sum(1, keepdims=True).clip(1)
        pooled = (hs * mask[..., None]).sum(1) / L
        logit = pooled @ P["w_out"] + P["b_out"][0]
        return logit, (steps, pooled, L, hs) if cache else None

    @staticmethod
    def backward(P, dlogit, cache, mask):
        steps, pooled, L, hs = cache
        G = {k: np.zeros_like(v) for k, v in P.items()}
        G["w_out"] = pooled.T @ dlogit
        G["b_out"] = np.array([dlogit.sum()], np.float32)
        dpooled = dlogit[:, None] * P["w_out"][None, :]
        dh_from_pool = dpooled / L  # contribution to each valid h_t
        dh = np.zeros_like(pooled)
        for t in range(len(steps) - 1, -1, -1):
            xt, m, hp, z, r, hu, n = steps[t]
            dh = dh + dh_from_pool * mask[:, t:t + 1]
            dhn = m * dh
            dhp = (1 - m) * dh
            dn = dhn * (1 - z)
            dz = dhn * (hp - n)
            dhp += dhn * z
            dan = dn * (1 - n * n)
            dr = dan * hu
            dhu = dan * r
            G["Un"] += hp.T @ dhu
            dhp += dhu @ P["Un"].T
            G["Wn"] += xt.T @ dan
            G["bn"] += dan.sum(0)
            daz = dz * z * (1 - z)
            G["Wz"] += xt.T @ daz; G["Uz"] += hp.T @ daz; G["bz"] += daz.sum(0)
            dhp += daz @ P["Uz"].T
            dar = dr * r * (1 - r)
            G["Wr"] += xt.T @ dar; G["Ur"] += hp.T @ dar; G["br"] += dar.sum(0)
            dhp += dar @ P["Ur"].T
            dh = dhp
        return G

    def logit(self, x, mask=None):
        x = np.asarray(x, np.float32)
        if x.ndim == 2:
            x = x[None]
        if mask is None:
            mask = np.ones(x.shape[:2], np.float32)
        return self.forward(self.p, x, mask)[0]


# ----------------------------------------------------------------------------- serialisation
def save_npz(path, meta: dict, arrays: dict):
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **arrays)


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    return meta, {k: z[k] for k in z.files if k != "__meta__"}
