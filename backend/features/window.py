"""Temporal window aggregation shared by training and inference.

A window is a sequence of per-frame feature vectors (T x D, typically T = 16 = 2 s at 8 fps).
"""
from __future__ import annotations

import numpy as np

from backend.features.extractor import HAND_NAMES

STATS = ("mean", "std", "max", "slope")


def hand_window_names() -> list[str]:
    return [f"{n}__{s}" for s in STATS for n in HAND_NAMES]


def _slope(x: np.ndarray) -> np.ndarray:
    T = x.shape[0]
    if T < 2:
        return np.zeros(x.shape[1], np.float32)
    t = np.arange(T, dtype=np.float32)
    t = (t - t.mean()) / (t.std() + 1e-9)
    return (t[:, None] * (x - x.mean(0))).mean(0)


_NP = HAND_NAMES.index("n_persons")
_NC = HAND_NAMES.index("n_close_pairs")
PERSON_CAP = 3.0  # 0 / 1 / 2 / 3+ people: interaction needs >= 2 people, but MORE people is not evidence


def density_invariant(seq: np.ndarray) -> np.ndarray:
    """Cap crowd-count features so crowd density can never act as evidence of violence."""
    seq = np.array(seq, np.float32, copy=True)
    seq[:, _NP] = np.minimum(seq[:, _NP], PERSON_CAP)
    seq[:, _NC] = np.minimum(seq[:, _NC], 1.0)
    return seq


def aggregate_hand(seq: np.ndarray) -> np.ndarray:
    """(T, N_HAND) -> (4*N_HAND,) [mean | std | max | slope] of the density-invariant per-frame features."""
    seq = density_invariant(seq)
    return np.concatenate([seq.mean(0), seq.std(0), seq.max(0), _slope(seq)]).astype(np.float32)


def aggregate_emb(seq: np.ndarray) -> np.ndarray:
    """(T, E) -> (3E,) [mean | std | mean |delta|]: appearance + temporal change of the scene."""
    seq = np.asarray(seq, np.float32)
    d = np.abs(np.diff(seq, axis=0)).mean(0) if len(seq) > 1 else np.zeros(seq.shape[1], np.float32)
    return np.concatenate([seq.mean(0), seq.std(0), d]).astype(np.float32)


def make_windows(n_frames: int, win: int, stride: int, min_len: int | None = None) -> list[tuple[int, int]]:
    """Index ranges [s, e) covering a clip. Short clips give one (shorter) window if >= min_len."""
    min_len = min_len or max(4, win // 2)
    if n_frames < min_len:
        return []
    if n_frames <= win:
        return [(0, n_frames)]
    out = [(s, s + win) for s in range(0, n_frames - win + 1, stride)]
    if out[-1][1] < n_frames and n_frames - out[-1][1] > stride // 2:
        out.append((n_frames - win, n_frames))
    return out
