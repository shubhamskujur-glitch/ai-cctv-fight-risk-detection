"""ByteTrack multi-object tracker (Zhang et al., ECCV 2022), re-implemented in NumPy/SciPy.

Two-stage association: high-confidence detections are matched to tracks by IoU first, then
low-confidence detections are used to recover remaining tracks (handles occlusion in crowds).
A constant-velocity Kalman filter in (cx, cy, aspect, h) space predicts track positions.

Tracking IDs are temporary, per-video integers. They carry no identity information.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class KalmanXYAH:
    """Constant velocity Kalman filter on state [cx, cy, a, h, vcx, vcy, va, vh]."""
    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8)
        self.wp, self.wv = 1 / 20, 1 / 160

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(np.square([self.wp * h, self.wp * h, 1e-2, self.wp * h,
                               self.wv * h, self.wv * h, 1e-5, self.wv * h]))
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self.wp * h, self.wp * h, 1e-1, self.wp * h]))
        s = self.H @ cov @ self.H.T + r
        k = cov @ self.H.T @ np.linalg.inv(s)
        mean = mean + k @ (z - self.H @ mean)
        cov = (np.eye(8) - k @ self.H) @ cov
        return mean, cov


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m):
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Track:
    def __init__(self, tid, box, score, kf, frame_idx):
        self.id = tid
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(box))
        self.score = float(score)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.start_frame = frame_idx
        self.confirmed = False
        self.history: list[tuple[int, np.ndarray]] = [(frame_idx, box.copy())]

    @property
    def box(self):
        return xyah_to_xyxy(self.mean)

    def predict(self):
        if self.time_since_update > 0:
            self.mean[7] = 0.0  # freeze height velocity of lost tracks
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        self.age += 1
        self.time_since_update += 1

    def update(self, box, score, frame_idx):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_xyah(box))
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= 2:
            self.confirmed = True
        self.history.append((frame_idx, box.copy()))
        if len(self.history) > 64:
            self.history = self.history[-64:]


class ByteTracker:
    def __init__(self, high_thr=0.5, low_thr=0.2, new_thr=0.55, match_thr=0.8, max_lost=16):
        self.high_thr, self.low_thr, self.new_thr = high_thr, low_thr, new_thr
        self.match_thr = match_thr  # max (1 - IoU) cost accepted
        self.max_lost = max_lost
        self.kf = KalmanXYAH()
        self.tracks: list[Track] = []
        self.next_id = 1
        self.frame_idx = 0

    def _match(self, tracks, boxes, thr):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        cost = 1 - iou_matrix(np.array([t.box for t in tracks]), boxes)
        r, c = linear_sum_assignment(cost)
        matches, ut, ud = [], set(range(len(tracks))), set(range(len(boxes)))
        for i, j in zip(r, c):
            if cost[i, j] <= thr:
                matches.append((i, j)); ut.discard(i); ud.discard(j)
        return matches, sorted(ut), sorted(ud)

    def update(self, dets: np.ndarray) -> list[Track]:
        """dets: (N,5) [x1,y1,x2,y2,score]. Returns active (confirmed, currently matched) tracks."""
        self.frame_idx += 1
        for t in self.tracks:
            t.predict()
        dets = dets if len(dets) else np.zeros((0, 5), np.float32)
        hi = dets[dets[:, 4] >= self.high_thr]
        lo = dets[(dets[:, 4] >= self.low_thr) & (dets[:, 4] < self.high_thr)]

        m1, ut, ud = self._match(self.tracks, hi[:, :4], self.match_thr)
        for i, j in m1:
            self.tracks[i].update(hi[j, :4], hi[j, 4], self.frame_idx)
        remain = [self.tracks[i] for i in ut]
        m2, ut2, _ = self._match(remain, lo[:, :4], 0.5)
        for i, j in m2:
            remain[i].update(lo[j, :4], lo[j, 4], self.frame_idx)
        for j in ud:
            if hi[j, 4] >= self.new_thr or len(self.tracks) == 0:
                self.tracks.append(Track(self.next_id, hi[j, :4], hi[j, 4], self.kf, self.frame_idx))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost]
        return [t for t in self.tracks if t.time_since_update == 0 and (t.confirmed or self.frame_idx <= 2)]
