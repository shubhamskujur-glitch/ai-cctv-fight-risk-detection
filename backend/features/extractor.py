"""Per-frame perception + feature extraction.

This module is the single source of truth for features used in BOTH training and inference,
so that the trained models see exactly the same representation at deployment time.

Pipeline for each analysed frame (sampled at ``config.ANALYSIS_FPS``):
  1. person detection (ONNX)                      -> boxes
  2. ByteTrack                                      -> temporary track IDs, velocities
  3. dense optical flow (Farneback, camera-motion compensated)
  4. hand-crafted motion / interaction features    -> ``HAND_NAMES`` (scale-normalised by body height)
  5. MobileNetV2 (ImageNet) frame + focus-region embeddings (1000-d logits)

Speeds are expressed in *body heights per second* so features are independent of resolution and
camera distance. Crowd size enters only as a count; it is never treated as a risk indicator on its own.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend import config
from backend.detection.detector import build_detector
from backend.runtime import make_session
from backend.tracking.bytetrack import ByteTracker, iou_matrix

HAND_NAMES = [
    "n_persons", "flow_mean", "flow_p90", "flow_moving_frac", "flow_orient_entropy",
    "flow_in_persons_mean", "flow_in_persons_max", "frame_diff", "speed_mean", "speed_max",
    "accel_max", "min_pair_dist", "max_pair_iou", "n_close_pairs", "closing_speed_max",
    "aspect_change_max", "interact_flow", "interact_orient_entropy", "flow_std_in_persons",
    "global_motion",
]
N_HAND = len(HAND_NAMES)
GRID = (3, 4)  # rows, cols for coarse spatial flow map (used by scene-specific anomaly model)
FLOW_WIDTH = 192
EMB_DIM = 1000


@dataclass
class TrackInfo:
    id: int
    box: list
    score: float
    speed: float          # body heights / s
    accel: float          # body heights / s^2
    heading: float        # radians, image plane
    aspect: float
    state: str = "standing"


@dataclass
class FrameResult:
    t: float
    hand: np.ndarray
    grid: np.ndarray
    emb_global: np.ndarray | None
    emb_focus: np.ndarray | None
    tracks: list[TrackInfo] = field(default_factory=list)
    close_pairs: list[tuple[int, int, float]] = field(default_factory=list)
    focus_box: list | None = None
    scene_cut: bool = False


class Embedder:
    """MobileNetV2 (ImageNet, OpenCV Zoo ONNX). Returns the 1000-d logit vector as a generic descriptor."""
    def __init__(self, path=config.EMBEDDER_MOBILENET, threads=None):
        self.sess = make_session(path, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def prep(self, bgr):
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
        return ((x.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        x = np.stack([self.prep(c) for c in crops]).astype(np.float32)
        return self.sess.run(None, {self.inp: x})[0]


def _orient_entropy(fx, fy, mag, mask, bins=8):
    if mask.sum() < 5:
        return 0.0
    ang = np.arctan2(fy[mask], fx[mask])
    hist, _ = np.histogram(ang, bins=bins, range=(-np.pi, np.pi), weights=mag[mask])
    p = hist / (hist.sum() + 1e-9)
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(bins))


class FeatureExtractor:
    def __init__(self, detector=None, embed=True, threads=None, fps=config.ANALYSIS_FPS, embedder=None):
        self.detector = detector or build_detector(threads=threads)
        self.embedder = embedder if embedder is not None else (Embedder(threads=threads) if embed else None)
        self.fps = fps
        self.reset()

    def reset(self):
        self.tracker = ByteTracker()
        self.prev_gray = None
        self.prev_hist = None
        self.hist = defaultdict(lambda: deque(maxlen=12))  # id -> (t, cx, cy, h, aspect)
        self.prev_pair_dist: dict[tuple[int, int], float] = {}

    # ------------------------------------------------------------------ helpers
    def _kinematics(self, tid, t, box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        h = max(box[3] - box[1], 1.0)
        a = (box[2] - box[0]) / h
        H = self.hist[tid]
        H.append((t, cx, cy, h, a))
        speed = accel = asp_rate = 0.0
        heading = 0.0
        if len(H) >= 2:
            # velocity over the last ~2 samples, normalised by mean body height
            k = min(len(H) - 1, 2)
            t0, x0, y0, h0, a0 = H[-1 - k]
            dt = max(t - t0, 1e-3)
            hm = (h + h0) / 2
            vx, vy = (cx - x0) / dt / hm, (cy - y0) / dt / hm
            speed = float(np.hypot(vx, vy))
            heading = float(np.arctan2(vy, vx))
            asp_rate = abs(a - a0) / dt
            if len(H) >= 2 + k:
                t1, x1, y1, h1, _ = H[-1 - 2 * k] if len(H) > 2 * k else H[0]
                dt1 = max(t0 - t1, 1e-3)
                pv = np.hypot((x0 - x1) / dt1 / hm, (y0 - y1) / dt1 / hm)
                accel = abs(speed - pv) / dt
        return speed, accel, heading, a, asp_rate

    @staticmethod
    def state_of(speed, aspect, accel):
        if aspect > 1.15:
            return "fallen/low posture"
        if speed > 1.6:
            return "running"
        if speed > 0.3:
            return "walking"
        return "standing"

    # ------------------------------------------------------------------ main
    def _scene_cut(self, frame) -> bool:
        """Camera switch / PTZ jump / edited cut: colour-histogram correlation with the previous frame collapses."""
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        hist = cv2.normalize(hist, None).flatten()
        cut = self.prev_hist is not None and cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL) < 0.35
        self.prev_hist = hist
        return bool(cut)

    def step(self, frame: np.ndarray, t: float, need_embed: bool = True) -> FrameResult:
        H0, W0 = frame.shape[:2]
        cut = self._scene_cut(frame)
        if cut:  # new scene: tracks and optical flow from the previous scene are meaningless
            hist = self.prev_hist
            self.reset()
            self.prev_hist = hist
        scale = min(1.0, config.DETECT_MAX_SIDE / max(H0, W0))
        work = cv2.resize(frame, (int(W0 * scale), int(H0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        dets = self.detector(work)
        if len(dets):
            dets[:, :4] /= scale
            h = dets[:, 3] - dets[:, 1]
            dets = dets[h > 0.04 * H0]  # discard tiny/implausible boxes
        tracks = self.tracker.update(dets)

        # ---- optical flow (low resolution, camera motion compensated)
        fw = FLOW_WIDTH
        fh = int(round(H0 * fw / W0))
        gray = cv2.cvtColor(cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            flow = np.zeros((fh, fw, 2), np.float32)
            fdiff = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            fdiff = float(np.abs(gray.astype(np.int16) - self.prev_gray.astype(np.int16)).mean() / 255.0)
        self.prev_gray = gray
        gmx, gmy = float(np.median(flow[..., 0])), float(np.median(flow[..., 1]))
        fx, fy = flow[..., 0] - gmx, flow[..., 1] - gmy
        # pixels(flow scale)/frame -> image heights / second
        to_ih = self.fps / fh
        mag = np.hypot(fx, fy) * to_ih
        moving = mag > 0.05
        s_f = fw / W0  # original px -> flow px

        tinfo: list[TrackInfo] = []
        boxes = []
        box_flow_means, box_flow_vals = [], []
        for tr in tracks:
            b = tr.box
            speed, accel, heading, aspect, asp_rate = self._kinematics(tr.id, t, b)
            hb = max(b[3] - b[1], 1.0)
            x1, y1, x2, y2 = [int(round(v * s_f)) for v in b]
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(max(x2, x1 + 1), fw), min(max(y2, y1 + 1), fh)
            m = mag[y1:y2, x1:x2]
            # image-heights/s -> body-heights/s
            mb = float(m.mean()) * H0 / hb if m.size else 0.0
            box_flow_means.append(mb)
            if m.size:
                box_flow_vals.append(m.ravel() * H0 / hb)
            boxes.append(b)
            info = TrackInfo(tr.id, [float(v) for v in b], tr.score, speed, accel, heading, aspect)
            info.state = self.state_of(speed, aspect, accel)
            info._asp_rate = asp_rate  # type: ignore[attr-defined]
            tinfo.append(info)

        n = len(tinfo)
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        min_d, max_iou, n_close, closing_max = 5.0, 0.0, 0, 0.0
        close_pairs = []
        new_pair = {}
        if n >= 2:
            c = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
            hs = boxes[:, 3] - boxes[:, 1]
            iou = iou_matrix(boxes, boxes)
            for i in range(n):
                for j in range(i + 1, n):
                    d = float(np.hypot(*(c[i] - c[j])) / ((hs[i] + hs[j]) / 2))
                    # ignore pairs at very different depths (size ratio) – not plausibly interacting
                    if max(hs[i], hs[j]) / max(min(hs[i], hs[j]), 1) > 1.8:
                        d = max(d, 2.5)
                    key = (min(tinfo[i].id, tinfo[j].id), max(tinfo[i].id, tinfo[j].id))
                    new_pair[key] = (t, d)
                    if key in self.prev_pair_dist:
                        t0, d0 = self.prev_pair_dist[key]
                        if t - t0 > 1e-3:
                            closing_max = max(closing_max, (d0 - d) / (t - t0))
                    min_d = min(min_d, d)
                    max_iou = max(max_iou, float(iou[i, j]))
                    if d < 1.0:
                        n_close += 1
                        close_pairs.append((key[0], key[1], d))
        self.prev_pair_dist = new_pair
        min_d = min(min_d, 5.0)

        # interaction region = union of boxes in close pairs
        inter_flow = inter_ent = 0.0
        focus = None
        if close_pairs:
            ids = {p[0] for p in close_pairs} | {p[1] for p in close_pairs}
            sel = np.array([ti.id in ids for ti in tinfo])
            ub = boxes[sel]
            focus = [float(ub[:, 0].min()), float(ub[:, 1].min()), float(ub[:, 2].max()), float(ub[:, 3].max())]
            x1, y1, x2, y2 = [int(round(v * s_f)) for v in focus]
            x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
            hb = float(np.mean(boxes[sel, 3] - boxes[sel, 1]))
            m = mag[max(y1, 0):y2, max(x1, 0):x2]
            if m.size:
                inter_flow = float(m.mean()) * H0 / hb
                mm = moving[max(y1, 0):y2, max(x1, 0):x2]
                inter_ent = _orient_entropy(fx[max(y1, 0):y2, max(x1, 0):x2], fy[max(y1, 0):y2, max(x1, 0):x2], m, mm)
        elif n >= 1:
            focus = [float(boxes[:, 0].min()), float(boxes[:, 1].min()), float(boxes[:, 2].max()), float(boxes[:, 3].max())]

        speeds = [ti.speed for ti in tinfo]
        allv = np.concatenate(box_flow_vals) if box_flow_vals else np.zeros(1)
        hand = np.array([
            n,
            float(mag.mean()),
            float(np.percentile(mag, 90)),
            float(moving.mean()),
            _orient_entropy(fx, fy, mag, moving),
            float(np.mean(box_flow_means)) if box_flow_means else 0.0,
            float(np.max(box_flow_means)) if box_flow_means else 0.0,
            fdiff,
            float(np.mean(speeds)) if speeds else 0.0,
            float(np.max(speeds)) if speeds else 0.0,
            float(max([ti.accel for ti in tinfo], default=0.0)),
            min_d,
            max_iou,
            n_close,
            closing_max,
            float(max([getattr(ti, "_asp_rate", 0.0) for ti in tinfo], default=0.0)),
            inter_flow,
            inter_ent,
            float(allv.std()),
            float(np.hypot(gmx, gmy) * to_ih),
        ], np.float32)
        hand = np.nan_to_num(hand, nan=0.0, posinf=0.0, neginf=0.0)

        # coarse spatial flow map (95th percentile per cell)
        gr, gc = GRID
        grid = np.zeros(gr * gc, np.float32)
        for r in range(gr):
            for cc in range(gc):
                cell = mag[r * fh // gr:(r + 1) * fh // gr, cc * fw // gc:(cc + 1) * fw // gc]
                grid[r * gc + cc] = np.percentile(cell, 95) if cell.size else 0.0

        eg = ef = None
        if self.embedder is not None and need_embed:
            crop = frame
            if focus is not None:
                x1, y1, x2, y2 = focus
                pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.15
                x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
                x2, y2 = int(min(W0, x2 + pw)), int(min(H0, y2 + ph))
                if x2 - x1 > 8 and y2 - y1 > 8:
                    crop = frame[y1:y2, x1:x2]
            e = self.embedder([frame, crop])
            eg, ef = e[0].astype(np.float32), e[1].astype(np.float32)

        return FrameResult(t, hand, grid, eg, ef, tinfo, close_pairs, focus, cut)


def iter_video_frames(path: str, fps: float = config.ANALYSIS_FPS, max_seconds: float | None = None):
    """Yield (t_seconds, frame_bgr, source_frame_index) resampled to ``fps``. Robust to bad metadata."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps != src_fps or src_fps > 240 or src_fps < 1:
        src_fps = 25.0
    step = src_fps / fps
    next_t = 0.0
    idx = 0
    bad = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx + 1e-6 >= next_t:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size:
                    yield idx / src_fps, frame, idx
                    bad = 0
                else:
                    bad += 1
                    if bad > 30:
                        break
                next_t += step
            idx += 1
            if max_seconds is not None and idx / src_fps > max_seconds:
                break
    finally:
        cap.release()


def video_meta(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps != fps or fps > 240 or fps < 1:
        fps = 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": float(fps), "frames": n, "width": w, "height": h, "duration": n / fps if fps else 0.0}
