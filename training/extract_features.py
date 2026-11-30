"""Run the perception front-end over every clip in the manifests and cache per-frame features.

Resumable: clips whose cache file exists are skipped, so an interrupted run can simply be restarted.

    python training/extract_features.py --workers 2
    python training/extract_features.py --task crowd_anomaly
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
import traceback
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import config  # noqa: E402

CACHE = ROOT / "datasets" / "processed" / "features"
LOG = ROOT / "outputs" / "training_results" / "logs"
_fe = None


def iter_frame_dir(d: Path, src_fps: float, fps: float):
    files = sorted(d.glob("*.tif")) + sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    step = src_fps / fps
    nxt = 0.0
    for i, f in enumerate(files):
        if i + 1e-6 >= nxt:
            im = cv2.imread(str(f))
            if im is not None:
                yield i / src_fps, im, i
            nxt += step


def _init(threads):
    global _fe
    os.environ["OMP_NUM_THREADS"] = str(threads)
    cv2.setNumThreads(threads)
    from backend.features.extractor import FeatureExtractor
    _fe = FeatureExtractor(threads=threads)


def augment(frame, seed):
    """Training-time augmentation: horizontal flip + lighting (gamma/contrast) jitter + mild blur/noise."""
    rng = np.random.default_rng(seed)
    f = cv2.flip(frame, 1)
    gamma = rng.uniform(0.6, 1.5)
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255 * rng.uniform(0.8, 1.15), 0, 255).astype(np.uint8)
    f = cv2.LUT(f, lut)
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (3, 3), 0)
    return f


def process(row):
    from backend.features.extractor import iter_video_frames
    aug = row.get("_aug")
    out = CACHE / f"{row['clip_id']}{'__aug' if aug else ''}.npz"
    if out.exists():
        return row["clip_id"], "cached", 0
    t0 = time.time()
    try:
        _fe.reset()
        meta = json.loads(row.get("meta") or "{}")
        p = ROOT / row["path"]
        it = iter_frame_dir(p, float(meta.get("fps", 10)), config.ANALYSIS_FPS) if meta.get("frame_dir") \
            else iter_video_frames(str(p), config.ANALYSIS_FPS)
        H, G, EG, EF, T, SRC, NT = [], [], [], [], [], [], []
        seed = zlib.crc32(row["clip_id"].encode())  # reproducible per clip
        for t, frame, src_idx in it:
            if aug:
                frame = augment(frame, seed)  # same params for the whole clip (temporal consistency)
            r = _fe.step(frame, t)
            H.append(r.hand); G.append(r.grid); EG.append(r.emb_global); EF.append(r.emb_focus)
            T.append(t); SRC.append(src_idx); NT.append(len(r.tracks))
        if len(H) < 4:
            return row["clip_id"], "too_short", 0
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, hand=np.array(H, np.float32), grid=np.array(G, np.float32),
                            emb_g=np.array(EG, np.float16), emb_f=np.array(EF, np.float16),
                            t=np.array(T, np.float32), src=np.array(SRC, np.int32))
        os.replace(tmp, out)
        return row["clip_id"], "ok", time.time() - t0
    except Exception:
        return row["clip_id"], "error: " + traceback.format_exc(limit=2).replace("\n", " | "), 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["all", "fight_detection", "crowd_anomaly"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--augment", action="store_true", help="also extract one augmented copy of every TRAIN clip")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in (["fight_detection", "crowd_anomaly"] if a.task == "all" else [a.task]):
        m = ROOT / "datasets" / task / "manifest.csv"
        if not m.exists():
            print(f"missing {m}; run prepare_dataset.py"); continue
        rows += list(csv.DictReader(open(m, encoding="utf-8")))
    if a.limit:
        rows = rows[: a.limit]
    if a.augment:
        rows += [dict(r, _aug=True) for r in rows if r["split"] == "train" and r["dataset"] in ("scfd", "airtlab")]
    todo = [r for r in rows if not (CACHE / f"{r['clip_id']}{'__aug' if r.get('_aug') else ''}.npz").exists()]
    print(f"{len(rows)} clips, {len(todo)} to process")
    logf = open(LOG / "extract_features.log", "a", encoding="utf-8")
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.threads,)) as pool:
        for i, (cid, status, dt) in enumerate(pool.imap_unordered(process, todo), 1):
            msg = f"[{i}/{len(todo)}] {cid} {status} {dt:.1f}s elapsed={time.time() - t0:.0f}s"
            logf.write(msg + "\n"); logf.flush()
            if i % 20 == 0 or not status.startswith(("ok", "cached")):
                print(msg, flush=True)
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
