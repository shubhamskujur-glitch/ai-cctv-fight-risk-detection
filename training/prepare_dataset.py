"""Inspect, validate, label-map and split the downloaded datasets into a unified structure.

Outputs (no video duplication – manifests reference the raw files):
    datasets/fight_detection/manifest.csv   clip-level fight / non_fight labels
    datasets/crowd_anomaly/manifest.csv     UCSD Ped2 clips + frame-level labels
    datasets/processed/dataset_report.json  counts, class balance, removed files, split sizes
    datasets/DATASET_CARD.md                sources, licences, limitations

Leakage prevention
------------------
* SCFD: clips cut from the same YouTube source video share a ``group`` (from videos.txt).
* AIRTLab: the same staged action filmed by cam1 and cam2 shares a ``group``.
* UCSD Ped2: official train (normal) / test split; validation = held-out *training videos*.
Splits are assigned per group, stratified by label (70/15/15), seed fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.datasets_registry import DATASETS  # noqa: E402

RAW = ROOT / "datasets" / "raw"
SEED = 13


def probe_video(path: Path) -> dict | None:
    """Open the video, read a few frames from start/middle/end. Returns meta or None if unusable."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    good = 0
    for pos in (0, max(n // 2, 0), max(n - 2, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, f = cap.read()
        good += int(ok and f is not None and f.size > 0)
    cap.release()
    if good < 2 or fps <= 0 or n < 8 or w < 32:
        return None
    return {"fps": round(fps, 3), "frames": n, "width": w, "height": h, "duration": round(n / fps, 3)}


def group_split(groups: dict[str, str], seed=SEED, frac=(0.7, 0.15, 0.15)) -> dict[str, str]:
    """groups: group_id -> majority label. Stratified group split."""
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)
    for g, lab in sorted(groups.items()):
        by_label[lab].append(g)
    out = {}
    for lab, gs in by_label.items():
        gs = list(gs)
        rng.shuffle(gs)
        n = len(gs)
        n_tr = int(round(n * frac[0]))
        n_va = int(round(n * frac[1]))
        for i, g in enumerate(gs):
            out[g] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return out


def scfd_rows():
    base = RAW / "scfd"
    src = {}
    url = None
    txt = base / "videos.txt"
    if txt.exists():
        for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("http"):
                url = line
            m = re.match(r"^((?:no)?fi\d+)\s*:", line)
            if m and url:
                src[m.group(1)] = url
    rows = []
    for folder, label in DATASETS["scfd"]["classes"].items():
        for p in sorted((base / folder).glob("*.mp4")):
            cid = p.stem
            g = src.get(cid)
            g = "scfd:yt:" + g.split("v=")[-1] if g else f"scfd:clip:{cid}"
            rows.append({"clip_id": f"scfd_{cid}", "dataset": "scfd", "path": str(p.relative_to(ROOT)),
                         "label": label, "group": g, "meta": {"source_known": cid in src}})
    return rows


def airtlab_rows():
    base = RAW / "airtlab" / "violence-detection-dataset"
    actions = {}
    for fn, lab in (("violent-action-classes.csv", "violent"), ("nonviolent-action-classes.csv", "non-violent")):
        f = base / fn
        if f.exists():
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
                if ";" in line:
                    a, b = line.split(";", 1)
                    actions[(lab, a.strip())] = b.strip()
    rows = []
    for folder, label in DATASETS["airtlab"]["classes"].items():
        for cam in ("cam1", "cam2"):
            for p in sorted((base / folder / cam).glob("*.mp4"), key=lambda q: int(q.stem) if q.stem.isdigit() else 0):
                rows.append({"clip_id": f"airtlab_{folder}_{cam}_{p.stem}", "dataset": "airtlab",
                             "path": str(p.relative_to(ROOT)), "label": label,
                             "group": f"airtlab:{folder}:{p.stem}",
                             "meta": {"camera": cam, "actions": actions.get((folder, p.name), "")}})
    return rows


def ucsd_rows():
    base = RAW / "ucsd_ped2" / "UCSD_Anomaly_Dataset.v1p2" / "UCSDped2"
    gt = []
    mfile = base / "Test" / "UCSDped2.m"
    if mfile.exists():
        for line in mfile.read_text(errors="ignore").splitlines():
            m = re.search(r"gt_frame\s*=\s*\[(.*)\]", line)
            if m:
                rngs = []
                for part in m.group(1).split(","):
                    a, b = part.split(":")
                    rngs.append([int(a), int(b)])
                gt.append(rngs)
    rows = []
    tr = sorted([d for d in (base / "Train").iterdir() if d.is_dir() and re.match(r"Train\d+$", d.name)])
    rng = np.random.default_rng(SEED)
    val_ids = set(rng.choice([d.name for d in tr], size=3, replace=False).tolist())
    for d in tr:
        rows.append({"clip_id": f"ucsd2_{d.name}", "dataset": "ucsd_ped2", "path": str(d.relative_to(ROOT)),
                     "label": "normal", "group": f"ucsd2:{d.name}",
                     "split": "val" if d.name in val_ids else "train", "meta": {"fps": 10, "frame_dir": True}})
    te = sorted([d for d in (base / "Test").iterdir() if d.is_dir() and re.match(r"Test\d+$", d.name)])
    for i, d in enumerate(te):
        rows.append({"clip_id": f"ucsd2_{d.name}", "dataset": "ucsd_ped2", "path": str(d.relative_to(ROOT)),
                     "label": "test_mixed", "group": f"ucsd2:{d.name}", "split": "test",
                     "meta": {"fps": 10, "frame_dir": True, "anomaly_ranges": gt[i] if i < len(gt) else []}})
    return rows


def write_manifest(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["clip_id", "dataset", "path", "label", "group", "split", "fps", "frames", "width", "height",
            "duration", "meta"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["meta"] = json.dumps(r.get("meta", {}))
            w.writerow({k: r.get(k, "") for k in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-probe", action="store_true", help="do not open every video (faster)")
    a = ap.parse_args()
    report = {"removed": [], "fight_detection": {}, "crowd_anomaly": {}}

    fight = []
    for fn in (scfd_rows, airtlab_rows):
        try:
            fight += fn()
        except FileNotFoundError as exc:
            print(f"[warn] {fn.__name__}: {exc} – run download_datasets.py first")
    kept = []
    for r in fight:
        meta = None if a.skip_probe else probe_video(ROOT / r["path"])
        if not a.skip_probe and meta is None:
            report["removed"].append(r["path"])
            continue
        r.update(meta or {})
        kept.append(r)
    # group-level labels (a source video may contain both labels -> group label = majority, rare)
    glab = defaultdict(list)
    for r in kept:
        glab[r["group"]].append(r["label"])
    groups = {g: Counter(v).most_common(1)[0][0] for g, v in glab.items()}
    split = group_split(groups)
    for r in kept:
        r["split"] = split[r["group"]]
    write_manifest(kept, ROOT / "datasets" / "fight_detection" / "manifest.csv")
    c = Counter((r["dataset"], r["split"], r["label"]) for r in kept)
    report["fight_detection"] = {
        "clips": len(kept), "groups": len(groups),
        "by_dataset_split_label": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(c.items())},
        "class_balance": dict(Counter(r["label"] for r in kept)),
        "duration_s": {"mean": float(np.mean([r.get("duration", 0) for r in kept])) if kept else 0},
    }
    # leakage assertion
    gsplit = defaultdict(set)
    for r in kept:
        gsplit[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in gsplit.values()), "group leakage across splits"

    try:
        ucsd = ucsd_rows()
    except FileNotFoundError:
        ucsd = []
    for r in ucsd:
        frames = sorted(Path(ROOT / r["path"]).glob("*.tif"))
        r.update({"frames": len(frames), "fps": 10, "duration": len(frames) / 10})
        if frames:
            im = cv2.imread(str(frames[0]))
            if im is None:
                report["removed"].append(r["path"]); continue
            r.update({"height": im.shape[0], "width": im.shape[1]})
    write_manifest(ucsd, ROOT / "datasets" / "crowd_anomaly" / "manifest.csv")
    report["crowd_anomaly"] = {
        "clips": len(ucsd), "by_split": dict(Counter(r["split"] for r in ucsd)),
        "test_anomalous_frames": int(sum(sum(b - a + 1 for a, b in r["meta"].get("anomaly_ranges", [])) for r in ucsd)),
        "test_frames": int(sum(r["frames"] for r in ucsd if r["split"] == "test")),
    }
    out = ROOT / "datasets" / "processed" / "dataset_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
