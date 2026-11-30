"""Incident clips: cut the parts of an uploaded video that contain detected events into playable MP4 files.

Detected events are grouped into incidents (events closer than ``CLIP_MERGE_GAP_S`` become one clip, so a
fight from 05:00 to 07:00 that the detector reports in several pieces comes back as ONE 05:00-07:00 clip), widened
by ``CLIP_PAD_S`` seconds of context on each side, and cut twice:

* ``clip_N.mp4``           – the original footage (audio kept when present)
* ``clip_N_annotated.mp4`` – the same span of the annotated video (boxes, track IDs, risk banner)

Cuts are frame-accurate re-encodes to H.264 so every browser plays them.
"""
from __future__ import annotations

import json
import logging
import subprocess
import zipfile
from pathlib import Path

import cv2

from backend import config

log = logging.getLogger("had.clips")
LEVEL_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def fmt_ts(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}m {sec % 60:02d}s" if sec >= 60 else f"{sec}s"


# ----------------------------------------------------------------------------- planning
def plan_clips(events: list[dict], duration: float, pad: float | None = None, merge_gap: float | None = None,
               min_level: str | None = None, min_len: float = 4.0) -> list[dict]:
    """Group events into incident clips. Pure function (no I/O), unit-tested."""
    pad = config.CLIP_PAD_S if pad is None else pad
    merge_gap = config.CLIP_MERGE_GAP_S if merge_gap is None else merge_gap
    min_rank = LEVEL_RANK.get((min_level or config.CLIP_MIN_LEVEL).upper(), 1)
    evs = sorted((e for e in events if LEVEL_RANK.get(e["risk_level"], 0) >= min_rank), key=lambda e: e["start_s"])
    groups: list[list[dict]] = []
    for e in evs:
        if groups and e["start_s"] - max(x["end_s"] for x in groups[-1]) <= merge_gap:
            groups[-1].append(e)
        else:
            groups.append([e])
    clips = []
    for g in groups:
        s = max(0.0, min(e["start_s"] for e in g) - pad)
        t = max(e["end_s"] for e in g) + pad
        if duration > 0:
            t = min(t, duration)
        if t - s < min_len:  # very short incidents still get enough context to be understood
            extra = (min_len - (t - s)) / 2
            s = max(0.0, s - extra)
            t = min(duration, t + extra) if duration > 0 else t + extra
            short = min_len - (t - s)  # near the start or end: take the rest from the other side
            if short > 0:
                t = min(duration, t + short) if duration > 0 else t + short
                s = max(0.0, s - (min_len - (t - s)))
        has_fight = any(e["event"] == "Fight detected" for e in g)
        top = max(g, key=lambda e: (LEVEL_RANK[e["risk_level"]], e["confidence"]))
        observed = []
        for e in g:
            for o in e.get("observed_behaviour", []):
                if o not in observed:
                    observed.append(o)
        clips.append({
            "id": len(clips) + 1,
            "label": "Fight" if has_fight else top["event"],
            "category": "fight" if has_fight else "anomaly",
            "risk_level": top["risk_level"],
            "start_s": round(s, 2), "end_s": round(t, 2), "start": fmt_ts(s), "end": fmt_ts(t),
            "duration_s": round(t - s, 2), "duration": fmt_dur(t - s),
            "event_ids": [e["id"] for e in g], "event_types": sorted({e["event"] for e in g}),
            "confidence": round(max(e["confidence"] for e in g), 4),
            "max_fight_prob": round(max(e.get("max_fight_prob", 0) for e in g), 4),
            "max_risk_score": round(max(e.get("max_risk_score", 0) for e in g), 1),
            "peak_time_s": top.get("peak_time_s", (s + t) / 2),
            "tracking_ids": sorted({i for e in g for i in e.get("tracking_ids", [])}),
            "observed_behaviour": observed[:6],
        })
    return clips


# ----------------------------------------------------------------------------- cutting
def _ffmpeg() -> str | None:
    from backend.video_processing.analyzer import ffmpeg_exe
    return ffmpeg_exe()


def cut_clip(src: Path, dst: Path, start: float, end: float, keep_audio: bool = True) -> Path | None:
    """Frame-accurate cut of [start, end) to a browser-playable MP4. Falls back to OpenCV (MJPG .avi)."""
    exe = _ffmpeg()
    if exe:
        cmd = [exe, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
               "-map", "0:v:0"] + (["-map", "0:a:0?", "-c:a", "aac", "-b:a", "96k"] if keep_audio else ["-an"]) + \
              ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
        try:
            subprocess.run(cmd, check=True, timeout=900)
            if dst.exists() and dst.stat().st_size > 0:
                return dst
        except Exception as exc:
            log.warning("ffmpeg clip cut failed (%s); falling back to OpenCV", exc)
    # fallback: decode + re-encode with OpenCV (downloadable; may not play inline in every browser)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
    out = dst.with_suffix(".avi")
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    while True:
        ok, f = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > end:
            break
        vw.write(cv2.resize(f, (w, h)))
    cap.release(); vw.release()
    return out if out.exists() and out.stat().st_size > 0 else None


def _thumbnail(video: Path, t: float, dst: Path) -> bool:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok or f is None:
        return False
    h, w = f.shape[:2]
    cv2.imwrite(str(dst), cv2.resize(f, (480, int(480 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def extract_clips(events: list[dict], source_video: Path, annotated_video: Path | None, out_dir: Path,
                  duration: float, progress=None, min_level: str | None = None,
                  merge_gap: float | None = None) -> list[dict]:
    """Plan and cut every incident clip. Returns the clip list (also stored in report.json by the caller)."""
    clips = plan_clips(events, duration, merge_gap=merge_gap, min_level=min_level)
    cdir = out_dir / "clips"
    cdir.mkdir(parents=True, exist_ok=True)
    for k, c in enumerate(clips):
        if progress:
            progress(k / max(len(clips), 1), f"Cutting clip {k + 1} of {len(clips)} ({c['start']}–{c['end']})")
        orig = cut_clip(source_video, cdir / f"clip_{c['id']}.mp4", c["start_s"], c["end_s"])
        c["file"] = f"clips/{orig.name}" if orig else None
        if annotated_video is not None and Path(annotated_video).exists():
            ann = cut_clip(Path(annotated_video), cdir / f"clip_{c['id']}_annotated.mp4", c["start_s"], c["end_s"],
                           keep_audio=False)
            c["annotated_file"] = f"clips/{ann.name}" if ann else None
        else:
            c["annotated_file"] = None
        thumb = cdir / f"clip_{c['id']}.jpg"
        src_for_thumb = Path(annotated_video) if annotated_video and Path(annotated_video).exists() else source_video
        c["thumbnail"] = f"clips/{thumb.name}" if _thumbnail(src_for_thumb, c["peak_time_s"], thumb) else None
    (cdir / "all_clips.zip").unlink(missing_ok=True)  # stale archive from an earlier run
    return clips


def download_name(video_name: str, clip: dict, annotated: bool = False) -> str:
    """Self-describing file name: <video>_clip3_Fight_00-05-00_to_00-07-00[_annotated].mp4"""
    import re
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video_name).stem)[:40].strip("_") or "video"
    label = re.sub(r"[^A-Za-z0-9]+", "-", clip["label"]).strip("-")
    rng = f"{clip['start'].replace(':', '-')}_to_{clip['end'].replace(':', '-')}"
    src = clip.get("annotated_file" if annotated else "file") or ""
    ext = Path(src).suffix or ".mp4"
    return f"{stem}_clip{clip['id']}_{label}_{rng}{'_annotated' if annotated else ''}{ext}"


def clip_for_time(clips: list[dict], t: float) -> dict | None:
    return next((c for c in clips if c["start_s"] <= t <= c["end_s"]), None)


def build_zip(out_dir: Path, video_name: str | None = None) -> Path:
    """All clips of a job (original + annotated) in one archive, plus a CSV index."""
    rep = json.loads((out_dir / "report.json").read_text())
    zp = out_dir / "clips" / "all_clips.zip"
    (out_dir / "clips" / "clips.zip").unlink(missing_ok=True)  # archive from an older version
    if zp.exists() and zp.stat().st_mtime >= (out_dir / "report.json").stat().st_mtime:
        return zp
    video = video_name or rep["summary"].get("video", "video")
    lines = ["clip,label,risk_level,start,end,duration_s,confidence,original_file,annotated_file"]
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for c in rep.get("clips", []):
            names = {}
            for key, ann in (("file", False), ("annotated_file", True)):
                if c.get(key) and (out_dir / c[key]).exists():
                    names[key] = download_name(video, c, ann)
                    z.write(out_dir / c[key], names[key])
            lines.append(f"{c['id']},{c['label']},{c['risk_level']},{c['start']},{c['end']},{c['duration_s']},"
                         f"{c['confidence']},{names.get('file', '')},{names.get('annotated_file', '')}")
        z.writestr("clips_index.csv", "\n".join(lines) + "\n")
    return zp


def ensure_clips(job_id: str, source_video: Path) -> dict:
    """Create clips for a job analysed before clip support existed (or re-create them). Updates report.json."""
    out_dir = config.ANNOTATED_DIR / job_id
    rep = json.loads((out_dir / "report.json").read_text())
    ann = out_dir / rep["files"]["annotated_video"]
    rep["clips"] = extract_clips(rep["events"], Path(source_video), ann, out_dir, rep["summary"]["meta"]["duration"])
    rep["summary"]["clips"] = len(rep["clips"])
    rep["summary"]["fight_clips"] = sum(c["category"] == "fight" for c in rep["clips"])
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    return rep
