"""Offline analysis of a recorded CCTV video: events with timestamps, annotated video, CSV/PDF/JSON report."""
from __future__ import annotations

import csv
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from backend import config
from backend.features.extractor import video_meta
from backend.prediction.engine import ModelBundle, StreamAnalyzer, WindowResult

log = logging.getLogger("had.analyzer")
SEVERITY_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def fmt_ts(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_browser_mp4(src: Path, dst: Path) -> bool:
    """Transcode to H.264/yuv420p MP4 with faststart so every browser can play it."""
    exe = ffmpeg_exe()
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)]
    try:
        subprocess.run(cmd, check=True, timeout=1800)
        return dst.exists() and dst.stat().st_size > 0
    except Exception as exc:
        log.warning("ffmpeg transcode failed: %s", exc)
        return False


# ---------------------------------------------------------------------------- event building
def classify_window(w: WindowResult, risk_cfg=None) -> tuple[str, str] | None:
    """Map one window to (event_type, severity) or None (used for live alerts and incident building)."""
    ind = w.risk["indicators"]
    lvl = w.risk["risk_level"]
    if w.fight_detected:
        return "Fight detected", "CRITICAL"
    if lvl == "LOW":
        return None
    if ind.get("chasing", 0) >= 0.5:
        return "Chasing / pursuit", lvl
    if ind.get("fall_struggle", 0) >= 0.5:
        return "Fall or struggle", lvl
    if lvl == "HIGH":
        return "Possible escalation", "HIGH"
    inter = max(ind.get("rapid_approach", 0), ind.get("repeated_contact", 0), ind.get("intense_interaction", 0),
                ind.get("escalating_motion", 0))
    if inter >= 0.5 or w.fight_prob >= 0.5:
        return "Suspicious interaction", "MEDIUM"
    return "Anomalous movement", "MEDIUM"


def _mid(w):
    return (w.t_start + w.t_end) / 2


def _make_event(ws, etype, sev, stride_s):
    # a window covers ~2 s; report the span between the first and last flagged window *centres*,
    # widened by half a hop, which aligns event boundaries with the behaviour rather than the window edges
    start = max(0.0, _mid(ws[0]) - stride_s / 2)
    end = _mid(ws[-1]) + stride_s / 2
    if etype == "Fight detected":
        conf = max(w.fight_prob for w in ws)
    elif etype == "Anomalous movement":
        conf = max(w.anomaly_pct for w in ws)
    else:
        conf = max(w.risk["risk_score"] for w in ws) / 100.0
    obs = []
    for w in ws:
        for o in w.risk["observed_behaviour"]:
            if o not in obs:
                obs.append(o)
    peak = max(ws, key=lambda w: (w.fight_prob if etype == "Fight detected" else w.risk["risk_score"]))
    return {"event": etype, "risk_level": sev, "start_s": round(start, 2), "end_s": round(end, 2),
            "start": fmt_ts(start), "end": fmt_ts(end), "duration_s": round(end - start, 2),
            "confidence": round(float(conf), 4), "max_fight_prob": round(max(w.fight_prob for w in ws), 4),
            "max_risk_score": round(max(w.risk["risk_score"] for w in ws), 1),
            "max_anomaly_pct": round(max(w.anomaly_pct for w in ws), 4),
            "tracking_ids": sorted({i for w in ws for i in (w.involved_ids or [])}),
            "observed_behaviour": obs[:6], "recommended_action": peak.risk["recommended_action"],
            "peak_time_s": round(_mid(peak), 2), "windows": len(ws)}


def build_events(windows: list[WindowResult], risk_cfg=None, merge_gap=1.5, min_windows=2) -> list[dict]:
    """Group flagged windows into incidents, then describe each incident:

    * an incident containing confirmed fight windows yields a CRITICAL "Fight detected" event (first to last fight
      window) and, if elevated-risk windows preceded the fight by >= 1 s, a separate escalation event for that
      lead-up period (the early-warning interval);
    * otherwise one event typed by its most severe / most frequent window category.
    Isolated single windows (except fights) are ignored to suppress flicker.
    """
    stride_s = config.WINDOW_STRIDE / config.ANALYSIS_FPS
    flagged = [(w, classify_window(w, risk_cfg)) for w in windows]
    incidents, cur, last_t = [], [], None
    for w, c in flagged:
        if c is None:
            continue
        if cur and _mid(w) - last_t > merge_gap:
            incidents.append(cur); cur = []
        cur.append((w, c)); last_t = _mid(w)
    if cur:
        incidents.append(cur)

    events = []
    for inc in incidents:
        fight_idx = [i for i, (_, c) in enumerate(inc) if c[0] == "Fight detected"]
        if fight_idx:
            # runs of fight windows (consecutive fight windows no further apart than merge_gap)
            runs, cur_run = [], [fight_idx[0]]
            for i in fight_idx[1:]:
                if _mid(inc[i][0]) - _mid(inc[cur_run[-1]][0]) <= merge_gap:
                    cur_run.append(i)
                else:
                    runs.append(cur_run); cur_run = [i]
            runs.append(cur_run)
            prev_end = 0
            for k, run in enumerate(runs):
                seg = inc[prev_end:run[0]]  # flagged non-fight windows before this fight run
                if len(seg) >= min_windows and _mid(inc[run[0]][0]) - _mid(seg[0][0]) >= 1.0:
                    sev = max((c[1] for _, c in seg), key=lambda s: SEVERITY_ORDER[s])
                    etype = "Possible escalation" if sev == "HIGH" else "Suspicious interaction"
                    events.append(_make_event([w for w, _ in seg], etype, sev, stride_s))
                end = run[-1] + 1
                if k == len(runs) - 1:  # aftermath up to 2 s belongs to the last fight
                    while end < len(inc) and _mid(inc[end][0]) - _mid(inc[run[-1]][0]) <= 2.0:
                        end += 1
                events.append(_make_event([w for w, _ in inc[run[0]:end]], "Fight detected", "CRITICAL", stride_s))
                prev_end = end
            tail = inc[prev_end:]
            if len(tail) >= min_windows:
                sev = max((c[1] for _, c in tail), key=lambda s: SEVERITY_ORDER[s])
                types = [c[0] for _, c in tail]
                events.append(_make_event([w for w, _ in tail], "Possible escalation" if sev == "HIGH"
                                          else max(set(types), key=types.count), sev, stride_s))
            continue
        if len(inc) < min_windows:
            continue
        sev = max((c[1] for _, c in inc), key=lambda s: SEVERITY_ORDER[s])
        types = [c[0] for _, c in inc]
        special = [t for t in ("Chasing / pursuit", "Fall or struggle") if types.count(t) >= 2]
        if special:
            etype = special[0]
        elif sev == "HIGH":
            etype = "Possible escalation"
        else:
            etype = max(set(types), key=types.count)
        events.append(_make_event([w for w, _ in inc], etype, sev, stride_s))
    events.sort(key=lambda e: e["start_s"])
    for i, e in enumerate(events, 1):
        e["id"] = i
    return events


# ---------------------------------------------------------------------------- analysis
def analyze_video(path: str | Path, job_id: str, camera_id: str = "UPLOAD",
                  progress: Callable[[float, str], None] | None = None,
                  on_window: Callable[[WindowResult], None] | None = None,
                  sensitivity: str = "standard") -> dict:
    t_start = time.time()
    path = Path(path)
    meta = video_meta(str(path))
    bundle = ModelBundle.get()
    sa = StreamAnalyzer(bundle)
    out_dir = config.ANNOTATED_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    src_fps = meta["fps"]
    # write annotated video at ~2x analysis rate for smooth playback
    out_fps = min(src_fps, 2 * config.ANALYSIS_FPS)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError("Cannot open video")
    W, H = meta["width"], meta["height"]
    scale = min(1.0, 960 / max(W, H))
    ow, oh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    raw_path = out_dir / "annotated_raw.avi"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), out_fps, (ow, oh))
    windows: list[WindowResult] = []
    timeline = []
    next_out, next_an = 0.0, 0.0
    idx, total = 0, max(meta["frames"], 1)
    keyframes: dict[float, np.ndarray] = {}
    bad = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = idx / src_fps
        idx += 1
        need_out, need_an = t + 1e-6 >= next_out, t + 1e-6 >= next_an
        if not (need_out or need_an):
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            bad += 1
            if bad > 50:
                break
            continue
        if need_an:
            next_an += 1.0 / config.ANALYSIS_FPS
            wr = sa.push(frame, t)
            if wr is not None:
                windows.append(wr)
                timeline.append(wr.as_dict())
                if on_window:
                    on_window(wr)
                if wr.risk["risk_level"] != "LOW":
                    keyframes[round(t, 2)] = cv2.resize(sa.annotate(frame, fmt_ts(t), camera_id), (480, int(480 * H / W)))
        if need_out:
            next_out += 1.0 / out_fps
            writer.write(cv2.resize(sa.annotate(frame, fmt_ts(t), camera_id), (ow, oh)))
        if progress and idx % 25 == 0:
            progress(min(0.94, idx / total), f"Analysing {fmt_ts(t)} / {fmt_ts(meta['duration'])}")
    cap.release(); writer.release()
    tail = sa.flush()
    if tail is not None:
        windows.append(tail); timeline.append(tail.as_dict())
    if progress:
        progress(0.95, "Encoding annotated video")
    annotated = out_dir / "annotated.mp4"
    if not to_browser_mp4(raw_path, annotated):
        annotated = raw_path  # still downloadable; may not play inline in all browsers
    else:
        raw_path.unlink(missing_ok=True)
    original_preview = out_dir / "original.mp4"
    if not to_browser_mp4(path, original_preview):
        original_preview = path

    from backend.video_processing.sensitivity import apply as apply_sensitivity, preset as sens_preset
    decided = apply_sensitivity(windows, sensitivity, bundle.fight.threshold, bundle.risk.cfg["levels"])
    events = build_events(decided)  # the timeline keeps the raw model output, so the setting can be changed later
    # event thumbnails
    for e in events:
        if keyframes:
            k = min(keyframes, key=lambda x: abs(x - e["peak_time_s"]))
            thumb = out_dir / f"event_{e['id']}.jpg"
            cv2.imwrite(str(thumb), keyframes[k])
            e["thumbnail"] = thumb.name
    # incident clips: the parts of the video that contain the events, as playable MP4s
    from backend.video_processing.clips import extract_clips
    clip_progress = (lambda f, m: progress(0.98 + 0.019 * f, m)) if progress else None
    try:
        sp = sens_preset(sensitivity)
        clips = extract_clips(events, path, annotated, out_dir, meta["duration"], clip_progress,
                              min_level=sp["clip_min_level"], merge_gap=sp["merge_gap"])
    except Exception as exc:  # clips are a convenience: never fail the whole analysis because of them
        log.warning("clip extraction failed: %s", exc)
        clips = []
    summary = {
        "job_id": job_id, "camera_id": camera_id, "video": path.name, "meta": meta,
        "clips": len(clips), "fight_clips": sum(c["category"] == "fight" for c in clips), "sensitivity": sensitivity,
        "analysed_windows": len(windows), "processing_time_s": round(time.time() - t_start, 1),
        "max_persons": int(max((w.n_persons for w in windows), default=0)),
        "unique_tracks": int(len({i for w in windows for i in w.track_ids})),
        "max_fight_prob": round(max((w.fight_prob for w in windows), default=0.0), 4),
        "max_risk_score": round(max((w.risk["risk_score"] for w in windows), default=0.0), 1),
        "events_by_level": {L: sum(e["risk_level"] == L for e in events) for L in SEVERITY_ORDER},
        "models": bundle.info(),
        "disclaimer": "Automated, advisory output. A human operator must review footage before any action. "
                      "Risk scores describe observed movement patterns, not intentions.",
    }
    for e in events:  # which clip each event is in
        e["clip_id"] = next((c["id"] for c in clips if e["id"] in c["event_ids"]), None)
    report = {"summary": summary, "events": events, "clips": clips, "timeline": timeline,
              "files": {"annotated_video": annotated.name, "original_video": original_preview.name if
                        original_preview.parent == out_dir else None}}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    write_csv(events, config.REPORTS_DIR / f"{job_id}_events.csv")
    try:
        write_pdf(report, out_dir, config.REPORTS_DIR / f"{job_id}_report.pdf")
    except Exception as exc:  # PDF is optional
        log.warning("PDF report failed: %s", exc)
    if progress:
        progress(1.0, "Done")
    return report


def write_csv(events, path: Path):
    cols = ["id", "event", "start", "end", "duration_s", "confidence", "risk_level", "max_fight_prob",
            "max_risk_score", "max_anomaly_pct", "tracking_ids", "observed_behaviour", "recommended_action", "clip_id"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in events:
            row = {k: e.get(k) for k in cols}
            row["tracking_ids"] = " ".join(map(str, e["tracking_ids"]))
            row["observed_behaviour"] = "; ".join(e["observed_behaviour"])
            w.writerow(row)


def write_pdf(report, img_dir: Path, path: Path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    s = report["summary"]
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm)
    el = [Paragraph("CCTV Behaviour Analysis Report", st["Title"]),
          Paragraph(f"Video: <b>{s['video']}</b> &nbsp; Camera: {s['camera_id']} &nbsp; Duration: "
                    f"{fmt_ts(s['meta']['duration'])} &nbsp; Generated: {time.strftime('%Y-%m-%d %H:%M')}", st["Normal"]),
          Spacer(1, 6),
          Paragraph(f"Max persons in frame: {s['max_persons']} &nbsp; Peak fight probability: {s['max_fight_prob']:.2f}"
                    f" &nbsp; Peak escalation risk: {s['max_risk_score']:.0f}/100", st["Normal"]),
          Spacer(1, 10)]
    rows = [["#", "Event", "Start", "End", "Conf.", "Risk", "Track IDs"]]
    for e in report["events"]:
        rows.append([e["id"], e["event"], e["start"], e["end"], f"{e['confidence'] * 100:.0f}%", e["risk_level"],
                     ", ".join(map(str, e["tracking_ids"][:6]))])
    if len(rows) == 1:
        rows.append(["-", "No anomalous events detected", "", "", "", "", ""])
    t = Table(rows, repeatRows=1, colWidths=[0.8 * cm, 5 * cm, 2 * cm, 2 * cm, 1.6 * cm, 2.2 * cm, 3.4 * cm])
    sev_col = {"CRITICAL": colors.HexColor("#fde2e2"), "HIGH": colors.HexColor("#ffedd5"),
               "MEDIUM": colors.HexColor("#fef9c3")}
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey)]
    for i, e in enumerate(report["events"], 1):
        if e["risk_level"] in sev_col:
            style.append(("BACKGROUND", (0, i), (-1, i), sev_col[e["risk_level"]]))
    t.setStyle(TableStyle(style))
    el += [t, Spacer(1, 12)]
    if report.get("clips"):
        el.append(Paragraph("<b>Incident clips</b> (saved next to this report and downloadable from the dashboard)",
                            st["Normal"]))
        for c in report["clips"]:
            el.append(Paragraph(f"Clip {c['id']}: <b>{c['label']}</b> {c['start']}–{c['end']} ({c['duration']}, "
                                f"{c['risk_level']}) – file {Path(c['file']).name if c.get('file') else 'n/a'}",
                                st["Normal"]))
        el.append(Spacer(1, 10))
    for e in report["events"][:12]:
        el.append(Paragraph(f"<b>#{e['id']} {e['event']}</b> ({e['start']}–{e['end']}, {e['risk_level']}): "
                            f"{'; '.join(e['observed_behaviour']) or '—'}. <i>{e['recommended_action']}</i>", st["Normal"]))
        th = img_dir / e.get("thumbnail", "")
        if e.get("thumbnail") and th.exists():
            el.append(Image(str(th), width=8 * cm, height=8 * cm * 9 / 16, kind="proportional"))
        el.append(Spacer(1, 6))
    el.append(Paragraph(f"<font size=7>{s['disclaimer']}</font>", st["Normal"]))
    doc.build(el)
