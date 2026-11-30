"""Detection sensitivity: how much evidence is needed before a fight is declared and a clip is cut.

The model output (per-window fight probability, risk score, indicators) never changes. Sensitivity only changes
the decision rules applied to it, so a video that was already analysed can be re-decided in seconds from the saved
timeline, without running the models again.

* standard – the validated operating point (threshold chosen on the validation set, 2 consecutive windows).
             All reported test metrics refer to this setting.
* balanced – higher threshold, the fight must last ~2 s and involve >= 2 people close together; clips only for
             HIGH and CRITICAL incidents.
* strict   – very high threshold, the fight must last ~3 s and involve >= 2 people close together; clips only for
             confirmed fights. Use for busy, cluttered scenes where standard over-detects.
"""
from __future__ import annotations

import copy

from backend.prediction.engine import WindowResult
from backend.prediction.risk import RECOMMEND

PRESETS = {
    "standard": {"label": "Standard", "threshold": None, "consecutive": 2, "require_pair": False,
                 "clip_min_level": "MEDIUM", "merge_gap": 5.0, "level_shift": 0.0,
                 "description": "Validated setting: catches the most incidents, more false alarms in busy scenes."},
    "balanced": {"label": "Balanced", "threshold": 0.85, "consecutive": 4, "require_pair": True,
                 "clip_min_level": "HIGH", "merge_gap": 5.0, "level_shift": 10.0,
                 "description": "Fight must last ~2 s between people close together. Clips for HIGH and CRITICAL only."},
    "strict": {"label": "Strict", "threshold": 0.95, "consecutive": 6, "require_pair": True,
               "clip_min_level": "CRITICAL", "merge_gap": 5.0, "level_shift": 20.0,
               "description": "Only strong, sustained fights (~3 s). Clips for confirmed fights only."},
}
DEFAULT = "standard"


def preset(name: str | None) -> dict:
    return PRESETS.get((name or DEFAULT).lower(), PRESETS[DEFAULT])


def windows_from_timeline(timeline: list[dict]) -> list[WindowResult]:
    out = []
    for d in timeline:
        risk = {"risk_score": d["risk_score"], "risk_level": d["risk_level"], "indicators": d.get("indicators", {}),
                "observed_behaviour": d.get("observed_behaviour", []),
                "recommended_action": d.get("recommended_action", RECOMMEND.get(d["risk_level"], ""))}
        out.append(WindowResult(d["t_start"], d["t_end"], d["fight_prob"], d["fight_detected"], d["anomaly_pct"], risk,
                                d.get("n_persons", 0), d.get("track_ids", []), d.get("involved_ids", []),
                                d.get("max_speed", 0.0), d.get("motion_intensity", 0.0), d.get("states", {})))
    return out


def apply(windows: list[WindowResult], name: str, model_threshold: float, levels: dict) -> list[WindowResult]:
    """Re-decide fight / risk level per window under a sensitivity preset. Returns new objects."""
    p = preset(name)
    if p["threshold"] is None:  # standard: the decisions made during analysis are the validated ones
        return windows
    thr = max(p["threshold"], model_threshold)
    hits = [w.fight_prob >= thr and (not p["require_pair"] or len(w.involved_ids or []) >= 2) for w in windows]
    detected = [False] * len(windows)
    i = 0
    while i < len(hits):  # runs of consecutive hits; a run long enough counts as a fight over its whole length
        if hits[i]:
            j = i
            while j < len(hits) and hits[j]:
                j += 1
            if j - i >= p["consecutive"]:
                for k in range(i, j):
                    detected[k] = True
            i = j
        else:
            i += 1
    med, high = levels.get("medium", 40.0) + p["level_shift"], levels.get("high", 70.0) + p["level_shift"]
    out = []
    for w, fd in zip(windows, detected):
        nw = copy.copy(w)
        nw.risk = dict(w.risk)
        nw.fight_detected = fd
        s = w.risk["risk_score"]
        lvl = "CRITICAL" if fd else ("HIGH" if s >= high else ("MEDIUM" if s >= med else "LOW"))
        nw.risk["risk_level"] = lvl
        nw.risk["recommended_action"] = RECOMMEND[lvl]
        if not fd:  # the classifier line stays only where the fight is confirmed under this setting
            nw.risk["observed_behaviour"] = [o for o in w.risk.get("observed_behaviour", [])
                                             if not o.startswith("Fight-like")] or w.risk.get("observed_behaviour", [])
        out.append(nw)
    return out


def reapply(job_id: str, name: str, source_video, progress=None) -> dict:
    """Re-decide events and re-cut clips of an analysed video under another sensitivity. No model is re-run."""
    import json
    from pathlib import Path
    from backend import config
    from backend.video_processing.analyzer import SEVERITY_ORDER, build_events, write_csv, write_pdf
    from backend.video_processing.clips import extract_clips
    out_dir = config.ANNOTATED_DIR / job_id
    rep = json.loads((out_dir / "report.json").read_text())
    models = rep["summary"].get("models", {})
    windows = apply(windows_from_timeline(rep["timeline"]), name, models.get("fight_threshold", 0.5),
                    models.get("risk_levels", {"medium": 40.0, "high": 70.0}))
    events = build_events(windows)
    for e in events:  # the table shows the event's clip thumbnail instead
        e["thumbnail"] = None
    cdir = out_dir / "clips"
    if cdir.exists():  # clips of the previous setting
        for f in cdir.glob("clip_*"):
            f.unlink(missing_ok=True)
    p = preset(name)
    ann = out_dir / rep["files"]["annotated_video"]
    clips = extract_clips(events, Path(source_video), ann, out_dir, rep["summary"]["meta"]["duration"], progress,
                          min_level=p["clip_min_level"], merge_gap=p["merge_gap"])
    for e in events:
        e["clip_id"] = next((c["id"] for c in clips if e["id"] in c["event_ids"]), None)
    rep["events"], rep["clips"] = events, clips
    rep["summary"].update({"sensitivity": name, "clips": len(clips),
                           "fight_clips": sum(c["category"] == "fight" for c in clips),
                           "events_by_level": {L: sum(e["risk_level"] == L for e in events) for L in SEVERITY_ORDER}})
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    write_csv(events, config.REPORTS_DIR / f"{job_id}_events.csv")
    try:
        write_pdf(rep, out_dir, config.REPORTS_DIR / f"{job_id}_report.pdf")
    except Exception:
        pass
    return rep
