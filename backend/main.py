"""FastAPI backend: REST API + WebSocket + MJPEG streams + static React dashboard."""
from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from backend import config
from backend.alerts.manager import AlertManager, WSHub
from backend.database.db import DB
from backend.live.cameras import CameraManager
from backend.runtime import device_summary

log = logging.getLogger("had.api")
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}
db = DB()
hub = WSHub()
alerts = AlertManager(db, hub)
cams = CameraManager(db, alerts, hub)
executor = ThreadPoolExecutor(max_workers=1)  # video analysis is CPU/GPU-bound: one job at a time
job_sensitivity: dict[str, str] = {}  # sensitivity chosen at upload, per job
_models_error: str | None = None


def _warm_models():
    global _models_error
    try:
        from backend.prediction.engine import ModelBundle
        ModelBundle.get()
        _models_error = None
    except Exception as exc:
        _models_error = str(exc)
        log.error("model loading failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    threading.Thread(target=_warm_models, daemon=True).start()
    # mark jobs interrupted by a previous shutdown
    for j in db.jobs():
        if j["status"] in ("queued", "processing"):
            db.update_job(j["id"], status="failed", error="interrupted by server restart", message="Interrupted")
    for c in db.cameras():  # resume configured cameras
        if c.get("enabled", 1):
            try:
                cams.start(c["id"])
            except Exception as exc:
                log.warning("camera %s not started: %s", c["id"], exc)
    yield
    cams.stop_all()


app = FastAPI(title="AI CCTV Anomalous Behaviour & Fight-Risk System", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------------------------------- system
@app.get("/api/health")
def health():
    info = {}
    try:
        from backend.prediction.engine import ModelBundle
        if ModelBundle._instance is not None:
            info = ModelBundle._instance.info()
    except Exception:
        pass
    return {"status": "ok", "models_loaded": bool(info), "models_error": _models_error, "models": info,
            "device": device_summary(), "notification_channels": alerts.channels()}


@app.get("/api/overview")
def overview():
    st = cams.status()
    active = [c for c in st if c.get("state") == "live"]
    open_alerts = [a for a in db.alerts(limit=1000) if a["status"] in ("NEW", "ACKNOWLEDGED")]
    all_alerts = db.alerts(limit=5000)
    return {
        "cameras_total": len(st), "cameras_active": len(active),
        "people_detected": int(sum(c.get("n_persons", 0) or 0 for c in active)),
        "active_anomalies": len(open_alerts),
        "fights_detected": sum(a["event"] == "Fight detected" for a in all_alerts),
        "high_risk_situations": sum(a["level"] in ("HIGH", "CRITICAL") for a in open_alerts),
        "alerts_by_level": {L: sum(a["level"] == L for a in open_alerts) for L in ("CRITICAL", "HIGH", "MEDIUM", "LOW")},
        "recent_alerts": all_alerts[:8], "cameras": st,
        "jobs": {"total": len(db.jobs()), "done": sum(j["status"] == "done" for j in db.jobs())},
    }


# ------------------------------------------------------------------------------------------- cameras
class CameraIn(BaseModel):
    id: str | None = None
    name: str
    location: str = ""
    source_type: str = "file"  # file | rtsp | http | webcam
    source: str
    autostart: bool = True


@app.get("/api/cameras")
def list_cameras():
    return cams.status()


@app.post("/api/cameras")
def add_camera(c: CameraIn):
    if c.source_type not in ("file", "rtsp", "http", "webcam"):
        raise HTTPException(400, "source_type must be file|rtsp|http|webcam")
    if c.source_type == "file":
        p = Path(c.source) if Path(c.source).is_absolute() else config.ROOT / c.source
        if not p.exists():
            raise HTTPException(400, f"file not found: {c.source}")
    existing = {x["id"] for x in db.cameras()}
    cid = c.id or next(f"CAM_{i:02d}" for i in range(1, 1000) if f"CAM_{i:02d}" not in existing)
    db.add_camera(cid, c.name, c.location, c.source_type, c.source)
    if c.autostart:
        cams.start(cid)
    return {"id": cid}


@app.post("/api/cameras/{cid}/start")
def start_camera(cid: str):
    try:
        cams.start(cid)
    except KeyError:
        raise HTTPException(404, "camera not found")
    return {"ok": True}


@app.post("/api/cameras/{cid}/stop")
def stop_camera(cid: str):
    cams.stop(cid)
    return {"ok": True}


@app.delete("/api/cameras/{cid}")
def delete_camera(cid: str):
    cams.stop(cid)
    db.delete_camera(cid)
    return {"ok": True}


@app.get("/api/cameras/{cid}/history")
def camera_history(cid: str):
    w = cams.workers.get(cid)
    return list(w.history) if w else []


@app.get("/api/cameras/{cid}/snapshot.jpg")
def snapshot(cid: str):
    from fastapi.responses import Response
    w = cams.workers.get(cid)
    jpg = w.get_jpeg() if w else None
    return Response(jpg or cams.placeholder(), media_type="image/jpeg")


@app.get("/api/cameras/{cid}/stream.mjpg")
async def mjpeg(cid: str):
    async def gen():
        last = None
        while True:
            w = cams.workers.get(cid)
            jpg = w.get_jpeg() if w and w.is_alive() else cams.placeholder()
            if jpg is not last:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                last = jpg
            await asyncio.sleep(1 / 12)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------------------------------- uploads / jobs
def _run_job(jid: str):
    from backend.video_processing.analyzer import analyze_video
    j = db.job(jid)
    db.update_job(jid, status="processing", progress=0.01, message="Loading models")
    last_pub = [0.0]

    def progress(p, msg):
        db.update_job(jid, progress=round(p, 4), message=msg)
        if time.time() - last_pub[0] > 0.5 or p >= 1:
            last_pub[0] = time.time()
            hub.publish("job_progress", {"job_id": jid, "progress": p, "message": msg})

    def on_window(w):
        hub.publish("job_window", {"job_id": jid, **w.as_dict()})

    try:
        rep = analyze_video(j["path"], jid, j["camera_id"] or "UPLOAD", progress, on_window,
                            sensitivity=job_sensitivity.get(jid, "standard"))
        db.update_job(jid, status="done", progress=1.0, message="Completed", finished_at=time.time(), summary=rep["summary"])
        clip_of = {c["id"]: c for c in rep.get("clips", [])}
        for e in rep["events"]:
            if e["risk_level"] in ("HIGH", "CRITICAL", "MEDIUM"):
                c = clip_of.get(e.get("clip_id"))
                clip_ref = f"job:{jid}/{c.get('annotated_file') or c.get('file')}" if c and (c.get("annotated_file") or c.get("file")) else None
                alerts.raise_alert({"camera_id": j["camera_id"] or "UPLOAD", "location": f"Recorded video {j['filename']}",
                                    "level": e["risk_level"], "event": e["event"], "risk_score": e["max_risk_score"],
                                    "confidence": e["confidence"], "observed": e["observed_behaviour"],
                                    "recommended": e["recommended_action"], "source": "upload", "job_id": jid,
                                    "video_time": e["start_s"], "tracking_ids": e["tracking_ids"],
                                    "clip": clip_ref}, dedupe=False)
        hub.publish("job_done", {"job_id": jid, "summary": rep["summary"]})
    except Exception as exc:
        log.exception("job %s failed", jid)
        db.update_job(jid, status="failed", error=str(exc), message="Failed")
        hub.publish("job_failed", {"job_id": jid, "error": str(exc)})


@app.post("/api/videos/upload")
async def upload(file: UploadFile = File(...), camera_id: str = Form("UPLOAD"), auto_analyze: bool = Form(True),
                 sensitivity: str = Form("standard")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported format {ext}. Allowed: {', '.join(sorted(ALLOWED))}")
    jid = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    dest = config.UPLOAD_DIR / f"{jid}{ext}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f, length=4 * 1024 * 1024)
    from backend.features.extractor import video_meta
    try:
        meta = video_meta(str(dest))
        if meta["frames"] <= 0 and meta["duration"] <= 0:
            raise IOError("no frames")
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"Unreadable or corrupted video: {exc}")
    db.add_job(jid, file.filename, str(dest), camera_id)
    from backend.video_processing.sensitivity import PRESETS
    job_sensitivity[jid] = sensitivity if sensitivity in PRESETS else "standard"
    if auto_analyze:
        db.update_job(jid, status="queued", message="Queued")
        executor.submit(_run_job, jid)
    return {"job_id": jid, "meta": meta}


@app.post("/api/jobs/{jid}/analyze")
def analyze(jid: str):
    j = db.job(jid)
    if not j:
        raise HTTPException(404)
    if j["status"] in ("queued", "processing"):
        return {"ok": True, "status": j["status"]}
    db.update_job(jid, status="queued", message="Queued", progress=0)
    executor.submit(_run_job, jid)
    return {"ok": True}


@app.get("/api/jobs")
def jobs():
    return db.jobs()


@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = db.job(jid)
    if not j:
        raise HTTPException(404)
    return j


def _job_file(jid: str, name: str) -> Path:
    p = (config.ANNOTATED_DIR / jid / name).resolve()
    if config.ANNOTATED_DIR.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return p


@app.get("/api/jobs/{jid}/report")
def job_report(jid: str):
    return FileResponse(_job_file(jid, "report.json"), media_type="application/json")


@app.get("/api/jobs/{jid}/video/{kind}")
def job_video(jid: str, kind: str, download: bool = False):
    import json as _json
    rep = _json.loads(_job_file(jid, "report.json").read_text())
    if kind == "annotated":
        p = _job_file(jid, rep["files"]["annotated_video"])
    elif kind == "original":
        name = rep["files"].get("original_video")
        p = _job_file(jid, name) if name else Path(db.job(jid)["path"])
    else:
        raise HTTPException(404)
    media = "video/mp4" if p.suffix == ".mp4" else "video/x-msvideo"
    return FileResponse(p, media_type=media, filename=f"{jid}_{kind}{p.suffix}" if download else None)


@app.get("/api/jobs/{jid}/thumb/{name}")
def job_thumb(jid: str, name: str):
    return FileResponse(_job_file(jid, name), media_type="image/jpeg")


@app.get("/api/jobs/{jid}/events.csv")
def job_csv(jid: str):
    p = config.REPORTS_DIR / f"{jid}_events.csv"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="text/csv", filename=f"{jid}_events.csv")


@app.get("/api/jobs/{jid}/report.pdf")
def job_pdf(jid: str):
    p = config.REPORTS_DIR / f"{jid}_report.pdf"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="application/pdf", filename=f"{jid}_report.pdf")


@app.get("/api/sensitivity")
def sensitivity_presets():
    from backend.video_processing.sensitivity import DEFAULT, PRESETS
    return {"default": DEFAULT, "presets": [{"id": k, "label": v["label"], "description": v["description"]}
                                            for k, v in PRESETS.items()]}


def _run_reapply(jid: str, name: str):
    from backend.video_processing.sensitivity import PRESETS, reapply
    j = db.job(jid)
    db.update_job(jid, status="processing", progress=0.0, message=f"Applying {PRESETS[name]['label']} sensitivity")
    hub.publish("job_progress", {"job_id": jid, "progress": 0.0, "message": "Applying sensitivity"})

    def progress(f, msg):
        db.update_job(jid, progress=round(f, 4), message=msg)
        hub.publish("job_progress", {"job_id": jid, "progress": f, "message": msg})

    try:
        rep = reapply(jid, name, Path(j["path"]), progress)
        db.update_job(jid, status="done", progress=1.0, message="Completed", summary=rep["summary"])
        hub.publish("job_done", {"job_id": jid, "summary": rep["summary"]})
    except Exception as exc:
        log.exception("sensitivity re-apply failed for %s", jid)
        db.update_job(jid, status="done", progress=1.0, message=f"Sensitivity change failed: {exc}")
        hub.publish("job_failed", {"job_id": jid, "error": str(exc)})


@app.post("/api/jobs/{jid}/sensitivity")
def set_sensitivity(jid: str, preset: str):
    """Re-decide events and re-cut clips of an analysed video with another sensitivity (models are not re-run)."""
    from backend.video_processing.sensitivity import PRESETS
    if preset not in PRESETS:
        raise HTTPException(400, f"preset must be one of {list(PRESETS)}")
    j = db.job(jid)
    if not j or j["status"] != "done":
        raise HTTPException(400, "the video has to be analysed first")
    _job_file(jid, "report.json")
    db.update_job(jid, status="queued", message="Queued: sensitivity change", progress=0.0)
    executor.submit(_run_reapply, jid, preset)
    return {"ok": True}


@app.get("/api/jobs/{jid}/clips")
def job_clips(jid: str):
    import json as _json
    rep = _json.loads(_job_file(jid, "report.json").read_text())
    return {"clips": rep.get("clips"), "generated": "clips" in rep}


@app.post("/api/jobs/{jid}/clips")
def make_clips(jid: str):
    """(Re)generate incident clips, e.g. for a video analysed before clip support existed."""
    from backend.video_processing.clips import ensure_clips
    j = db.job(jid)
    if not j or j["status"] != "done":
        raise HTTPException(400, "the video has not been analysed yet")
    rep = ensure_clips(jid, Path(j["path"]))
    return {"clips": rep["clips"]}


@app.get("/api/jobs/{jid}/clips.zip")
def job_clips_zip(jid: str):
    from backend.video_processing.clips import build_zip
    _job_file(jid, "report.json")
    j = db.job(jid)
    name = (j or {}).get("filename") or jid
    zp = build_zip(config.ANNOTATED_DIR / jid, name)
    return FileResponse(zp, media_type="application/zip", filename=f"{Path(name).stem}_clips.zip")


@app.get("/api/jobs/{jid}/clips/{name}")
def job_clip_file(jid: str, name: str, download: bool = False):
    import json as _json
    from backend.video_processing.clips import download_name
    p = _job_file(jid, f"clips/{name}")
    media = {".mp4": "video/mp4", ".avi": "video/x-msvideo", ".jpg": "image/jpeg"}.get(p.suffix, "application/octet-stream")
    fname = None
    if download:  # self-describing name with the clip's time range
        rep = _json.loads(_job_file(jid, "report.json").read_text())
        fname = f"{jid}_{name}"
        for c in rep.get("clips") or []:
            for key, ann in (("file", False), ("annotated_file", True)):
                if c.get(key) and c[key].endswith("/" + name):
                    fname = download_name((db.job(jid) or {}).get("filename") or jid, c, ann)
    return FileResponse(p, media_type=media, filename=fname)


@app.post("/api/jobs/{jid}/simulate_live")
def simulate_live(jid: str, location: str = "Simulated feed"):
    j = db.job(jid)
    if not j:
        raise HTTPException(404)
    existing = {x["id"] for x in db.cameras()}
    cid = next(f"CAM_{i:02d}" for i in range(1, 1000) if f"CAM_{i:02d}" not in existing)
    db.add_camera(cid, f"Sim: {j['filename']}", location, "file", j["path"])
    cams.start(cid)
    return {"id": cid}


# ------------------------------------------------------------------------------------------- alerts
@app.get("/api/alerts")
def list_alerts(status: str | None = None, level: str | None = None, limit: int = 200):
    return db.alerts(status, level, limit)


@app.post("/api/alerts/{aid}/{action}")
def alert_action(aid: int, action: str, note: str | None = None):
    m = {"acknowledge": "ACKNOWLEDGED", "dismiss": "DISMISSED", "resolve": "RESOLVED"}
    if action not in m:
        raise HTTPException(400, "action must be acknowledge|dismiss|resolve")
    if not db.alert(aid):
        raise HTTPException(404)
    db.set_alert_status(aid, m[action], note)
    a = db.alert(aid)
    hub.publish("alert_update", a)
    return a


@app.get("/api/alerts/{aid}/clip")
def alert_clip(aid: int):
    a = db.alert(aid)
    if not a or not a.get("clip"):
        raise HTTPException(404, "no clip for this alert")
    if a["clip"].startswith("job:"):  # incident clip of an analysed upload
        jid, rel = a["clip"][4:].split("/", 1)
        p = _job_file(jid, rel)
    else:
        p = config.OUTPUTS_DIR / "alert_clips" / a["clip"]
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4" if p.suffix == ".mp4" else "video/x-msvideo")


@app.post("/api/notifications/test")
def test_notifications():
    return alerts.test()


@app.get("/api/training/metrics")
def training_metrics():
    import json as _json
    out = {}
    for k in ("fight", "anomaly", "risk"):
        p = config.TRAINING_RESULTS_DIR / k / "metrics.json"
        if p.exists():
            d = _json.loads(p.read_text())
            d.pop("gru_history", None)
            out[k] = d
    return out


@app.get("/api/training/plot/{task}/{name}")
def training_plot(task: str, name: str):
    p = (config.TRAINING_RESULTS_DIR / task / name).resolve()
    if config.TRAINING_RESULTS_DIR.resolve() not in p.parents or not p.exists() or p.suffix != ".png":
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


# ------------------------------------------------------------------------------------------- websocket
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    await hub.register(ws)
    try:
        await ws.send_json({"type": "hello", "data": {"cameras": cams.status()}})
        while True:
            await ws.receive_text()  # keep-alive pings from the client
    except WebSocketDisconnect:
        pass
    finally:
        hub.unregister(ws)


# ------------------------------------------------------------------------------------------- frontend
if config.FRONTEND_DIST.exists():
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        p = (config.FRONTEND_DIST / path).resolve()
        if path and config.FRONTEND_DIST.resolve() in p.parents and p.is_file() and p.name != "index.html":
            # app.js / app.css are requested with ?v=<content hash>; revalidate anyway so an update is never missed
            return FileResponse(p, headers={"Cache-Control": "no-cache"})
        # the page itself is never cached, so a new build is picked up on the next load
        return FileResponse(config.FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-store"})
else:
    @app.get("/", include_in_schema=False)
    def root():
        return JSONResponse({"message": "Frontend not built. Run: python run.py --build-frontend", "docs": "/docs"})
