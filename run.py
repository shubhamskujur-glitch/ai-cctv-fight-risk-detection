"""One-command launcher.

    python run.py                    # start the dashboard + API on http://127.0.0.1:8000
    python run.py --port 8080 --host 0.0.0.0
    python run.py --check            # verify environment, models and GPU/CPU provider
    python run.py --train            # full pipeline: download -> prepare -> extract -> train -> evaluate
    python run.py --build-frontend   # rebuild frontend/dist (needs Node.js + `npm install` in frontend/)
    python run.py --demo             # create demo cameras from the bundled sample clips
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def step(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"step failed: {' '.join(cmd)}")


def check():
    ok = True
    print(f"Python {sys.version.split()[0]}")
    for m in ("numpy", "scipy", "cv2", "onnxruntime", "fastapi", "uvicorn", "sklearn", "reportlab", "imageio_ffmpeg"):
        try:
            mod = __import__(m)
            print(f"  [ok] {m} {getattr(mod, '__version__', '')}")
        except Exception as exc:
            print(f"  [!!] {m}: {exc}"); ok &= m not in ("sklearn", "reportlab", "imageio_ffmpeg")
    from backend import config
    from backend.runtime import device_summary
    print("  inference providers:", device_summary())
    for p in (config.DETECTOR_NANODET, config.EMBEDDER_MOBILENET, config.FIGHT_MODEL, config.ANOMALY_MODEL, config.RISK_CONFIG):
        print(f"  [{'ok' if p.exists() else '!!'}] {p.relative_to(ROOT)}")
        ok &= p.exists()
    print("  frontend build:", "ok" if (config.FRONTEND_DIST / "index.html").exists() else "missing (python run.py --build-frontend)")
    return ok


def demo():
    from backend.database.db import DB
    db = DB()
    samples = sorted((ROOT / "samples").glob("*.mp4"))
    locs = ["Main Entrance", "Food Court", "Parking Level 1", "Platform 2"]
    for i, s in enumerate(samples[:4]):
        db.add_camera(f"CAM_{i + 1:02d}", s.stem.replace("_", " ").title(), locs[i % len(locs)], "file", str(s.relative_to(ROOT)))
        print("added demo camera", f"CAM_{i + 1:02d}", s.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--build-frontend", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    if a.check:
        sys.exit(0 if check() else 1)
    if a.train:
        for s in (["training/download_datasets.py"], ["training/prepare_dataset.py"], ["training/extract_features.py"],
                  ["training/train_fight_model.py"], ["training/train_anomaly_model.py"], ["training/train_risk_model.py"],
                  ["training/evaluate_models.py"]):
            step([py, *s])
        return
    if a.build_frontend:
        npm = "npm.cmd" if sys.platform == "win32" else "npm"
        step([npm, "install", "--prefix", "frontend"])
        step([npm, "run", "build", "--prefix", "frontend"])
        return
    if a.demo:
        demo()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}"
    print(f"\n  Dashboard: {url}\n  API docs : {url}/docs\n")
    if not a.no_browser:
        try:
            import threading
            threading.Timer(2.0, lambda: webbrowser.open(url)).start()
        except Exception:
            pass
    uvicorn.run("backend.main:app", host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
