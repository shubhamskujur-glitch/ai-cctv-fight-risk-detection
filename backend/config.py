"""Central configuration. Values can be overridden with environment variables or a .env file."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# ---- paths -----------------------------------------------------------------
MODELS_DIR = ROOT / "models"
DATASETS_DIR = ROOT / "datasets"
OUTPUTS_DIR = ROOT / "outputs"
UPLOAD_DIR = OUTPUTS_DIR / "uploads"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated_videos"
REPORTS_DIR = OUTPUTS_DIR / "event_reports"
TRAINING_RESULTS_DIR = OUTPUTS_DIR / "training_results"
DB_PATH = Path(env("HAD_DB_PATH", str(OUTPUTS_DIR / "surveillance.db")))
FRONTEND_DIST = ROOT / "frontend" / "dist"

DETECTOR_NANODET = MODELS_DIR / "person_detection" / "object_detection_nanodet_2022nov.onnx"
DETECTOR_YOLOX = MODELS_DIR / "person_detection" / "object_detection_yolox_2022nov.onnx"
EMBEDDER_MOBILENET = MODELS_DIR / "feature_extractor" / "image_classification_mobilenetv2_2022apr.onnx"
FIGHT_MODEL = MODELS_DIR / "fight_detection" / "fight_model.npz"
ANOMALY_MODEL = MODELS_DIR / "anomaly_detection" / "anomaly_model.npz"
RISK_CONFIG = MODELS_DIR / "risk_prediction" / "risk_config.json"

# ---- analysis parameters (MUST match training; stored inside model files too) --
ANALYSIS_FPS = 8.0          # frames per second actually analysed
WINDOW_FRAMES = 16          # 2.0 s temporal window
WINDOW_STRIDE = 4           # 0.5 s hop between windows at inference
DETECT_MAX_SIDE = 640       # frames are resized so the long side <= this before detection
DETECTOR_NAME = env("HAD_DETECTOR", "nanodet")  # nanodet | yolox | ultralytics
PERSON_CONF = env_float("HAD_PERSON_CONF", 0.35)

# ---- incident clips -------------------------------------------------------------
CLIP_PAD_S = env_float("HAD_CLIP_PAD_S", 2.0)              # seconds of context before/after each incident
CLIP_MERGE_GAP_S = env_float("HAD_CLIP_MERGE_GAP_S", 5.0)  # events closer than this become one clip
CLIP_MIN_LEVEL = env("HAD_CLIP_MIN_LEVEL", "MEDIUM")       # lowest risk level that gets a clip

# ---- alerting ---------------------------------------------------------------
ALERT_COOLDOWN_S = env_float("HAD_ALERT_COOLDOWN_S", 20.0)
SMTP_HOST = env("SMTP_HOST")
SMTP_PORT = env_int("SMTP_PORT", 587)
SMTP_USER = env("SMTP_USER")
SMTP_PASSWORD = env("SMTP_PASSWORD")
SMTP_FROM = env("SMTP_FROM", SMTP_USER)
ALERT_EMAIL_TO = env("ALERT_EMAIL_TO")
ALERT_EMAIL_MIN_LEVEL = env("ALERT_EMAIL_MIN_LEVEL", "HIGH")
TELEGRAM_BOT_TOKEN = env("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = env("TELEGRAM_CHAT_ID")
TELEGRAM_MIN_LEVEL = env("TELEGRAM_MIN_LEVEL", "HIGH")
TELEGRAM_API_BASE = env("TELEGRAM_API_BASE", "https://api.telegram.org")

for _d in (UPLOAD_DIR, ANNOTATED_DIR, REPORTS_DIR, TRAINING_RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
