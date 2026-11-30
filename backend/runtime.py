"""ONNX Runtime session factory with automatic GPU -> CPU fallback."""
from __future__ import annotations

import logging
import os

import onnxruntime as ort

log = logging.getLogger("had.runtime")
ort.set_default_logger_severity(3)

_PREFERRED = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]


def available_providers() -> list[str]:
    avail = ort.get_available_providers()
    forced = os.environ.get("HAD_FORCE_CPU", "0") == "1"
    if forced:
        return ["CPUExecutionProvider"]
    return [p for p in _PREFERRED if p in avail] or ["CPUExecutionProvider"]


def make_session(path: str, threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = threads
    providers = available_providers()
    try:
        sess = ort.InferenceSession(str(path), so, providers=providers)
    except Exception as exc:  # GPU provider present but broken (driver/CUDA mismatch)
        log.warning("Falling back to CPU for %s: %s", path, exc)
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    log.info("Loaded %s with providers %s", os.path.basename(str(path)), sess.get_providers())
    return sess


def device_summary() -> dict:
    return {"onnxruntime": ort.__version__, "providers": available_providers(),
            "gpu": any(p != "CPUExecutionProvider" for p in available_providers())}
