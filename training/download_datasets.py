"""Download the publicly accessible datasets and print instructions for gated ones.

Usage:
    python training/download_datasets.py               # download all auto datasets
    python training/download_datasets.py --only scfd
    python training/download_datasets.py --list

Datasets that require registration or acceptance of terms are NOT bypassed – instructions are printed.
Requires `git` (and `git-lfs` is not required for these three datasets).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.datasets_registry import DATASETS  # noqa: E402

RAW = ROOT / "datasets" / "raw"


def run(cmd, cwd=None):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def download(key: str) -> bool:
    d = DATASETS[key]
    dest = RAW / key
    if dest.exists() and any(dest.iterdir()):
        print(f"[skip] {key}: already present at {dest}")
        return True
    if shutil.which("git") is None:
        print("git is required: https://git-scm.com/download/win")
        return False
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"[download] {d['name']}")
    try:
        if d.get("sparse"):
            run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", d["git"], str(dest)])
            run(["git", "sparse-checkout", "set", *d["sparse"]], cwd=dest)
        else:
            run(["git", "clone", "--depth", "1", d["git"], str(dest)])
    except subprocess.CalledProcessError as exc:
        print(f"[error] {key}: {exc}. Delete {dest} and retry.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="dataset keys to download")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, d in DATASETS.items():
            print(f"{k:16s} {d['access']:7s} {d['task']:28s} {d['name']}")
        return
    keys = a.only or [k for k, d in DATASETS.items() if d["access"] == "auto"]
    ok = True
    for k in keys:
        if DATASETS[k]["access"] != "auto":
            print(f"[manual] {k}: {DATASETS[k]['instructions']}\n         official: {DATASETS[k]['official']}")
            continue
        ok &= download(k)
    print("\nGated datasets (manual download required):")
    for k, d in DATASETS.items():
        if d["access"] == "manual":
            print(f" - {k}: {d['official']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
