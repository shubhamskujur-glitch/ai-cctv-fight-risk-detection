@echo off
REM One-time setup on Windows 10/11 (Python 3.10+ must be on PATH)
cd /d %~dp0
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
REM NVIDIA GPU (optional): pip uninstall -y onnxruntime && pip install onnxruntime-gpu
if not exist .env copy .env.example .env
python run.py --check
pause
