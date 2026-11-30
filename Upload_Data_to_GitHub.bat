@echo off
setlocal
title Upload datasets and outputs to GitHub
cd /d "%~dp0"
if not exist ".git" (
  echo Run Upload_to_GitHub.bat first.
  pause
  exit /b 1
)
git config http.postBuffer 524288000
git config core.autocrlf false

rem --- never upload real passwords: skip .env if a password or token is filled in
findstr /R /C:"^SMTP_PASSWORD=..*" /C:"^TELEGRAM_BOT_TOKEN=..*" .env >nul 2>nul
if not errorlevel 1 (
  echo .env now contains a password or token, so it will NOT be uploaded.
  set SKIPENV=1
)

echo Uploading in parts. Large parts can take several minutes each - please keep this window open.
call :part ".gitignore" "Include datasets, outputs and settings file"
if not defined SKIPENV call :part ".env" "Add settings file (no passwords set)"
call :part "datasets/raw/airtlab" "Add AIRTLab dataset videos"
call :part "datasets/raw/scfd" "Add SCFD dataset videos"
call :part "datasets/raw/ucsd_ped2" "Add UCSD Ped2 dataset"
call :part "datasets" "Add processed features and dataset files"
call :part "outputs" "Add analysed videos, clips, reports and database"
call :part "." "Add remaining files"
echo.
echo === Final check ===
git push -u origin main
if errorlevel 1 set FAILED=1
if defined FAILED (
  echo.
  echo Some parts failed to upload. Run this file again to retry - finished parts are skipped.
  pause
  exit /b 1
)
echo.
echo Done. Datasets and outputs are on GitHub.
pause
exit /b 0

:part
echo.
echo === %~2 ===
git add -A -- "%~1"
git diff --cached --quiet && (echo Nothing new. & exit /b 0)
git commit -q -m "%~2"
git push -u origin main
if errorlevel 1 set FAILED=1
exit /b 0
