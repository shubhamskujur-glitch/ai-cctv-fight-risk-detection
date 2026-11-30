@echo off
setlocal
title Sentinel Dashboard Launcher
cd /d "%~dp0"
set "URL=http://127.0.0.1:8000"

rem --- already running? just open the browser
call :check
if %errorlevel%==0 goto open

rem --- first run: create the Python environment
if not exist ".venv\Scripts\python.exe" (
  echo First run - installing dependencies, this takes a few minutes...
  call install_windows.bat
)
if not exist ".venv\Scripts\python.exe" (
  echo Setup failed - see the messages above.
  pause
  exit /b 1
)

echo Starting the Sentinel server...
start "Sentinel Server - close this window to stop" /min ".venv\Scripts\python.exe" run.py --no-browser

set /a tries=0
:wait
timeout /t 2 /nobreak >nul
call :check
if %errorlevel%==0 goto open
set /a tries+=1
if %tries% lss 60 goto wait
echo The server did not answer within 2 minutes.
echo Open the minimised "Sentinel Server" window to see the error.
pause
exit /b 1

:open
start "" "%URL%"
exit /b 0

:check
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/api/health'; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
exit /b %errorlevel%
