@echo off
setlocal
title Upload project to GitHub
cd /d "%~dp0"
set "RURL=https://github.com/shubhamskujur-glitch/ai-cctv-fight-risk-detection.git"

where git >nul 2>nul
if errorlevel 1 (
  echo Git is not installed.
  echo Install it from https://git-scm.com/download/win ^(keep the default options^), then run this file again.
  pause
  exit /b 1
)

if not exist ".git" (
  git init -b main
)

rem --- name and e-mail for the commit (asked only once)
git config user.name >nul 2>nul
if errorlevel 1 goto askname
goto havename
:askname
git config user.name "shubhamskujur-glitch"
:havename
git config user.email >nul 2>nul
if errorlevel 1 goto askmail
goto havemail
:askmail
git config user.email "shubhamskujur-glitch@users.noreply.github.com"
:havemail

echo.
echo Preparing files (datasets, videos you analysed and the .env file are skipped)...
git add -A
findstr /R /C:"^SMTP_PASSWORD=..*" /C:"^TELEGRAM_BOT_TOKEN=..*" .env >nul 2>nul
if not errorlevel 1 (
  echo STOP: .env now contains a password or token. It will not be uploaded.
  git rm -q --cached --ignore-unmatch .env
)
git commit -m "AI CCTV anomaly and fight risk detection system" >nul 2>nul
if errorlevel 1 echo No new changes to commit.

rem --- where to upload
git remote get-url origin >nul 2>nul
if errorlevel 1 goto askurl
goto haveurl
:askurl
git remote add origin "%RURL%"
:haveurl

echo.
echo Uploading... a browser window may open to sign in to GitHub.
git branch -M main
git push -u origin main
if errorlevel 1 (
  echo.
  echo Upload failed. Check the address and that you signed in, then run this file again.
  pause
  exit /b 1
)
echo.
echo Done. Your project is on GitHub.
pause
