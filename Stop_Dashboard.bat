@echo off
title Stop Sentinel Dashboard
taskkill /FI "WINDOWTITLE eq Sentinel Server*" /T /F >nul 2>&1
if %errorlevel%==0 (echo Sentinel server stopped.) else (echo Sentinel server was not running.)
timeout /t 3 >nul
