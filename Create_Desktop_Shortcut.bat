@echo off
title Create Sentinel desktop shortcuts
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$d=[Environment]::GetFolderPath('Desktop'); $w=New-Object -ComObject WScript.Shell;" ^
  "$s=$w.CreateShortcut($d+'\Sentinel Dashboard.lnk'); $s.TargetPath='%~dp0Open_Dashboard.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0sentinel.ico,0'; $s.WindowStyle=7; $s.Description='Start and open the Sentinel CCTV dashboard'; $s.Save();" ^
  "$t=$w.CreateShortcut($d+'\Stop Sentinel.lnk'); $t.TargetPath='%~dp0Stop_Dashboard.bat'; $t.WorkingDirectory='%~dp0'; $t.IconLocation='%~dp0sentinel.ico,0'; $t.WindowStyle=7; $t.Description='Stop the Sentinel server'; $t.Save()"
if %errorlevel%==0 (
  echo Done. "Sentinel Dashboard" and "Stop Sentinel" are now on your Desktop.
) else (
  echo Could not create the shortcuts.
)
pause
