@echo off
REM ==== 3_start_door_watch.bat : YOLO door/object watcher (window 2 of 3) ====
REM Start it AFTER 2_start_slam.bat shows the camera picture. Keep it running during the mission.
REM The first run downloads the YOLOE model (internet needed once).
cd /d "%~dp0python"
REM the project's own Python (made by SETUP_WINDOWS.cmd); without it, the Python on PATH
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" door_watch.py
echo.
pause
