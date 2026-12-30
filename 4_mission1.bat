@echo off
REM ==== 4_mission1.bat : MISSION 1 - room scan, door, room 2, search (window 3 of 3) ====
REM Windows 1 and 2 must already run. Options can be added, e.g.  4_mission1.bat --dry-run
cd /d "%~dp0python"
REM the project's own Python (made by SETUP_WINDOWS.cmd); without it, the Python on PATH
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" find_doorway_approach.py %*
echo.
pause
