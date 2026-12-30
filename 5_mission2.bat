@echo off
REM ==== 5_mission2.bat : MISSION 2 - corridor, living room, scan, search (window 3 of 3) ====
REM Windows 1 and 2 must already run. Options can be added, e.g.  5_mission2.bat --dry-run
cd /d "%~dp0python"
REM the project's own Python (made by SETUP_WINDOWS.cmd); without it, the Python on PATH
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" mission2_route_search.py %*
echo.
pause
