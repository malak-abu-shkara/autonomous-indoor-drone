@echo off
REM ==== 0_check_setup.bat : checks that this computer has everything (run it first) ====
cd /d "%~dp0"
REM the project's own Python (made by SETUP_WINDOWS.cmd); without it, the Python on PATH
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" tools\check_setup.py
echo.
pause
