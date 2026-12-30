@echo off
REM ==== SETUP_WINDOWS.cmd : installs everything the project needs, in this folder (run once) ====
REM Before: Python 3.12 (64-bit) is installed - see INSTALL.md step 1.
REM It makes / downloads, inside this project folder:
REM   .venv\                               the project's own Python, with the tested package versions
REM   tools\scrcpy-win64-v4.1\             scrcpy 4.1 (phone screen on the PC) + adb
REM   ORB_SLAM3\build_vs2022\Release\      the ready-to-run SLAM program (GitHub Release v1.0)
REM   ORB_SLAM3\Vocabulary\ORBvoc.txt      the ORB vocabulary
REM   python\*.pt, *.ts                    the YOLO models
REM and installs (only if missing, with winget): Visual C++ Redistributable x64, OBS Studio.
REM Running it again is safe: what is already there is kept.
setlocal
cd /d "%~dp0"
title Drone SLAM - Windows setup
set "ROOT=%~dp0"
set "DL=%ROOT%tools\_downloads"
set "SCRCPY_URL=https://github.com/Genymobile/scrcpy/releases/download/v4.1/scrcpy-win64-v4.1.zip"
set "RELEASE_URL=https://github.com/malak-abu-shkara/autonomous-indoor-drone/releases/download/v1.0/Drone_SLAM_Windows_ready.zip"
set "REL=%ROOT%ORB_SLAM3\build_vs2022\Release"

echo.
echo ===== 0. Project folder =====
echo %ROOT%
echo %ROOT%| findstr /c:" " >nul && (
  echo *** The folder path has a SPACE. Move the project to a path without spaces, e.g. C:\Drone_SLAM
  goto :fail
)
if not exist "%ROOT%README.md" (
  echo *** README.md is not here. Run SETUP_WINDOWS.cmd from the project folder itself.
  goto :fail
)
if not exist "%DL%" mkdir "%DL%"

echo.
echo ===== 1. Python 3.12 =====
set "PYBASE="
py -3.12 --version >nul 2>&1 && set "PYBASE=py -3.12"
if not defined PYBASE (
  python --version 2>nul | findstr /c:"Python 3.12" >nul && set "PYBASE=python"
)
if not defined PYBASE (
  echo *** Python 3.12 not found.
  echo     Install Python 3.12 64-bit: https://www.python.org/downloads/release/python-31210/
  echo     ^(Windows installer 64-bit, tick "Add python.exe to PATH"^), then run this again.
  goto :fail
)
%PYBASE% --version

echo.
echo ===== 2. The project's Python environment (.venv) =====
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Creating .venv ...
  %PYBASE% -m venv "%ROOT%.venv" || goto :fail
) else (
  echo .venv already exists - reused.
)
"%PY%" -m pip install --upgrade pip || goto :fail
echo Installing the tested package versions (a few minutes the first time) ...
"%PY%" -m pip install -r "%ROOT%requirements.txt" || goto :fail
"%PY%" -c "import numpy, cv2, matplotlib, torch, ultralytics; print('Python packages OK')" || goto :fail

echo.
echo ===== 3. Visual C++ Redistributable (x64) =====
if exist "%SystemRoot%\System32\vcruntime140_1.dll" if exist "%SystemRoot%\System32\msvcp140.dll" (
  echo already installed.
  goto :vc_done
)
call :winget Microsoft.VCRedist.2015+.x64 "https://aka.ms/vs/17/release/vc_redist.x64.exe"
:vc_done

echo.
echo ===== 4. OBS Studio =====
if exist "%ProgramFiles%\obs-studio\bin\64bit\obs64.exe" (
  echo already installed.
  goto :obs_done
)
call :winget OBSProject.OBSStudio "https://obsproject.com"
:obs_done

echo.
echo ===== 5. scrcpy 4.1 =====
if exist "%ROOT%tools\scrcpy-win64-v4.1\scrcpy.exe" (
  echo already there: tools\scrcpy-win64-v4.1
) else (
  echo Downloading scrcpy 4.1 ...
  curl -L --fail -o "%DL%\scrcpy-win64-v4.1.zip" "%SCRCPY_URL%" || goto :fail
  tar -xf "%DL%\scrcpy-win64-v4.1.zip" -C "%ROOT%tools" || goto :fail
)
for /d %%D in ("%ROOT%tools\scrcpy*") do if /i not "%%~nxD"=="scrcpy-win64-v4.1" (
  echo *** Another scrcpy folder is in tools: %%~nxD - delete it ^(only version 4.1 fits the mask^).
)

echo.
echo ===== 6. The SLAM program (GitHub Release v1.0) =====
if exist "%REL%\mono_realtime_localization.exe" (
  echo already there: ORB_SLAM3\build_vs2022\Release
) else (
  echo Downloading Drone_SLAM_Windows_ready.zip ^(40 MB^) ...
  curl -L --fail -o "%DL%\Drone_SLAM_Windows_ready.zip" "%RELEASE_URL%" || goto :fail
  tar -xf "%DL%\Drone_SLAM_Windows_ready.zip" -C "%ROOT%." || goto :fail
)
if not exist "%REL%\mono_realtime_localization.exe" (
  echo *** mono_realtime_localization.exe is still missing in ORB_SLAM3\build_vs2022\Release
  goto :fail
)
for %%F in (neo_calibrated.yaml ui_mask.png video_roi.txt) do (
  if not exist "%REL%\%%F" copy "%ROOT%config\release_files\%%F" "%REL%\" >nul
)

echo.
echo ===== 7. ORB vocabulary =====
if exist "%ROOT%ORB_SLAM3\Vocabulary\ORBvoc.txt" (
  echo already unpacked.
) else (
  echo Unpacking ORBvoc.txt ^(about 1 minute^) ...
  tar -xzf "%ROOT%ORB_SLAM3\Vocabulary\ORBvoc.txt.tar.gz" -C "%ROOT%ORB_SLAM3\Vocabulary" || goto :fail
)

echo.
echo ===== 8. YOLO models =====
pushd "%ROOT%python"
"%PY%" -c "import door_watch as d; d.load(); d.load_v8(); print('YOLO models OK')" || (popd & goto :fail)
popd

echo.
echo ===== 9. Check =====
"%PY%" "%ROOT%tools\check_setup.py"

echo.
echo ============================================================
echo  Setup finished. Next (once): OBS settings and the phone - INSTALL.md steps 4-5.
echo  Then fly: FLYING.md
echo ============================================================
pause
exit /b 0

REM ---- install one program with winget; if winget is not there, say where to get it ----
:winget
where winget >nul 2>&1 || (
  echo *** winget is not available. Install it by hand: %~2
  echo     then run SETUP_WINDOWS.cmd again.
  exit /b 0
)
winget list -e --id %~1 --accept-source-agreements >nul 2>&1 && (
  echo already installed ^(winget^).
  exit /b 0
)
echo Installing %~1 with winget ^(Windows may ask you to allow it - press Yes^) ...
winget install --id %~1 -e --silent --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
  echo *** winget could not install %~1. Install it by hand: %~2
)
exit /b 0

:fail
echo.
echo ============================================================
echo  SETUP STOPPED - read the *** line above, fix it, and run SETUP_WINDOWS.cmd again.
echo ============================================================
pause
exit /b 1
