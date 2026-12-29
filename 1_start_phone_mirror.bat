@echo off
REM ==== 1_start_phone_mirror.bat : shows the phone screen on the PC (scrcpy) ====
REM OBS captures this window ("drone" source = Window Capture of scrcpy) and sends it out
REM as the OBS Virtual Camera, which the SLAM program reads. Keep this window open.
setlocal
set "SCR="
for /r "%~dp0tools" %%F in (scrcpy.exe) do if exist "%%F" set "SCR=%%F"
if not defined SCR for /r "C:\scrcpy" %%F in (scrcpy.exe) do if exist "%%F" set "SCR=%%F"
if not defined SCR (
  echo *** scrcpy.exe not found. Download scrcpy 4.1: https://github.com/Genymobile/scrcpy/releases/download/v4.1/scrcpy-win64-v4.1.zip
  echo     and unzip it into the tools folder of this project - see INSTALL.md
  goto :end
)
echo Using %SCR%
"%SCR%" --no-audio --stay-awake
:end
pause
