# Installing on a new PC (Windows 10/11, 64-bit)

Two ways:
- **Part A — ready to run (recommended).** No Visual Studio, no building. About 20 minutes.
- **Part B — build from source.** Only for those who want to change the ORB-SLAM3 C++ code.

At the end of either way, run `0_check_setup.bat`: it checks everything and says what is missing.

---

## Part A — ready to run

### 1. Download the project
We use `C:\Drone_SLAM` in all the commands below. Any other folder works too, as long as its full path has
**no spaces and no non-English characters** (so avoid `Desktop` or `Downloads` if your Windows user name has them).

1. On GitHub: **Code → Download ZIP** and unzip it.
   - Windows unzips it into a **double folder**: `autonomous-indoor-drone-main\autonomous-indoor-drone-main\`.
     Take the **inner** folder, move it to `C:\` and rename it to `Drone_SLAM`.
   - Check: `C:\Drone_SLAM\README.md` and `C:\Drone_SLAM\0_check_setup.bat` must exist (not one folder deeper).
   - Or, with git: `git clone https://github.com/malak-abu-shkara/autonomous-indoor-drone C:\Drone_SLAM`
2. On GitHub, on the right: **Releases →** download `Drone_SLAM_Windows_ready.zip`
   (direct link: https://github.com/malak-abu-shkara/autonomous-indoor-drone/releases/download/v1.0/Drone_SLAM_Windows_ready.zip).
3. Unzip it **into the same project folder** (the one that has `README.md` and `0_check_setup.bat`; here `C:\Drone_SLAM`).
   Both zips must end up in **one** folder: right-click the zip → **Extract All…** → change the path to exactly
   `C:\Drone_SLAM` (Windows suggests `...\Drone_SLAM_Windows_ready`; delete that part) → **Extract**.
   The zip already contains the `ORB_SLAM3\build_vs2022\Release\` folders, so they merge into the project.
   Afterwards this file must exist:
   `C:\Drone_SLAM\ORB_SLAM3\build_vs2022\Release\mono_realtime_localization.exe`, with the DLLs next to it.

The OpenCV, Pangolin, GLEW, Boost and OpenSSL DLLs are next to the exe, so **the libraries do not need to be
installed and PATH does not need to be changed**.

### 2. Microsoft Visual C++ Redistributable
Install (free, one minute): https://aka.ms/vs/17/release/vc_redist.x64.exe

### 3. Python
1. Install **Python 3.12 (64-bit)**: https://www.python.org/downloads/release/python-31210/ → **Windows installer (64-bit)**.
   In the first window tick **"Add python.exe to PATH"**, then **Install Now**. Open a **new** terminal afterwards.
2. In PowerShell, in the project folder:
   ```
   cd C:\Drone_SLAM
   python -m pip install -r requirements.txt
   ```
   (installs numpy, opencv-python, matplotlib, ultralytics and torch; takes a few minutes)
3. The first time `3_start_door_watch.bat` runs, ultralytics downloads the YOLOE model (internet needed once).


### 4. scrcpy (phone screen on the PC) and ADB
1. Download **exactly version 4.1**: https://github.com/Genymobile/scrcpy/releases/download/v4.1/scrcpy-win64-v4.1.zip
   (not the newest one: other versions place the phone picture differently, and then the mask does not fit).
2. Unzip it into `C:\Drone_SLAM\tools\`, so that `C:\Drone_SLAM\tools\scrcpy-win64-v4.1\scrcpy.exe` exists.
   Keep only this one scrcpy folder in `tools`. It contains `adb.exe` too; the code finds it by itself, no PATH needed.

### 5. OBS Studio
1. Install from https://obsproject.com
2. **Settings → Video:** Base (Canvas) **1280x720**, Output **1280x720**, FPS **30**.
3. **Scene Collection → Import →** choose `config\obs\Drone_SLAM_scene.json` → **Import**, then select **Drone_SLAM** in the Scene Collection menu.
   The scene has one source, `drone`: a **Window Capture** of the scrcpy window, **Stretch to bounds 1280x720**.
4. If the window is not found (another phone): double-click `drone` → **Window** → choose the scrcpy window.
5. Under the preview, set the zoom menu to **Scale to Window**, so you see the whole phone picture.
   (This changes only what you see in OBS, not the picture sent to SLAM.)
6. **Start Virtual Camera** (bottom right).

### 6. The phone (once)
1. **Developer options** (tap Build number 7 times) → **USB debugging = ON**.
2. Connect it to the PC with a cable and accept "Allow USB debugging" with **Always**.
3. Turn **Do Not Disturb ON** while flying: a pop-up notification can "touch" the screen instead of the code.

### 7. Check
```
0_check_setup.bat
```
All lines should be `OK`. The camera line shows which number (index) is the OBS Virtual Camera.
Write that number in `config\camera_index.txt` (ours: `2`).

Continue with [FLYING.md](FLYING.md).

### Computer speed
The program in the Release is the same on every PC; how fast it runs depends on the PC it **runs** on
(processor, power mode, other programs). SLAM prints `SLOW FRAME: ... ms` whenever more than 150 ms pass
between two frames. A few of these are normal; if most frames are slow (e.g. 300 ms and more), SLAM loses
tracking more easily while the drone moves. Then:
- plug the laptop in and set the Windows power mode to **Best performance**;
- close programs you do not need (browsers, IDEs, Android Studio);
- if it is still slow, fly with a faster PC.

Tested on: Dell 14 Plus, Intel Core Ultra 9 288V, 32 GB RAM, Windows 11 64-bit (the laptop of all our flights).

---

## Part B — build from source (to change ORB-SLAM3)

The versions we built and tested with:

| Component | Version | Where from |
|---|---|---|
| Visual Studio 2022 Community | "Desktop development with C++" | https://visualstudio.microsoft.com |
| CMake | 4.x (we used 4.3) | https://cmake.org/download |
| OpenCV | **4.13** (with dnn), the ready Windows package | https://opencv.org/releases → `opencv-4.13.0-windows.exe` |
| Eigen | 3.4.0 | https://eigen.tuxfamily.org |
| GLEW | 2.1.0 (binaries) | https://glew.sourceforge.net |
| Pangolin | master (built from source) | https://github.com/stevenlovegrove/Pangolin |
| Boost (serialization) + OpenSSL | through vcpkg | https://github.com/microsoft/vcpkg |

### B1. Libraries
All commands in part B run in **"x64 Native Tools Command Prompt for VS 2022"** (from the Start menu; it is a cmd
window, so `^` continues a line).

1. **vcpkg** (for Boost and OpenSSL):
   ```
   git clone https://github.com/microsoft/vcpkg C:\vcpkg
   C:\vcpkg\bootstrap-vcpkg.bat
   C:\vcpkg\vcpkg install boost-serialization openssl --triplet x64-windows
   ```
2. **OpenCV 4.13:** run `opencv-4.13.0-windows.exe` and extract to `C:\opencv`. (The folder needed later: `C:\opencv\build`)
3. **Eigen 3.4.0:** extract to `C:\eigen\eigen-3.4.0`, then:
   ```
   cd C:\eigen\eigen-3.4.0
   cmake -B build
   ```
   (only creates the CMake package files, no compiling)
4. **GLEW 2.1.0:** extract the binaries to `C:\glew\glew-2.1.0`.
5. **Pangolin:**
   ```
   git clone --recursive https://github.com/stevenlovegrove/Pangolin C:\Pangolin
   cd C:\Pangolin
   cmake -B build_release -G "Visual Studio 17 2022" -A x64 -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF ^
         -DBUILD_PANGOLIN_FFMPEG=OFF -DEigen3_DIR=C:\eigen\eigen-3.4.0\build ^
         -DGLEW_INCLUDE_DIR=C:\glew\glew-2.1.0\include -DGLEW_LIBRARY=C:\glew\glew-2.1.0\lib\Release\x64\glew32.lib
   cmake --build build_release --config Release
   ```
   **Important: Release, not Debug.** DLLs built in Debug need Visual Studio's debug runtime and will not run on a PC
   without Visual Studio (`0_check_setup.bat` detects this and reports FAIL).

### B2. Build ORB-SLAM3 and our program
In the project folder:
```
cd C:\Drone_SLAM\ORB_SLAM3
cmake -B build_vs2022 -G "Visual Studio 17 2022" -A x64 ^
      -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake ^
      -DOpenCV_DIR=C:\opencv\build ^
      -DEigen3_DIR=C:\eigen\eigen-3.4.0\build ^
      -DPangolin_DIR=C:\Pangolin\build_release
cmake --build build_vs2022 --config Release --target mono_realtime_localization
```
Result: `ORB_SLAM3\build_vs2022\Release\mono_realtime_localization.exe` (a full build takes 20–40 minutes).
There is no fixed path in the code: all library paths are given only in the cmake command above.

### B3. Put the DLLs next to the exe
```
powershell -ExecutionPolicy Bypass -File ..\tools\copy_dlls.ps1 -OpenCV C:\opencv\build -Pangolin C:\Pangolin\build_release -Glew C:\glew\glew-2.1.0 -Vcpkg C:\vcpkg
```
Then continue from part A, step 2 (Visual C++, Python, scrcpy, OBS, phone, check).

### Common problems
| Message | Fix |
|---|---|
| `...dll was not found` when the exe starts | Copy the DLL named in the message into the Release folder (B3) |
| `VCRUNTIME140D.dll` / `MSVCP140D.dll` was not found | A library was built in Debug: rebuild it with `--config Release` |
| `Could not find a package configuration file provided by "Pangolin"` | Check `-DPangolin_DIR` (the folder that contains `PangolinConfig.cmake`) |
| `OpenCV > 4.4 not found` | `-DOpenCV_DIR` must point to `...\opencv\build` |
| `Cannot open camera index 2` | `0_check_setup.bat` shows the right OBS Virtual Camera number; write it in `config\camera_index.txt` |
| `No ADB device` | Cable, USB debugging, and "Allow USB debugging" accepted on the phone |
