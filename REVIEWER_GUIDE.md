# Reviewer Guide

**Project 3444** · Students: Malak Abu Shkara, Maisam Atamleh · Supervisor: Prof. Dan Feldman · December 2026

## Running it on your PC
1. [INSTALL.md](INSTALL.md), **part A** (ready to run, no Visual Studio): download the repository and the zip from
   **Releases**, and unzip the zip into the repository folder. Then: Visual C++ Redistributable, Python and
   `pip install -r requirements.txt`, scrcpy 4.1, OBS (import our scene), the phone.
2. `0_check_setup.bat` — checks everything and says exactly what is missing.
3. [FLYING.md](FLYING.md): `1_start_phone_mirror` → OBS Virtual Camera → `2_start_slam` → `3_start_door_watch` → `4_mission1`.
   They all run **at the same time**, each in its own window (plus OBS), and stay open during the flight.

**Without flying:** `4_mission1.bat --dry-run` runs all the decisions without sending any command to the drone.

**Other equipment:** calibrate another phone with `setup\calibrate_sticks.py`; for a different OBS layout see
[NEW_ROOM.md](NEW_ROOM.md).

## What to read
| File | What is in it |
|---|---|
| `ORB_SLAM3/src/ORBextractor.cc` | Weak Texture, and the line crossings (LSD, crossings inside and outside the picture, descriptor from the two lines) |
| `ORB_SLAM3/src/ORBmatcher.cc` | Line Map: direct crossing-to-crossing matching with the epipolar check; crossings and ORB points kept apart during tracking |
| `ORB_SLAM3/src/LocalMapping.cc` | Counter of the map points made from crossings |
| `ORB_SLAM3/src/Frame.cc`, `include/Frame.h` | Widened search area for crossings outside the picture |
| `ORB_SLAM3/Examples/Monocular/mono_realtime_localization.cc` | The program: live SLAM from OBS, crop and mask, YOLOv8 in the background, files for the missions (`nav_status.txt`, `map_snapshot.txt`) |
| `python/autopilot_circle.py` | The circle in the room, with the safety rules |
| `python/find_doorway_approach.py` | Mission 1 |
| `python/mission2_route_search.py` | Mission 2 |
| `python/drone_control.py` | Drone control: touches on the virtual joysticks through ADB |

## Results
The original ORB-SLAM3 lost tracking at the white wall and never recovered (60.6% of the time tracked). The final
code: 100% tracking, no losses, in two different rooms. Line Map: 2.6× more map points from crossings and 1.8×
more tracked crossings. Graphs in `docs/graphs`, flight logs in `results/`.

## Known limitations
Direct sunlight on a white wall makes tracking harder. The joystick positions, crop and mask are set for our
equipment (tools are included to redo them). Details: [README.md](README.md#known-limitations).
