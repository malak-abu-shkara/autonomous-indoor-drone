# Reviewer Guide

**Project 3444** · Students: Malak Abu Shkara, Maisam Atamleh · Supervisor: Prof. Dan Feldman · December 2026

The short version of the project: how to run it, and which code to read.
What the project does: [README.md](README.md).

## Run it on your PC
1. **Install** with [INSTALL.md](INSTALL.md), part A: Python 3.12, then `SETUP_WINDOWS.cmd` (no Visual Studio).
2. **Check** with `0_check_setup.bat`: it says exactly what is missing.
3. **Fly** with [FLYING.md](FLYING.md): `1_start_phone_mirror` → OBS Virtual Camera → `2_start_slam` →
   `3_start_door_watch` → `4_mission1`. Each runs in its own window, all at the same time.

**Without flying:** `4_mission1.bat --dry-run` runs the whole mission without sending any command to the drone.

## What to read in the code

### 1. Our changes to ORB-SLAM3 (folder `ORB_SLAM3/src/`)

| File | What is in it |
|---|---|
| `ORBextractor.cc` | **Weak Texture:** picture cells with no corner (e.g. a white wall) are searched again with lower FAST thresholds (3, then 2).<br>**Line crossings:** straight lines are found with LSD at half resolution; a keypoint is added where two lines cross, inside the picture and just outside it, with a descriptor built from the two lines. |
| `ORBmatcher.cc` | **Line Map:** line crossings are matched directly between two keyframes (without the ORB vocabulary), checked with the epipolar line, and become new map points. During tracking, crossings and ORB points are matched separately. |
| `LocalMapping.cc` | Counts the map points made from line crossings (written to the flight log). |
| `Frame.cc` (+ `include/Frame.h`) | A wider search area for crossings just outside the picture border. |

### 2. Our live program (folder `ORB_SLAM3/Examples/Monocular/`)

| File | What is in it |
|---|---|
| `mono_realtime_localization.cc` | Reads the OBS Virtual Camera, crops the phone picture, paints out the DJI Fly overlay with the mask, runs ORB-SLAM3 and YOLOv8, shows the camera and the map, and writes the files the missions read (`nav_status.txt`: tracking, position, how close things are). |

### 3. The missions (folder `python/`)

| File | What is in it |
|---|---|
| `autopilot_circle.py` | The circle that maps the room. Safety: hovers when SLAM is not tracking, turns back to relocalise, turns away from something close ahead. |
| `find_doorway_approach.py` | Mission 1: circle in room 1 → open door (YOLO) → through the door → room 2 → search → message for drone 2. |
| `mission2_route_search.py` | Mission 2: out of the corridor toward the furniture → living room → scan → search. |
| `drone_control.py` | Flies the drone: each command (forward, turn, up …) is a touch on the DJI Fly joysticks, sent with ADB. |

## Results
- **Graphs:** [docs/graphs](docs/graphs) (original ORB-SLAM3 vs. our code).
- **Videos and maps:** the videos of the missions and the maps of the apartment will be added to [results](results).
