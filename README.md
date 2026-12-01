# Autonomous Indoor Drone Navigation (ORB-SLAM3 + YOLO, DJI Neo)

> **🚧 Work in progress.** This is the current working version of an ongoing project. The code runs and flies, and it is still being improved. The repository will be updated when the project is finished.

A small consumer drone (**DJI Neo**) that maps a room and finds its own way out through an open doorway, with **no GPS and no extra sensors**. It uses only the drone's single camera.
A Windows PC receives the live video, runs **monocular SLAM** (ORB-SLAM3) and **object detection** (YOLOv8 / YOLOE), decides where to fly, and sends the commands back to the drone.

## How it works

```
 DJI Neo ──video──► phone (DJI Fly) ──screen mirror──► OBS Virtual Camera ──► PC
                                                                            │
     ┌──────────────────────────────────────────────────────────────────────┘
     ▼
 mono_realtime_localization (C++)            door_watch.py (Python)
  • crops the video, paints out the phone UI   • YOLOE: open doorway / hallway / door
  • ORB-SLAM3 tracking + map                   • YOLOv8: furniture and objects
  • YOLOv8 in a background thread              • writes door_status.txt
  • obstacle check from the map points
  • writes nav_status.txt, map_snapshot.txt
     │                                              │
     └──────────────► navigation "brain" (Python) ◄─┘
                       autopilot_circle → find_doorway_approach → mission2_route
                                   │
                                   ▼
                     drone_control.py: ADB touch injection
                     on the phone's virtual joysticks ──► DJI Neo
```

The C++ program and the Python scripts talk through small text files that are replaced **atomically** (write to a temp file, then rename), so a reader never sees a half-written file.

## Main components

| File | Language | Role |
|---|---|---|
| `slam/mono_realtime_localization.cc` | C++ | Real-time ORB-SLAM3 monocular tracking on the live video. Removes the phone's on-screen controls with a mask and inpainting, runs YOLOv8 (OpenCV DNN, ONNX) on its own thread so tracking never waits, detects obstacles from the 3-D map points (left / centre / right), exports map snapshots with keyframe→point rays, and shows a live split-screen view (camera + top-down map). |
| `config/neo_calibrated.yaml` | YAML | Camera calibration measured through the full video pipeline, plus ORB extractor settings. |
| `python/drone_control.py` | Python | Flies the drone by injecting swipes on the DJI Fly virtual joysticks over ADB. Works as a library and as an interactive tool. |
| `python/autopilot_circle.py` | Python | Step 1: climbs and flies a circle so SLAM maps the whole room. Hovers when tracking is lost, avoids close obstacles, and measures the map's real scale from the climb ("climb ruler"). |
| `python/room_map.py` | Python | Turns a map snapshot into a level, metric, top-down map and an occupancy grid. |
| `python/opening_detector.py` | Python | Finds open doorways in the map with "exit rays": camera rays that leave the room through the same place. Tells doors from windows by where the rays pass (down to the floor or only high). Checks map health first (scale drift, corrupted map). |
| `python/door_watch.py` | Python | Runs YOLOE (open-vocabulary) and YOLOv8 on the live frames at low priority, so SLAM always gets the CPU first. Writes door direction and object boxes for the brain. |
| `python/find_doorway_approach.py` | Python | Main mission: scan the room, turn to the open door, approach it with the camera, fly through it and continue into the next room. |
| `python/mission2_route.py` | Python | Second mission: from the corridor into the living room by following furniture (TV, sofa, table), then a scan circle. |
| `python/make_ui_mask.py` | Python | Finds which pixels are the phone's on-screen controls (they stay the same while the room changes between views) and where the real video is. Can turn the drone by itself to collect the views. Outputs the crop and the mask the SLAM program uses. |
| `python/calibrate_pipeline.py` | Python | Camera calibration with a chessboard **through the full video pipeline** (drone → phone → OBS → crop), solving fx and fy separately because OBS stretches the picture. |
| `python/det_test.py` | Python | Acceptance test for detection precision (goal ≥ 85%): runs YOLOv8 and YOLOE on saved flight frames, a fast review tool to mark each box correct/wrong, and the rules that merge both detectors' results. |
| `python/csv_to_ply.py` | Python | Converts the flight path and located objects into PLY point clouds for CloudCompare. |
| `python/widen_mask.py` | Python | Utility: widens the phone-UI mask by a few pixels. |

## Engineering highlights
- **ORB-SLAM3 ported to Windows** (Visual Studio 2022 build) to run on the team's laptop.
- **Real-time design:** heavy work (YOLO, JPEG encoding, map snapshot writing) runs on background threads; the tracking loop never blocks.
- **Monocular scale problem** handled with a "climb ruler": the height change reported by the drone vs. the same climb seen by SLAM.
- **Every safety rule comes from a real flight:** hover when SLAM is lost or frozen, never fly forward blind, avoid close obstacles, give up and hover after too many tries.
- **Measured, not guessed:** camera calibrated through the real pipeline, and acceptance tests for detection precision and obstacle-response time logged during real flights.

## Running (current setup)
The paths in the code are set for the development laptop (`C:\Users\User\ORB_SLAM3\...`). Adjust them for another machine.

0. One-time setup (with the drone hovering): `python make_ui_mask.py --camera 2 --auto-fly`, then `python calibrate_pipeline.py --camera 2 --yaml neo_cropped.yaml`.
1. Build ORB-SLAM3 for Windows and add `slam/mono_realtime_localization.cc` as an example program.
2. Start the drone, mirror the phone screen into OBS and turn on the OBS Virtual Camera.
3. Run the SLAM program: `mono_realtime_localization.exe ORBvoc.txt neo_calibrated.yaml <cameraIndex>`
4. In a second window: `python door_watch.py`
5. Take off by hand, then run the mission: `python find_doorway_approach.py --height 1.0` (or `--dry-run` to only print decisions).

Python packages: see `requirements.txt`.

## Status and next steps
- ✅ Room mapping by a circle flight, obstacle detection, door detection, autonomous approach to the door
- ✅ Corridor → living room route following furniture
- 🔄 In progress: more reliable passing through doors, searching for an object by name, cleanup of the code

## Team
Malak Abu Shkara and Maisam Atamleh. Supervisor: Prof. Dan Feldman.

**Tools:** C++, Python, ORB-SLAM3, OpenCV, YOLOv8 / YOLOE (Ultralytics), NumPy, Visual Studio 2022, ADB, OBS

## License note
The C++ program builds on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), which is licensed under GPLv3.
