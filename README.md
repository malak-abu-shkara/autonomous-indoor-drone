# Final Project 3444 — Autonomous Indoor Drone: DJI Neo + ORB-SLAM3 + YOLO

> **Short guide for reviewers and the supervisor:** [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md) · Install on a new PC: [INSTALL.md](INSTALL.md) · Flying: [FLYING.md](FLYING.md)

**Students:** Malak Abu Shkara ([@malak-abu-shkara](https://github.com/malak-abu-shkara)), Maisam Atamleh ([@MaisamAtamleh](https://github.com/MaisamAtamleh)) · **Supervisor:** Prof. Dan Feldman · Tel Aviv University

Autonomous navigation of a **DJI Neo** drone inside an **unknown apartment**, **with no SDK and no computer on the drone**.
The video goes from the drone to the phone (DJI Fly), from the phone to the PC (scrcpy → OBS Virtual Camera).
The PC runs an **improved monocular ORB-SLAM3** and **YOLO**, and flies the drone by touching the DJI Fly virtual
joysticks on the phone through **ADB**.

## Missions

| | What the drone does |
|---|---|
| **Mission 1** (drone 1) | Climbs, flies a full circle in room 1 to map it, finds the open door with the camera, flies through it to the corridor and room 2, scans room 2, searches for an object we choose (e.g. *teddy bear*) and leaves a message for drone 2 |
| **Mission 2** (drone 2) | Leaves the corridor toward the open space (living room), scans it in a circle and searches for the object |

The map is **built during the flight**: the code does not know the rooms in advance. What depends on the
equipment (phone, OBS) is kept in configuration files — see [NEW_ROOM.md](NEW_ROOM.md).

## Our improvements to ORB-SLAM3 and the results

| Improvement | What it does | Measured result |
|---|---|---|
| **Weak Texture** | In picture cells with no corner at all (a white wall), FAST corners are searched again with lower thresholds (3, then 2) | Tracking during the circle in the room with the white wall: **61% → 100%**, 0 losses |
| **Line crossings** | A keypoint at every crossing of two straight lines (LSD), inside and just outside the picture, with a descriptor built from the two lines | Points on plain doors and walls |
| **Line Map** | Line crossings are matched directly between keyframes (without the ORB vocabulary), with an epipolar check | **2.6×** more map points from crossings, **1.8×** more tracked crossings |
| Video processing | Crop of the phone screen, a mask that paints out the DJI Fly overlay, calibration through the whole video path | SLAM does not lock onto the joysticks |

| Flight (file in `results/`) | Version | Tracking after start | Losses |
|---|---|---|---|
| `..._20261223_210052_OFF` | original ORB-SLAM3 | 60.6% | 1 (at the white wall, never recovered) |
| `..._20261223_212438_OFF` | + Weak Texture | 100% | 0 |
| `..._20261223_214244_ON` | + line crossings + Line Map | 100% | 0 |
| `..._20261224_093130_ON` | **final code** | 100% | 0 |
| `..._20261224_112357_ON` | **final code, second room** | 100% | 0 |

Graphs: [docs/graphs](docs/graphs). Every number above is computed from the CSV logs in [results](results)
(how: [results/README.md](results/README.md)).

## Repository layout

```
README.md  REVIEWER_GUIDE.md  INSTALL.md  FLYING.md  NEW_ROOM.md
0_check_setup.bat         checks that the PC is ready (Python, DLLs, ADB, camera)
1_start_phone_mirror.bat  phone screen on the PC (scrcpy)   (window 1)
2_start_slam.bat          SLAM                             (window 2)
3_start_door_watch.bat    YOLO door watcher                (window 3)
4_mission1.bat / 5_mission2.bat   the missions             (window 4)
requirements.txt          Python packages

ORB_SLAM3/          ORB-SLAM3 with our changes + Windows build fixes (source, no build output)
  src/ include/     the files we changed: ORBextractor, ORBmatcher, LocalMapping, Frame, MapPoint
  Examples/Monocular/mono_realtime_localization.cc   our program (live SLAM + YOLO + files for the missions)
  models/yolo/      yolov8n.onnx, coco.names
  Vocabulary/       ORBvoc.txt.tar.gz (unpacked automatically on the first run)
python/             missions and drone control
setup/              tools: overlay mask, crop, camera calibration, joystick calibration for a new phone
config/             settings: camera_index.txt, run-time files for Release (yaml, mask), OBS scene
tools/              check_setup.py, copy_dlls.ps1, summarize_logs.py
results/            the flight logs behind the results
docs/               graphs and pictures of the mask
```

The built program (exe + all DLLs) is **not in the source tree**. It is a zip file in this repository's
**Releases** ([v1.0](https://github.com/malak-abu-shkara/autonomous-indoor-drone/releases/tag/v1.0)) — see [INSTALL.md](INSTALL.md).

## Known limitations

- **Light:** direct sunlight on a white wall makes tracking harder (we saw tracking losses at times of day when the
  sun hit the wall). Use steady light without direct sun, and a full battery.
- **Equipment:** the joystick positions, the crop and the mask are set for a Samsung Galaxy S21 and our OBS scene.
  On other equipment, run the setup tools ([NEW_ROOM.md](NEW_ROOM.md)).
- **Line Map:** our rooms have few line crossings compared with ORB points (about 3 against 150–300 per picture), so
  its effect on overall tracking stability is small. Tracking at the white wall was saved mainly by Weak Texture.
- **Tried and not kept:** a filter for points on the joysticks (overlay filter) and Line Map v2. Neither was stable in
  every flight.

## License and note

ORB-SLAM3 is distributed under GPLv3 (see `ORB_SLAM3/LICENSE`), and so are our changes to it.
We designed, built and tested the system in real flights ourselves. We used an AI assistant (Claude) to help write
and debug parts of the code; every part was tested by us on the drone.
