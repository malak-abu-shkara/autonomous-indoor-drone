# Final Project 3444 — Autonomous Indoor Drone: DJI Neo + ORB-SLAM3 + YOLO

**Students:** Malak Abu Shkara ([@malak-abu-shkara](https://github.com/malak-abu-shkara)), Maisam Atamleh ([@MaisamAtamleh](https://github.com/MaisamAtamleh))
**Supervisor:** Prof. Dan Feldman · Tel Aviv University

A DJI Neo drone flies by itself inside an **unknown apartment**, with **no SDK and no computer on the drone**.
The PC sees through the drone's camera, builds a map with an **improved monocular ORB-SLAM3**, recognises doors and
objects with **YOLO**, and flies the drone by touching the DJI Fly joysticks on the phone.

## Where to start (new to the project)
1. Read this page: what the drone does and how it works.
2. Read [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md): the short overview of the project and the code.
3. Install with [INSTALL.md](INSTALL.md), part A: Python 3.12, then `SETUP_WINDOWS.cmd` installs everything else.
4. Run `0_check_setup.bat`: it checks the PC and says what is missing.
5. Fly with [FLYING.md](FLYING.md).
6. Different phone, PC or room? See [NEW_ROOM.md](NEW_ROOM.md).

## The documents
| File | What it contains |
|---|---|
| [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md) | The short version for reviewers: how to run it and which code files to read |
| [INSTALL.md](INSTALL.md) | Installing on a new PC: ready-to-run (part A) or building from source (part B) |
| [FLYING.md](FLYING.md) | How to fly: our setup, the start order, mission 1 and mission 2, problems and fixes |
| [NEW_ROOM.md](NEW_ROOM.md) | What works anywhere, and what to adjust for another phone, PC or room |

## How it works
1. Drone camera → phone (DJI Fly) → PC (scrcpy → OBS Virtual Camera).
2. The PC crops the phone picture and masks the DJI Fly buttons.
3. ORB-SLAM3 builds the map and tracks the drone's position; YOLO finds doors and objects.
4. The mission code decides the next move and sends it as touches on the phone's joysticks (ADB).

## Missions
- **Mission 1 (drone 1):** climbs, circles room 1 to map it, finds the open door, flies through it to room 2,
  scans room 2, searches for an object we choose (e.g. *teddy bear*), and leaves a message for drone 2.
- **Mission 2 (drone 2):** leaves the corridor toward the living room, scans it, and searches for the object.

The map is built during the flight: the code does not know the rooms in advance.

## Our improvements to ORB-SLAM3
- **Weak Texture:** in picture areas with no corners at all (a white wall), corners are searched again with lower
  thresholds, so tracking does not get lost at plain walls.
- **Line crossings:** extra keypoints where two straight lines cross (door frames, wall edges), inside and just
  outside the picture.
- **Line Map:** line crossings are matched directly between keyframes, which adds more map points from them.
- **Video processing:** crop of the phone screen, a mask over the DJI Fly overlay, and camera calibration through
  the whole video path, so SLAM does not lock onto the on-screen buttons.

## Results
- **Graphs:** [docs/graphs](docs/graphs) (original ORB-SLAM3 vs. our code).
- **Videos and maps:** the videos of the missions and the maps of the apartment will be added to [results](results).

## Repository layout

| Path | What is in it |
|---|---|
| `SETUP_WINDOWS.cmd` | Installs everything the project needs into the project folder (run once) |
| `0_check_setup.bat` | Checks that the PC is ready: Python packages, the program and its DLLs, ADB and the phone, the OBS camera |
| `1_start_phone_mirror.bat` … `5_mission2.bat` | Start the system in order: phone mirror, SLAM, YOLO door watcher, mission 1 or 2 (one window each, see FLYING.md) |
| `ORB_SLAM3/` | ORB-SLAM3 source code with our changes and the Windows build fixes |
| `ORB_SLAM3/Examples/Monocular/mono_realtime_localization.cc` | Our live program: SLAM + YOLO on the drone's video, and the files the missions read |
| `python/` | The missions (circle, mission 1, mission 2), the YOLO door watcher, the search, and the drone control |
| `config/` | Settings: camera number, crop (`video_roi.txt`), mask (`ui_mask.png`), camera calibration (`neo_calibrated.yaml`), OBS scene |
| `setup/` | Tools to make the mask, crop, camera calibration and joystick positions again for other equipment |
| `tools/` | The setup check, and copying the DLLs next to the exe after a build |
| `results/` | The videos of the missions and the maps of the apartment (will be added) |
| `docs/` | Graphs (original ORB-SLAM3 vs. our code) and pictures of the mask |
| `requirements.txt` | The Python package versions (`SETUP_WINDOWS.cmd` installs them into `.venv`) |

The ready-to-run program (exe + DLLs) is in **Releases**
([v1.0](https://github.com/malak-abu-shkara/autonomous-indoor-drone/releases/tag/v1.0)), not in the source;
`SETUP_WINDOWS.cmd` downloads it (see [INSTALL.md](INSTALL.md)).

## Known limitations
- **Light:** direct sunlight on a white wall makes tracking harder. Fly in steady light.
- **Equipment:** the joystick positions, crop and mask are set for a Samsung Galaxy S21 and our OBS scene. For other
  equipment, see [NEW_ROOM.md](NEW_ROOM.md).

## License and note
ORB-SLAM3 is distributed under GPLv3 (see `ORB_SLAM3/LICENSE`), and so are our changes to it.
The idea, the system design, the experiments and all the flight tests are our own work. We used an AI assistant
(Claude) as a programming aid, for example for debugging, the Windows build and the documentation; every change
was checked by us in real flights.
