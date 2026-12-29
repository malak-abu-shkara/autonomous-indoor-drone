# How to fly

First: the installation in [INSTALL.md](INSTALL.md), and `0_check_setup.bat` with no FAIL.

## The chain

```
DJI Neo --WiFi--> phone (DJI Fly, joystick screen) --USB--> PC
   PC: scrcpy (phone screen) -> OBS (Window Capture, 1280x720) -> OBS Virtual Camera
       -> mono_realtime_localization.exe (crop + mask -> ORB-SLAM3 + YOLOv8)
            -> nav_status.txt, door_frame.txt, map_snapshot.txt
       -> door_watch.py (YOLOE: open door, objects)
       -> the mission (Python) -> ADB: touches on the joysticks on the phone
```
The drone has no SDK, so DJI Fly must stay on the **manual joystick screen** for the whole flight.

**Hold the phone in landscape with its USB port (the cable) on the left**, with scrcpy 4.1 as in INSTALL.md.
In landscape, Android leaves an empty strip next to the front camera, so turning the phone 180° shifts the
picture and the mask (`ui_mask.png`) no longer covers the DJI Fly buttons. Check after starting SLAM: in the
MOSQUITO window the DJI Fly buttons (take-off arrow, white record circle, camera switch) must not be visible.
If they are, turn the phone 180°.

## Safety
- **Thumb near LAND** in DJI Fly during the whole flight. **Ctrl+C** in the mission window stops the commands; the
  Neo then hovers by itself.
- **Full battery**, and 3–4 m of free space around the start point.
- **Steady light, no direct sun on white walls.**
- The scripts never fly forward while SLAM is lost: they hover until it recovers.

## Every flight (each step in its own window)

Every `.bat` keeps running until you close it, so **each one needs its own window**:
double-click it in File Explorer (it opens its own window), or open a **new** Command Prompt for each one
(`cd C:\Drone_SLAM` and then the file name). Keep all of them open during the flight.

| # | What | How |
|---|---|---|
| 1 | Phone screen | Phone connected by cable, DJI Fly connected to the drone → `1_start_phone_mirror.bat` |
| 2 | OBS | Open OBS. The `drone` source shows the scrcpy window → **Start Virtual Camera** |
| 3 | SLAM | `2_start_slam.bat` |
| 4 | YOLO | `3_start_door_watch.bat`, after the SLAM window shows a picture |
| 5 | Mission | `4_mission1.bat` or `5_mission2.bat` |

**The SLAM window must show:**
```
Video crop from video_roi.txt: x=110 y=3 1018x714
Loaded ui_mask.png: 26% of the video is overlay strokes (inpainted)
[Enhance] CLAHE for SLAM: OFF
[WeakTexture] ON  extra FAST thresholds for empty cells: 3 2
[LineCorners] ON
[LineMap] direct pairing of line crossings for new map points: ON
YOLOv8 loaded successfully.
```
If it says `video_roi.txt does not fit` or `Mask DISABLED`, the OBS picture is different from ours → [NEW_ROOM.md](NEW_ROOM.md), part 2.

## Mission 1 (drone 1)
Start: room 1, an open spot, the door to the corridor open.
**The circle in room 1 turns to the RIGHT (clockwise, seen from above).** Start with free space on the drone's
**right** side: a wall or furniture close on its right is where it will fly into. (The circle in room 2 picks the
more open side by itself.)
1. Windows 1–4 are running.
2. `4_mission1.bat` → it asks what to search for (e.g. `teddy bear`; ENTER = no search).
3. Take off **by hand** in DJI Fly, switch to **manual control** (the joysticks appear), wait until SLAM is
   **tracking** (green points in the MOSQUITO window, not `LOST`), thumb near LAND → ENTER.

What happens: climb → full circle in the room (Ctrl+C once ends the circle early) → find the door with the camera →
approach and fly through the door → room 2: scan and search → hover and leave a message for drone 2 (shown large on
the SLAM window). At the end it asks for the height shown in DJI Fly (H): type it, and the real scale of the map in
metres is computed from it. The search result is saved in `ORB_SLAM3\build_vs2022\Release\search_<word>.png`.

Options: `4_mission1.bat --dry-run` (detects and prints only, never moves), `--no-scan`, `--find chair`.

## Mission 2 (drone 2)
Start: in the corridor after door 2, facing along the corridor.
1. Windows 1–4 are running.
2. `5_mission2.bat` → it asks what to search for (ENTER = what drone 1 searched for).
3. Take off by hand, manual control, hover low in the corridor, SLAM tracking → ENTER.

What happens: it leaves the corridor toward where the camera sees a room (TV, sofa, chair, table); a closed door is
never taken as the way → scans in a big circle (`Release\scan_seen.csv`) → search result → hover.

**Directions in mission 2:** leaving the corridor, the way is chosen by the **furniture** the camera sees (TV,
sofa, chair, table ...): it turns toward it and follows it in. If it saw furniture to the side and then lost it, it
flew past the opening and turns to that side. Only at the closed end door with no furniture seen does it turn to the
side where YOLOE saw an `open doorway`, and if not even that, to the side with fewer SLAM points (no wall close). The scan in the living room is fixed: first about 16 steps to the **LEFT**
(~80°), then a full circle to the **RIGHT** (clockwise, seen from above). Before the scan, make sure there is room
on both sides, mostly on the right.

Options: `--dry-run`, `--scan-only`, `--enter-only`, `--find chair`.

## At the end
Ctrl+C in the SLAM window. It saves the map (`realtime_map_points.ply`), the path and the objects (PLY files for
CloudCompare) and the flight log (`line_corners_log_<date>_ON.csv`). All files are in
`ORB_SLAM3\build_vs2022\Release`.

## Tests without flying
- `python python\drone_control.py`: fly the drone with typed commands (forward, left-rotate, up...) — to test the joysticks.
- `4_mission1.bat --dry-run`: the whole mission without sending any command to the drone.
