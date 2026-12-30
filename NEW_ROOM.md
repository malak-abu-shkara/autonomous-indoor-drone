# Another phone, another PC, another room

What works anywhere as it is, and what to adjust for other equipment or another room.

The `python` commands below run in a terminal in the project folder, after `.venv\Scripts\activate` (the project's
Python, made by `SETUP_WINDOWS.cmd`).

## What is general (no changes needed)
- **The SLAM improvements** (Weak Texture, line crossings, Line Map).
- **The map is built during the flight.** The code does not know the apartment in advance: no walls, no door positions.
- **Finding the door:** by the camera (YOLO detects an *open door*), not from a known position.
- **The search:** you type which object to search for (the 80 COCO classes, e.g. teddy bear, chair, tv).
- **Paths:** there is no fixed path in the code; everything is found relative to the project folder.

## 1. Another phone: the joysticks
The drone is flown by touching fixed places on the screen. Default: Samsung Galaxy S21 (screen 2400x1080).
- **Same screen size:** nothing to do.
- **Another screen size:** `drone_control.py` scales the touch points to the new screen by itself and prints
  `[sticks] ... stick points scaled`. For exact points, calibrate once:
  1. On the phone: **Developer options → Pointer location = ON**.
  2. In DJI Fly: the flight screen in manual control, phone in landscape.
  3. `python setup\calibrate_sticks.py`, and type X and Y of each joystick's centre and of its top end.
  4. It is saved to `config\phone_sticks.json`, and the code uses it from then on.
  5. Test with `python python\drone_control.py`, with the drone hovering and a thumb near LAND.

## 2. A different OBS picture: crop, mask and calibration
The picture SLAM gets is the phone screen, including the DJI Fly overlay. `video_roi.txt` (crop) and `ui_mask.png`
(mask) fit only if OBS shows the phone **exactly like ours**: the scene in `config\obs\Drone_SLAM_scene.json`, canvas
1280x720, Stretch to bounds, and the scrcpy window of an S21.
With another phone or picture, run the tools again (SLAM closed, in the Release folder):
```
cd ORB_SLAM3\build_vs2022\Release
python ..\..\..\setup\make_ui_mask.py --camera 2 --auto-fly     (1) crop + mask      (11.5%)
python ..\..\..\setup\fill_mask_holes.py                        (2) fill buttons     (14.3%)
python ..\..\..\setup\add_rings_to_mask.py                      (3) rings and bars   (26%)
python ..\..\..\setup\calibrate_pipeline.py --camera 2 --yaml neo_cropped.yaml   (4) calibration
```
- (1) turns the drone to different views and takes snapshots; pixels that do not change in any view are the overlay.
- (2) fills round buttons — in front of a plain wall SLAM "locked" onto them.
- (3) adds the shapes in `ui_mask_extra.png` (for another phone, draw this file again from `ui_mask_check.png`).
- (4) chessboard calibration (9x6 inner corners) through the whole chain. Ours: 25 views, 1.73 px error.

Each tool keeps a backup of the previous mask. Pictures of the mask at each step: `docs\mask_pictures`.
Once it works, copy the new files into `config\release_files` too.

## 3. Another room: numbers worth checking
| Where | What | Our value |
|---|---|---|
| `python\autopilot_circle.py` | `NEAR_TIGHTEN`: when to avoid an obstacle (the console prints `near=` every step) | 650 |
| `python\autopilot_circle.py` | `FWD_TIME`, `YAW_TIME`: size of the circle (small room: more YAW) | 0.28, 0.24 |
| `python\autopilot_circle.py` | `CLIMB_STEPS`: climb pushes at the start | 11 |
| `python\find_doorway_approach.py` | `BED_CLOSE_W`: when the bed counts as close | 0.70 |
| `ORB_SLAM3\build_vs2022\Release\neo_calibrated.yaml` | number of ORB features | 1800 |

**Light** matters most: steady light, no direct sun on a white wall.

**Mission 2:** the order of its stages (corridor → open space → scan) fits an apartment with this layout. It finds the
open space from what YOLO sees, not from fixed positions, but in an apartment with a different layout the order of the
stages may need changing.
