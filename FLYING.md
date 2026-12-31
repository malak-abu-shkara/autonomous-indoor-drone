# How to fly

Before the first flight: [INSTALL.md](INSTALL.md) done, and `0_check_setup.bat` shows no FAIL.

## Our setup (check before every flight)
- **Phone:** landscape, **USB port (cable) on the left**, scrcpy **4.1**. Turned the other way, the mask does not
  cover the DJI Fly buttons.
- **DJI Fly:** on the **manual control** screen (joysticks showing) for the whole flight. The drone has no SDK; the
  code flies it by touching these joysticks.
- **Safety:** thumb near LAND, full battery, 3–4 m free around the start, steady light. **Ctrl+C** in the mission
  window stops the commands (the drone hovers).

<p><img src="docs/images/phone_usb_left.jpg" alt="Phone in landscape with the USB cable on the left" width="460"><br><em>The phone in landscape, USB cable on the <b>left</b>.</em></p>

<p><img src="docs/images/djifly_manual_joysticks.jpg" alt="DJI Fly on the manual control screen, joysticks showing" width="560"><br><em>DJI Fly on the manual control screen: both joysticks showing.</em></p>

## Start (each file in its own window, all stay open)
1. `1_start_phone_mirror.bat` — the phone screen opens on the PC.
2. OBS → **Start Virtual Camera**.
3. `2_start_slam.bat` — wait for the MOSQUITO window with the camera picture.
   **Check:** no DJI Fly buttons (take-off arrow, white circle) are visible in it. If they are, turn the phone 180°.
4. `3_start_door_watch.bat`.
5. `4_mission1.bat` or `5_mission2.bat` — it asks what to search for (e.g. `teddy bear`), then waits.
6. Take off **by hand**, manual control, wait until SLAM is **tracking** (green points, not `LOST`) → press
   **ENTER in the mission window**.

<p><img src="docs/images/slam_tracking.jpg" alt="SLAM tracking: green points and the live map" width="640"><br><em>Tracking: green points on the picture, map points on the right → ENTER is OK.</em></p>

<p><img src="docs/images/slam_start_not_tracking.jpg" alt="Not tracking yet: no green points, points 0" width="640"><br><em>Not tracking yet (just after take-off): no green points, <code>tracked points 0</code>, an empty map → do not press ENTER; wait until green points and map points appear.</em></p>

## Mission 1 (drone 1) — room 1 → door → room 2
- **Start:** room 1, an open spot, the door open.
- **The circle turns RIGHT (clockwise).** Start with open space on the drone's **right side** (no wall or furniture close on the right).
- Climb → circle (Ctrl+C once = end the circle early) → finds the door with the camera → flies through →
  room 2: flies toward the bed, climbs a little, looks left and right → hover, message for drone 2.
- **Height:** when the room-1 circle ends (the drone hovers), the mission window asks for the height **H** that
  DJI Fly shows on the phone screen. Type it and press ENTER (it gives the map in metres).

## Mission 2 (drone 2) — corridor → living room
- **Start:** in the corridor, facing along it, hovering low.
- **Climb:** it first climbs to head height by itself. Before and after the climb, the mission window asks for the
  height **H** shown in DJI Fly: type it (ENTER = skip).
- **Leaving the corridor:** it turns toward the **furniture** it sees (TV, sofa, chair, table) and follows it in.
  A closed door is never the way.
- **In the living room:** it looks around (confirms the living room, finds the near sofa) and flies to the sofa.
- **The scan (from the sofa):** first ~80° to the **LEFT**, then a full circle to the **RIGHT**. The circle is
  flown around that spot, so the area around the sofa must be free of obstacles at drone height.

## At the end
Land, then Ctrl+C in the SLAM window: it saves the map, path and objects (PLY files) and the flight log in
`ORB_SLAM3\build_vs2022\Release`.

## Without flying
- `4_mission1.bat --dry-run` / `5_mission2.bat --dry-run` — the whole mission, no commands sent to the drone.
- `python python\drone_control.py` → `test` — touches each joystick once (check the touches land on the joysticks).

`python` commands: in a terminal in the project folder, first run `.venv\Scripts\activate` (the project's Python).

## If something is wrong
| What you see | Fix |
|---|---|
| DJI Fly buttons in the MOSQUITO window | turn the phone 180°; scrcpy must be 4.1 |
| SLAM window: `video_roi.txt does not fit` / `Mask DISABLED` | the OBS picture differs from ours → [NEW_ROOM.md](NEW_ROOM.md), part 2 |
| The mission only HOVERs, "SLAM not tracking" | SLAM and the mission must run from the **same** project folder |
| Many `SLOW FRAME` lines (most frames 300 ms and more) | the PC is too slow: plug the laptop in, power mode **Best performance**, close programs you do not need; if still slow, use a faster PC |
