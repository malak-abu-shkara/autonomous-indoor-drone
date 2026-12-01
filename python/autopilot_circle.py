# ============================================================
# autopilot_circle.py  —  STEP 1: fly one circle so SLAM maps the whole room.
# *** GOOD-MAP SETTINGS: the flight exactly as in the first good flight (drift x1.9) ***
# (Run by find_doorway.py. Can also be run alone.)
#
# MOVEMENT (your original, proven flight):
#   (climb to ~1 m BY HAND first, then start SLAM - see CLIMB_STEPS), then every
#   second: a short FORWARD push + a short TURN right. Many such arcs = a circle. Stops by itself after 1.15 turns
#   (counted as NET turning from SLAM's heading, shown as 'turned x/414 deg').
#
# SAFETY / ROBUSTNESS (each one comes from a real flight):
#   * obstacle close ahead (nearC >= 650) -> back off, turn away, wait until clear
#   * SLAM not started yet                -> slide left/right until the map starts
#   * SLAM lost or frozen (no update 0.6 s) -> HOVER; after a while turn back a bit
#   * SLAM back after a loss/freeze       -> HOVER 2 s to settle before moving
#   * during the climb SLAM freezes       -> wait, settle, then continue the climb
#   * SLAM no longer sees the drone move  -> [FROZEN] stop and hover (FREEZE_CHECK)
#   * SLAM starts a new map               -> restart the turn count
#   Never flies forward while SLAM is blind.
#
# SETUP: take off, MANUAL CONTROL (joysticks visible), hover in an OPEN spot
# (3-4 m free around), thumb near LAND. Ctrl+C stops.
#   DRY_RUN = True  -> prints only.   DRY_RUN = False -> real flight.
# ============================================================
import json, os, time
import numpy as np
import drone_control as dc

STATUS_FILE = r"C:\Users\User\ORB_SLAM3\build_vs2022\Release\nav_status.txt"

# -------- SAFETY SWITCH --------
DRY_RUN = False             # keep True until you're ready to fly

# -------- pacing --------
ACTION_EVERY = 1.0         # seconds between steps

# -------- the circle --------

TURN_DIR  = "right"        # which way the circle goes ("right" or "left")

# HOW each step moves:
#  "crab"    = forward + SIDEWAYS (toward the turn) + turn.  The camera looks ~45 deg away
#              from the direction of travel, so the walls slide SIDEWAYS across the picture:
#              that is what monocular SLAM needs to measure distances (parallax). The
#              direction of travel is still inside the camera view (FOV ~ +-48 deg).
#  "forward" = the old forward + turn (camera looks where it goes: little parallax ahead,
#              the real map's scale drifted x63 and the walls were smeared).
ARC_STYLE = "forward"        # "forward" = your ORIGINAL working flight (forward + turn). "crab" made it fail.
SIDE_TIME = 0.28           # sideways part of a crab step (same as FWD_TIME -> ~45 deg)
FWD_TIME  = 0.28           # a bit less forward -> smaller circle for this narrower room
YAW_TIME  = 0.24           # MORE yaw -> tighter loop that stays in the open middle

# -------- safety: if something gets close ahead, STOP going forward and turn away --------
# 650 is YOUR value, tuned on real flights. (I had lowered it to 60 from an old C++
# comment; with the denser map nearC is above 60 almost always, so the drone was
# avoiding all the time = flying the circle backward/sideways. Restored.)
# The console prints nearC every step — tune from what you see in YOUR room.
NEAR_TIGHTEN = 650   # GOOD-MAP SETTINGS
NEAR_RELEASE = int(NEAR_TIGHTEN * 0.7)   # avoiding ends when nearC stays BELOW this ...
RELEASE_STEPS = 2          # ... for this many steps in a row
AVOID_MIN_STEPS = 3        # once avoiding, do at least this many steps (commit to the turn)
AVOID_MAX_STEPS = 12       # still blocked after this many -> HOVER and hand over to you

# -------- scan length: stop circling after this many full turns (SLAM heading) --------
SCAN_TURNS   = 1.15        # a bit more than one loop, so the start overlaps (loop closure)

# -------- CIRCLE END BY COUNTING (step 21) --------
# SLAM's 'turned x/414' sometimes never reaches 414: in a small room / near obstacles it gets
# stuck on a number (or SLAM does not see the turning at all). But every step that TURNS the
# drone (a circle step or an avoid step) really turns it ~6 deg: in 3 good flights 414 deg took
# 68-70 steps. So the circle ALSO ends after TURN_STEPS_MAX turning steps, or after CIRCLE_MAX_S
# seconds, whichever comes first. SLAM reaching 414 still ends it as before.
TURN_STEPS_MAX = 72        # ~1.2 turns of real turning
CIRCLE_MAX_S   = 150       # safety: never circle longer than this (good flights: ~110-120 s)

# -------- FREEZE CHECK: stop if SLAM stops seeing the drone move --------
# False = keep flying the circle like the old version (no [FROZEN] stop).
# True  = stop and hover when SLAM's map shrinks / SLAM is stuck (safer).
FREEZE_CHECK = False   # GOOD-MAP SETTINGS

# -------- staleness: if the SLAM program stops updating, HOVER --------
STALE_SEC = 1.0   # GOOD-MAP SETTINGS
SETTLE_SEC = 0.0   # GOOD-MAP SETTINGS: no settle pauses

# -------- CLIMB FIRST: rise to head height before circling --------
CLIMB_STEPS = 11   # automatic climb (9 = the setting of the good flights, Oct 2026)
UP_TIME     = 0.30         # how long each climb nudge is (bigger = rises faster)

# -------- CLIMB RULER: the real size of the map --------
# You type the height shown in DJI Fly BEFORE the start (at the ENTER prompt) and AFTER the
# circle (the drone is hovering then anyway) - there is NO extra stop during the flight. SLAM sees the same climb
# in its own units, so  metres per SLAM unit = DJI climb / SLAM climb.  That replaces the
# floor ruler, which took table tops for the floor (a 0.77 m door measured 2.2 m).
ASK_HEIGHTS = True
START_ON_FLOOR = True      # True = the drone starts ON THE FLOOR (DJI H = 0): no question at the start,
                           #        only one question after the circle.  False = asked at the start too.
RULER_FILE  = os.path.join(os.path.dirname(STATUS_FILE), "climb_ruler.json")


_last_seq, _last_seq_t = None, 0.0
LOG_FILE = "circle_log.csv"     # one line per cycle: time, action, tracking, nearC, heading
_log = None

def log(action, st):
    global _log
    try:
        if _log is None:
            _log = open(LOG_FILE, "w", buffering=1)
            _log.write("t,action,tracking,state_ok,nearC,heading,map_id\n")
        if st is None:
            _log.write(f"{time.time():.2f},{action},,0,,,\n")
        else:
            _log.write(f"{time.time():.2f},{action},{st['tracking']},1,{st['nearC']},{st['heading']:.1f},{st['map_id']}\n")
    except OSError:
        pass

def read_status():
    """Latest SLAM status, or None if unreadable or STALE (SLAM frozen/crashed)."""
    global _last_seq, _last_seq_t
    try:
        with open(STATUS_FILE) as f:
            line = f.readline().strip()
    except (FileNotFoundError, PermissionError, OSError):
        return None
    parts = line.split(",")
    if len(parts) < 16:
        return None            # old-format file: the SLAM exe hasn't been rebuilt
    try:
        seq = int(parts[15])
        now = time.time()
        if seq != _last_seq:
            _last_seq, _last_seq_t = seq, now
        elif now - _last_seq_t > STALE_SEC:
            return None        # file not updated: SLAM is frozen -> treat as blind
        return {"tracking": int(parts[0]), "heading": float(parts[4]),
                "pos": (float(parts[1]), float(parts[2]), float(parts[3])),
                "nearL": int(parts[8]), "nearC": int(parts[9]), "nearR": int(parts[10]),
                "state": int(parts[13]), "map_id": int(parts[14])}
    except ValueError:
        return None


def yaw():
    if TURN_DIR == "right": dc.rotate_right(YAW_TIME)
    else:                   dc.rotate_left(YAW_TIME)


def ask_height(prompt):
    """Ask for the DJI Fly height (H) in metres. Empty answer = skip (no climb ruler)."""
    while True:
        t = input(prompt).strip().replace(",", ".").lower().rstrip("m").strip()
        if t == "":
            return None
        try:
            v = float(t)
            if 0.0 <= v < 10.0:
                return v
        except ValueError:
            pass
        print("   please type a number like 0.6 (metres), or just ENTER to skip")


def save_ruler(climb_start, st, h_before, h_after):
    """Write climb_ruler.json if the climb was measured cleanly by BOTH DJI and SLAM."""
    if h_before is None or h_after is None:
        print("[RULER     ] heights not typed -> no climb ruler (the floor ruler will be used)"); return
    if climb_start is None:
        print("[RULER     ] SLAM was not tracking at the start of the climb -> no climb ruler"); return
    p0, pushes, map0 = climb_start
    if pushes != CLIMB_STEPS:
        print(f"[RULER     ] SLAM saw only {pushes}/{CLIMB_STEPS} climb nudges -> no climb ruler"); return
    if st is None or st["tracking"] != 1 or st["map_id"] != map0:
        print("[RULER     ] SLAM lost / started a new map during the climb -> no climb ruler"); return
    climb_m = h_after - h_before
    if climb_m < 0.15:
        print(f"[RULER     ] DJI shows a climb of only {climb_m:.2f} m -> too small to measure, no climb ruler"); return
    d = sum((a - b) ** 2 for a, b in zip(st["pos"], p0)) ** 0.5
    if d <= 1e-6:
        print("[RULER     ] SLAM did not see the climb -> no climb ruler"); return
    rec = dict(climb_m=round(climb_m, 3), h_before=h_before, h_after=h_after, map_id=int(map0),
               p0=[float(v) for v in p0], p1=[float(v) for v in st["pos"]], t=time.time())
    try:
        with open(RULER_FILE, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"[RULER     ] climb {climb_m:.2f} m (DJI) = {d:.5f} SLAM units -> about {climb_m / d:.1f} m per unit. "
              f"Saved for the doorway detector.")
    except OSError as e:
        print("[RULER     ] could not save the climb ruler:", e)


def climb():
    if DRY_RUN: print("       WOULD: climb up"); return
    dc.up(UP_TIME)


def main():
    print("=" * 60)
    print(" CIRCLE MAPPER   DRY_RUN =", DRY_RUN, "  turning", TURN_DIR)
    print(" Flies a circle (forward + turn), mapping the room all around.")
    if DRY_RUN:
        print(" (prints decisions only — the drone will NOT move)")
    else:
        print(" *** REAL FLIGHT *** open space all around, hand on LAND, Ctrl+C to stop")
    print("=" * 60 + "\n")

    if not DRY_RUN:
        print("Connecting to drone…")
        print("Using device:", dc.connect())
        print("\n  GET THE DRONE READY YOURSELF FIRST:")
        print("   1) TAKE OFF manually on the phone.")
        print("   2) Switch to MANUAL CONTROL so the joysticks show.")
        print("   3) Hover at head height in an OPEN part of the room.")
        print("   4) Keep a thumb near LAND.")
        try:
            os.remove(RULER_FILE)              # never reuse an old flight's ruler
        except OSError:
            pass
        if ASK_HEIGHTS and START_ON_FLOOR:
            h_before = 0.0                     # on the floor: DJI Fly shows H 0
            input("\n>>> Drone ready in an OPEN spot, press ENTER to start... ")
        elif ASK_HEIGHTS:
            print("\n>>> When it's HOVERING with space all around:")
            h_before = ask_height("    type the height H shown in DJI Fly (e.g. 0.6) and press ENTER to start: ")
        else:
            input("\n>>> When it's HOVERING with space all around, press ENTER to start... ")
        for i in (3, 2, 1):
            print(f"   circle starts in {i}..."); time.sleep(1)
        print("   GO  (Ctrl+C to stop)\n")

    if DRY_RUN or not ASK_HEIGHTS:
        h_before = None
    ruler_slam = None             # SLAM position before/after the climb, for the climb ruler
    last = None
    lost_count = 0
    climb_left = CLIMB_STEPS      # rise to head height FIRST, before circling
    turned = 0.0                  # accumulated heading change (deg) while circling
    init_dir = 1                  # sideways wiggle direction while SLAM initialises
    init_steps = 0
    prev_heading, prev_map = None, None
    avoid_step = 0                # >0 while committed to an avoidance turn
    frozen_n = 0                  # steps where we moved but SLAM's position did not change
    arc_moves = []                # SLAM distance of the first circle steps (yardstick if no climb)
    prev_pose = None
    climb_start = None            # SLAM position before / after the climb = a REAL yardstick:
    move_ref = None               # how far SLAM sees the drone move per push
    clear_run = 0
    turn_steps = 0                # steps that really turned the drone (circle + avoid steps)
    circle_t0 = None              # when the circling started (after the climb)

    while True:
        st = read_status()

        # 0) CLIMB FIRST: get up to head height so the camera sees ACROSS the room
        #    (texture + open space), not the floor and flat cabinet fronts up close.
        if climb_left > 0:
            # Climb ONLY while SLAM is running smoothly: in two real flights SLAM froze for
            # 2-2.6 s right at the start, the climb went on blind and the young map was
            # distorted for the rest of the flight (drift x4).
            if climb_start is not None and (st is None or st["tracking"] == 0):
                if last != "CLIMB_WAIT":
                    print("[CLIMB_WAIT] SLAM frozen/lost during the climb — hovering until it is back")
                log("CLIMB_WAIT", st); last = "CLIMB_WAIT"; time.sleep(0.3); continue
            if last == "CLIMB_WAIT":
                print(f"[SETTLE    ] SLAM is back — hovering {SETTLE_SEC:.0f} s before climbing on")
                last = "SETTLE"; time.sleep(SETTLE_SEC); continue
            if climb_start is None and st is not None and st["tracking"] == 1:
                climb_start = (st["pos"], climb_left, st["map_id"])
            action = "CLIMB"
            if action != last:
                print(f"[{action:10}] rising to head height first ({climb_left} nudges left)")
            climb()
            climb_left -= 1
            log(action, st); last = action
            time.sleep(ACTION_EVERY)
            continue

        # SLAM NOT STARTED YET (state 0/1): monocular SLAM needs SIDEWAYS motion to
        # build its first map. Turning in place can never start it. So: slide a
        # little left / right (returns to the same spot) until the map exists.
        if st is not None and st["tracking"] == 0 and st["state"] in (0, 1):
            init_steps += 1
            if init_steps > 30:
                print("[INIT      ] SLAM still not started after 30 slides — HOVERING. "
                      "Point the camera at a textured area (furniture/posters) and retry.")
                log("INIT_FAIL", st); break
            action = "INIT"
            if action != last:
                print(f"[{action:10}] SLAM not initialised yet — sliding left/right to start the map")
            if not DRY_RUN:
                (dc.move_right if init_dir > 0 else dc.move_left)(FWD_TIME * 0.7)
            else:
                print(f"       WOULD: slide {'right' if init_dir > 0 else 'left'}")
            if init_steps % 2 == 0:
                init_dir = -init_dir      # right, left, left, right, right, ... stays near the start
            log(action, st); last = action; time.sleep(ACTION_EVERY); continue

        # SLAM LOST after it was working -> hover; after a few, turn BACK a little toward
        # the view SLAM last knew (helps relocalisation). Never fly forward blind.
        if st is None or st["tracking"] == 0:
            lost_count += 1
            prev_heading = None
            if lost_count >= 4:
                action = "RECOVER"
                if action != last: print(f"[{action:10}] tracking lost — small turn BACK to relocalise")
                if not DRY_RUN:
                    (dc.rotate_left if TURN_DIR == "right" else dc.rotate_right)(YAW_TIME * 0.5)
                else: print("       WOULD: small yaw back")
                lost_count = 0
            else:
                action = "HOVER"
                if action != last: print(f"[{action:10}] SLAM not tracking — holding (safety)")
            log(action, st); last = action; time.sleep(ACTION_EVERY); continue
        if last in ("HOVER", "RECOVER", "INIT"):
            # SLAM is back. Moving on at once lost it again in the real flight (it froze while
            # correcting the map, the drone kept going). Hover still and let it settle first.
            print(f"[SETTLE    ] SLAM is back — hovering {SETTLE_SEC:.0f} s so it can settle before moving")
            log("SETTLE", st); last = "SETTLE"
            time.sleep(SETTLE_SEC)
            prev_heading = None              # don't count the settle time as turning
            continue
        lost_count = 0

        if ruler_slam is None and climb_start is not None and climb_left == 0:
            ruler_slam = (climb_start, dict(st))     # SLAM before/after the climb (no extra stop)
        if move_ref is None and climb_start is not None:
            pushes = climb_start[1]
            d = sum((a - b) ** 2 for a, b in zip(st["pos"], climb_start[0])) ** 0.5
            if pushes > 0 and d > 0:
                move_ref = d / pushes
                print(f"[CHECK     ] SLAM saw the climb: {move_ref:.5f} units per push (freeze yardstick)")
            climb_start = None

        # FROZEN picture: we keep sending moves but SLAM's position + heading do not change
        # AT ALL (1st crab flight: pose stuck for 150 frames while 'tracking OK' -> the video
        # froze or SLAM locked on something static). Flying on would be flying BLIND.
        if FREEZE_CHECK and prev_pose is not None and last in ("ARC_RIGHT", "ARC_LEFT", "AVOID_BACK", "AVOID_SLIDE"):
            dp = sum((a - b) ** 2 for a, b in zip(st["pos"], prev_pose[0])) ** 0.5
            # A forward push moves about as far as a climb push. If SLAM sees less than 5% of
            # that, step after step, SLAM is NOT seeing the drone move (2nd forward flight:
            # position identical for 1700 frames while the heading drifted slowly).
            if move_ref is None:
                arc_moves.append(dp)
                if len(arc_moves) >= 6:          # no climb: the first circle steps are the yardstick
                    move_ref = float(np.median(arc_moves))
                    print(f"[CHECK     ] SLAM sees {move_ref:.5f} units per circle step (freeze yardstick)")
            limit = 0.05 * move_ref if move_ref else 1e-7
            frozen_n = frozen_n + 1 if dp < limit else 0
            if frozen_n >= 3:
                print("[FROZEN    ] SLAM does not see the drone moving (3 moves in a row): its map is SHRINKING "
                      "(scale drift), it is locked on something static, or the video froze. "
                      "STOPPING — drone HOVERING. Land.")
                log("FROZEN", st)
                break
        prev_pose = (st["pos"], st["heading"])

        # Count how far we've turned; stop after SCAN_TURNS loops (scan complete).
        if prev_map is not None and st["map_id"] != prev_map:
            print("[NEW MAP   ] SLAM restarted its map — restarting the turn count")
            turned, prev_heading = 0.0, None
        prev_map = st["map_id"]
        if prev_heading is not None:
            # NET rotation: signed changes, so wobbles and turn-backs cancel out.
            # (Adding every change as positive made the scan stop too early.)
            turned += (st["heading"] - prev_heading + 180.0) % 360.0 - 180.0
        prev_heading = st["heading"]
        if circle_t0 is None:
            circle_t0 = time.time()
        by_count = turn_steps >= TURN_STEPS_MAX
        by_time = time.time() - circle_t0 >= CIRCLE_MAX_S
        if abs(turned) >= 360.0 * SCAN_TURNS or by_count or by_time:
            if abs(turned) >= 360.0 * SCAN_TURNS:
                print(f"[DONE      ] scan complete ({abs(turned):.0f} deg turned). HOVERING — land, or run:")
            else:
                why = f"{turn_steps} turning steps" if by_count else f"{CIRCLE_MAX_S} s of circling"
                print(f"[DONE      ] scan complete by COUNTING: {why} = about one full circle "
                      f"(SLAM counted only {abs(turned):.0f} deg). HOVERING — land, or run:")
            print("             python opening_detector.py map_snapshot.txt --height <HUD height>")
            if h_before is not None:
                # The drone is hovering after the circle anyway (no extra stop in the flight).
                # The circle is flown at the height reached by the climb.
                h_after = ask_height("[RULER     ] type the height H shown in DJI Fly now and press ENTER: ")
                if ruler_slam is None:
                    save_ruler(None, None, h_before, h_after)
                else:
                    save_ruler(ruler_slam[0], ruler_slam[1], h_before, h_after)
            break

        # ---- AVOID: something close ahead. COMMIT to turning away; don't go forward
        # again until it has been clearly gone for a few steps. (Before, one back-off
        # step dropped nearC just under the limit and the next step flew forward into
        # the same obstacle again: back / forward / back / forward.)
        near_path = st["nearC"]
        if ARC_STYLE == "crab":           # we also move toward this side: watch it too
            near_path = max(near_path, st["nearR"] if TURN_DIR == "right" else st["nearL"])
        if avoid_step == 0 and near_path >= NEAR_TIGHTEN:
            avoid_step, clear_run = 1, 0
            print(f"[AVOID     ] close ahead (nearC={st['nearC']}) — turning away, no forward until clear")
        if avoid_step > 0:
            clear_run = clear_run + 1 if near_path < NEAR_RELEASE else 0
            if avoid_step > AVOID_MIN_STEPS and clear_run >= RELEASE_STEPS:
                print(f"[AVOID     ] clear (nearC={st['nearC']}) for {clear_run} steps — resuming the circle")
                avoid_step, clear_run = 0, 0
            elif avoid_step > AVOID_MAX_STEPS:
                print(f"[STUCK     ] still blocked after {AVOID_MAX_STEPS} avoid steps — HOVERING, take over")
                log("STUCK", st)
                break
            else:
                if avoid_step == 1:
                    action = "AVOID_BACK"      # reflex: small back-off (space we came from) + turn
                    if not DRY_RUN: dc.backward(FWD_TIME * 0.7); yaw()
                    else: print(f"       WOULD: backward + yaw {TURN_DIR}")
                else:
                    action = "AVOID_SLIDE"     # slide AWAY from the more crowded side + turn
                    away_left = st["nearR"] >= st["nearL"]
                    if not DRY_RUN:
                        (dc.move_left if away_left else dc.move_right)(FWD_TIME * 0.7)
                        yaw()
                    else: print(f"       WOULD: slide {'left' if away_left else 'right'} + yaw {TURN_DIR}")
                print(f"[{action:10}] step {avoid_step}  nearC={st['nearC']}  clear_run={clear_run}")
                avoid_step += 1
                turn_steps += 1                # an avoid step turns the drone too
                log(action, st); last = action; time.sleep(ACTION_EVERY); continue

        # NORMAL: one arc step = forward + turn. Many of these = a circle.
        action = "ARC_" + TURN_DIR.upper()
        print(f"[{action:10}] {'crab' if ARC_STYLE == 'crab' else 'forward'} + turn {TURN_DIR}   near={near_path}  (avoid at {NEAR_TIGHTEN})"
              f"   turned {abs(turned):3.0f}/{360.0 * SCAN_TURNS:.0f} deg   step {turn_steps + 1}/{TURN_STEPS_MAX}")
        if not DRY_RUN:
            dc.forward(FWD_TIME)   # translate (keeps SLAM alive, moves into the room)
            if ARC_STYLE == "crab":   # + sideways toward the turn: parallax for SLAM
                (dc.move_right if TURN_DIR == "right" else dc.move_left)(SIDE_TIME)
            yaw()                  # curve, so it circles instead of hitting a wall
        else:
            print(f"       WOULD: forward{' + sideways' if ARC_STYLE == 'crab' else ''} + yaw {TURN_DIR}")
        turn_steps += 1
        log(action, st); last = action
        time.sleep(ACTION_EVERY)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ncircle mapper stopped.")