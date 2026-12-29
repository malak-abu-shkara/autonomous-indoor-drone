# ============================================================
# find_doorway.py  —  THE PROGRAM YOU RUN: scan the room, find a REAL open doorway.
#
#   python find_doorway.py --height 1.0             (height = DJI Fly altitude)
#   python find_doorway.py --height 1.0 --no-scan   (room already scanned)
#   python find_doorway.py --height 1.0 --dry-run   (detect only, never moves)
#
#   1. SCAN    the circle (autopilot_circle.py). Ctrl+C ONCE ends the circle early
#              and goes on to detection; a second Ctrl+C stops everything.
#              Then it hovers 8 s so SLAM can finish correcting the map.
#   2. DETECT  opening_detector.py on the newest map. STOPS (no action) if the map
#              is corrupted or the flight path collapsed (x8+): land and scan again.
#   3. (EXPLORE = False, default) uncertain candidate -> turn to FACE it, slide left/right
#              FROM WHERE THE DRONE IS, detect again. No flying across the room.
#      (EXPLORE = True) no confirmed doorway yet -> go look at the best FRONTIER (a weak candidate
#              of the doorway judge, or a direction where the room is not mapped yet):
#              fly to a viewpoint in front of it inside KNOWN free space, look closely
#              (face + slide left/right), detect again on the whole map. Up to 3 times.
#              The doorway judge is unchanged: exploration only gathers better evidence.
#   4. RESULT  confirmed doorway -> turn to face it, hover, save doorway.json.
#   4b. YOLO MEMORY (step 14) the map found nothing (or the wrong place): door_watch.py saw the
#              OPEN DOOR during the circle -> turn to the direction where it was seen in the
#              MIDDLE of the picture, then step 5. No extra flying: the circle is already done.
#   5. YOLO    (step 13, needs door_watch.py running) small turns until the OPEN DOOR seen by
#              YOLOE is in the MIDDLE of the picture. Also used when the map's candidate was
#              not confirmed: YOLO looks there and a little left/right.
#
# Needs next to it (same folder): autopilot_circle.py, drone_control.py,
# opening_detector.py, room_map.py. The SLAM exe must be running.
# ============================================================
import argparse, json, math, os, sys, time
import search_target as stg          # mission 1 SEARCHES too
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import room_map as rm
import opening_detector as od

# Release folder of ORB_SLAM3 (where the SLAM program runs). Found automatically:
#   1) SLAM_RELEASE_DIR if set, 2) ..\ORB_SLAM3\build_vs2022\Release next to this folder (GitHub layout),
#   3) %USERPROFILE%\ORB_SLAM3\build_vs2022\Release.
_SLAM_CANDS = [os.environ.get("SLAM_RELEASE_DIR", ""),
               os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ORB_SLAM3", "build_vs2022", "Release"),
               os.path.expanduser(os.path.join("~", "ORB_SLAM3", "build_vs2022", "Release"))]
RELEASE = os.path.normpath(next((p for p in _SLAM_CANDS if p and os.path.isdir(p)), _SLAM_CANDS[1]))
STATUS_FILE = os.path.join(RELEASE, "nav_status.txt")
SNAP_FILE   = os.path.join(os.path.dirname(STATUS_FILE), "map_snapshot.txt")
OUT_FILE    = os.path.join(os.path.dirname(STATUS_FILE), "doorway.json")

FACE_TOL_DEG   = 4.0     # "facing it" when within this angle. Was 10: a real flight stopped at -9 deg,
                         # 3 m from the door = 0.5 m to the side -> the drone looked at the open door
                         # panel next to the gap. One small turn is ~3 deg, so 4 deg is reachable.
YAW_NUDGE_S    = 0.15    # one small turn. ONLY small turns: in a real flight 0.40 s turns made SLAM
                         # lock onto the phone overlay (position frozen, map ruined) - small ones never did
FACE_MAX_NUDGES = 90     # small turns needed: ~65 for half a circle (real flight: ~2.8 deg per turn)
FACE_SETTLE_S  = 0.9     # wait after each small turn while facing (video delay)
SETTLE_S       = 1.2     # wait after each move (video arrives late through the phone/OBS)
STRAFE_S       = 0.30    # sideways look-around for verification
MAX_VERIFY     = 2       # (not used any more: only the single best candidate is checked)
MIN_DOOR_SCORE = 0.45    # the best candidate must score at least this to be worth a look
ACCEPT_SCORE   = 0.50    # ... and at least this when seen again from the drone's new view
# SLAM STOPS FOLLOWING THE TURN (step 18). Real flight: turning in place to the door,
# SLAM froze at -21 deg; the drone got 55 MORE left turns while SLAM said "still -21 deg"
# -> it ended ~150 deg too far left (the door was on its right). Now: if 4 small turns change
# SLAM's direction by less than FREEZE_MIN_DEG, SLAM is frozen -> STOP turning at once and
# do the rest by COUNTING small turns (~DEG_PER_NUDGE each), then YOLO centres the door.
# TURN-AND-LOOK (step 19): after the circle the drone turns in place in ~20 deg steps and STOPS
# as soon as YOLO sees the OPEN DOOR, then centres it. Camera only: no map, no SLAM needed
# (SLAM froze while turning in place in a real flight). It turns first toward where YOLO saw the
# door during the circle (usually the short way). At most one full turn, then it hovers.
USE_MAP         = False   # False = the MAP is NOT used at all. After the circle the drone
                          # turns and looks with YOLO (camera only). True = the old map detection first.
SEARCH_STEP_S   = 0.6     # one search turn (~20 deg; the camera sees ~75 deg wide, so no door is skipped)
SEARCH_MAX_DEG  = 360     # (only for the printout)
SEARCH_DEG_STEP = 20      # what one search turn is assumed to be (only for the printout)
# real flights - sometimes the search ended before the door came into view (one turn is
# not always ~20 deg) and YOLO can miss the door in ONE picture. So:
SEARCH_MAX_STEPS = 30     # give up only after this many turns (= a full circle even at ~12 deg per turn)
# SLAM was LOST while turning to find door 1 (one 0.6 s swipe = ~20 deg at once) -> a
#   new map started and the room-1 circle was not in the final map. Now each search turn = small nudges with a pause,
#   and before every nudge the drone waits (hovering) until SLAM is tracking.
SEARCH_NUDGES    = 3      # one search step = 3 steps of (forward + turn), like the circle (30b-30i: 4 small nudges)
SEARCH_YAW_S     = 0.24   # turn per search step = the circle's YAW_TIME (was YAW_NUDGE_S 0.15) -> faster
NUDGE_PAUSE_S    = 0.20   # pause after each step (was 0.45; the circle has almost no pause)
# still LOST while centring door 1 - SLAM showed the drone turning ON THE SPOT
#   (position fixed, yaw 94 -> 104 deg). A monocular camera that only TURNS cannot make new map points (no
#   parallax); the circle (forward + turn) never loses tracking. So every turning nudge now has a tiny move:
#   forward after one nudge, back after the next (net ~0), like the circle's forward + turn.
TURN_WIGGLE      = True   # small step FORWARD with each turning nudge (30c: forward/back) with each turning nudge (False = turn on the spot as in 30b)
TURN_WIGGLE_S    = 0.25   # 0.06 -> 0.25 (with 0.06 SLAM saw NO movement at all, position fixed while
                          #   the yaw changed -> lost again). The circle uses forward 0.28 s + yaw 0.24 s and never loses.
TURN_STEP_NEAR_C = 650    # SLAM nearC this high = something close ahead -> turn without the step
TURN_SLAM_WAIT_S = 3.0    # SLAM lost -> hover up to this long before the next nudge
LOOKS_PER_STOP   = 2      # pictures checked at every stop before turning on (YOLO may miss one)
# the circle said "door 3 deg to the left" but it was to the RIGHT -> the
# drone turned left 15 times (~300 deg) the long way. Now: when the door should be NEAR (less than
# NEAR_GUESS_DEG away) but is not seen, the first side is searched only FIRST_SIDE_STEPS turns; then the
# drone turns back and searches the OTHER side.
NEAR_GUESS_DEG   = 60.0
FIRST_SIDE_STEPS = 4      # ~80 deg
FIRST_LIMIT      = None   # set in main() when the guess says the door is near
# ---- APPROACH (step 32): after FACING THE DOOR, fly TOWARD it - CAMERA ONLY (no map, no SLAM) ----
# Each step: a NEW YOLO picture; door not in the middle -> small turn; door in the middle -> one short
# forward push. The closer the drone, the WIDER the door box. Stop and HOVER when the box is
# APPROACH_STOP_W of the picture width (~1 m from the door), when YOLO loses the door, or after
# APPROACH_MAX_PUSHES pushes. (door_watch ignores boxes wider than 60% -> stop well before that.)
APPROACH           = True    # False = stop after facing the door (the earlier version that worked)
APPROACH_PUSH_S    = 0.25    # one forward push (a bit shorter than a circle step: 0.28)
APPROACH_STOP_W    = 0.45      # stop when the door FRAME is this wide (part of the picture)
APPROACH_STOP_H    = 0.97      # ... or this TALL (top of the door near the top of the picture)
APPROACH_TALL_MIN_W = 0.30    # 'tall' counts as close only if the frame is also
                              #   this WIDE. A 14%-wide box was 100% tall from ~3.4 m -> it stopped far from the door.
APPROACH_MAX_PUSHES = 40     # safety limit (30a: 30 -> 40, the steps are smaller now)
APPROACH_CLOSE_DEG  = 12.0   # 'close' counts only when the door is within 12 deg of the middle
APPROACH_SLOW_STEPS = 3      # the circle sometimes ends close to door 1 (door 19% -> 52% after ONE step of
APPROACH_SLOW_K     = 2      #   4 pushes). First 3 approach steps: at most 2 pushes each -> it comes close slowly, like
                             #   last week (14% -> 16% -> 20% -> 24% ...), with more pictures to check the door.
APPROACH_PASSED_PUSHES = 6   # 9 -> 6 (lost after 7 pushes, already in the hallway at door 2)
APPROACH_TOL_DEG   = 8.0     # door within this angle of the middle -> push forward, else turn first
APPROACH_MISSES    = 3       # this many pictures in a row without the door -> stop (hover)
# 7 pushes of 0.25 s moved the drone only ~5 cm each (door box 15% -> 17%
# wide = ~3.0 m -> ~2.7 m), and the HEIGHT of the box is not a good ruler (the top of the door leaves the
# picture early). So: the WIDTH decides, and the push is longer while the door is still far.
DOOR_WIDTH_M       = 0.85    # real width of the doorway (with frame) - only for the printed distance
CAM_FX_PX, CAM_W_PX = 563.0, 1018.0
# a LONGER swipe is NOT a longer push - drone_control drags the stick slowly from the centre to
# the edge during the swipe time, so the stick is fully forward only for a moment. Several SHORT
# swipes in a row (the same 0.25 s swipe that works) move the drone more.
def approach_swipes(fw):
    """How many 0.25 s forward swipes per step: more far away, one when close."""
    if fw < 0.25:  return 4       # farther than ~1.9 m
    if fw < 0.35:  return 2       # ~1.9 - 1.35 m
    return 1                      # close: small steps
# ONE step of x4 pushes took door 1 from 18% to 50% wide (~2.7 m -> 0.9 m), SLAM tracked
#   points fell to ~40 and tracking was LOST; later small 22-29% boxes (the hallway BEHIND door 1) looked 'far' ->
#   x2 pushes -> it hit door 1's frame. Now the approach is SLOWER and more careful:
APPROACH_MAX_K     = 2       # never more than 2 swipes in one step (was 4 when the door was far)
APPROACH_ONE_AFTER_W = 0.40  # once door 1 was this wide (close), only ONE swipe per step for the rest
APPROACH_WAIT_S    = 1.6     # hover this long after each push (was 0.9) -> SLAM keeps up, video catches up
APPROACH_SLAM_WAIT_S = 4.0   # SLAM not tracking -> hover up to this long for it to come back before pushing
APPROACH_NEAR_C    = 650     # SLAM nearC this high = the FRAME is right ahead -> no push, centre first
APPROACH_NEAR_MAX  = 3       # at most this many 'no push' steps in a row, then one single swipe
LOST_CLOSE_W       = 0.30    # losing the door counts as 'close' only if it was at least this wide
BIG_NEAR_W         = 0.45    # an open box this wide (door_watch allows up to 60%) = a door is close
BIG_NEAR_DEG       = 30.0    # ... within this angle
APPROACH_JUMP_DEG  = 15.0    # a box more than this far from the last one = not the door
FRAME_MAX_RATIO    = 3.0     # the door-frame box may be at most this many times wider than YOLO's box
APPROACH_USE_CLOSE = False   # False = never stop on box SIZE (it lies: once the box was 94% tall at 2.6 m).
#                     Follow the door until YOLO loses it IN the doorway, then THROUGH_REST_PUSHES blind pushes.
APPROACH_NEAR_STEPS = 5      # after 5 approach steps the drone may be near the FRAME of door 1 ->
APPROACH_NEAR_K     = 2      #   at most 2 pushes per step, and centre the door more exactly (6 deg, not 8)
APPROACH_NEAR_TOL   = 6.0
HOLD_HEADING       = True    # the 30 blind pushes went in the WRONG direction. Near door 1 YOLO boxes
HOLD_TOL_DEG       = 4.0     #   one SIDE of the frame (+-21..25 deg) and the drone turned toward it. Now: (1) those side
HOLD_MAX_NUDGES    = 10      #   boxes are ignored, (2) SLAM remembers the heading when the door was in the MIDDLE, and
HOLD_PUSH_DEG      = 6.0     #   before + during the blind pushes the drone turns back to that heading (short-term
#                              SLAM heading does not drift much - only the position drifts)
SIDE_GUARD         = True    # big furniture beside the
SIDE_WORDS         = ("cabinet", "wardrobe", "closet", "dresser", "refrigerator", "shelf", "bookcase")
#                     (no "wall": the door frame itself is wall - the drone must go between it)
SIDE_MIN_W         = 0.22    #   door (>= 22% wide, its middle >= 12 deg to one side) -> slide AWAY from it before the
SIDE_MIN_DEG       = 12.0    #   push; the next step turns back to the door, so the drone comes in on a curve,
SIDE_MIN_SCORE     = 0.12    #   more straight-on to the door, and passes away from the closet
SIDE_MAX_SLIDES    = 8
SIDE_AFTER_SLIDES  = 2       # after the closet leaves the picture, slide away up to this many more times
SIDE_EXTRA_MIN     = 200     # ... but only if SLAM still sees at least this many close points on the closet side
SIDE_EXTRA_RATIO   = 1.3     # ... and more than 1.3x the other side (else it is already far enough)
APPROACH_RELOOK    = 3       # lost while far (few pushes) -> look again (small turn left/right) up to 3 times
APPROACH_CLOSE_N   = 2       # 'close' must be seen in this many pictures IN A ROW (one big box = not enough)
# ---- THROUGH (step 37): after CLOSE TO THE DOOR (~1 m), fly THROUGH the doorway into the next room ----
# Close up YOLO cannot see the whole frame any more, so: last centring with YOLO while it still
# sees the doorway, a 3 s countdown (Ctrl+C = cancel), then THROUGH_PUSHES straight forward pushes.
# While YOLO still sees the doorway off-centre, a small turn first (keeps the drone in the middle).
THROUGH            = True    # False = stop ~1 m in front of the door (the earlier version that worked)
# ---- the 25 pushes WATCH: from push 9 on, before each push the camera looks for the bed/desk
# (room 2) and SLAM for something close. Bed seen twice -> stop the pushes and go to it. Close twice -> stop and
# look for the bed. Nothing seen -> exactly the same 25 pushes as before. It never searches for the door.
LIVE_PUSHES        = False   # the 25 stay BLIND (proven). True = the camera also watches in the 25 (file 16)
LIVE_MORE          = True    # in the 30 more pushes the camera steers toward the bed (the middle of room 2)
LIVE_FROM          = 8       # pushes 1-8 blind (still in the door-1 frame), checks start before push 9
LIVE_CLOSE         = 650     # SLAM nearC: something close ahead (the same as the circle)
BASE_DOOR_M        = 1.5     # up to this distance -> THROUGH_PUSHES (30 worked), farther -> more
PUSH_M_EXTRA       = 0.17    # one push ~17 cm (a bit short on purpose -> rather one push too many)
THROUGH_MAX        = 40      # never more than this
THROUGH_PUSHES     = 30      # forward pushes: ~1 m to the door + ~1 m into the next room (~0.2-0.25 m each)
THROUGH_PUSH_S     = 0.25    # one push (same as the approach)
THROUGH_TOL_DEG    = 4.0     # centre the doorway this well before going through
FREEZE_NUDGES  = 4
FREEZE_MIN_DEG = 4.0      # 4 turns should give ~11 deg; less than 4 deg = SLAM is not following
DEG_PER_NUDGE  = 2.8      # one small turn (YAW_NUDGE_S) in real flights
LAST_FACE      = {}       # how the last face() ended (frozen? how much was left?)


def door_score(o):
    """0..1 'how door-like', from signs that do NOT depend on the map's scale."""
    fl = o.get("floor_seen_share") or 0.0                       # floor seen through it
    hi = o.get("high_seen_share") or 0.0                        # mostly high things = window
    sp = min(o.get("view_spread_deg") or 0.0, 30.0) / 30.0      # seen from many directions
    kf = min(o.get("see_through_keyframes") or 0, 80) / 80.0    # seen from many views
    fb = min(math.log10(1 + (o.get("floor_just_behind") or 0)) / 3.0, 1.0)
    lo = min(math.log10(1 + (o.get("low_crossings") or 0)) / 3.7, 1.0)
    return 0.30 * fl + 0.20 * sp + 0.15 * kf + 0.20 * fb + 0.15 * lo - 0.4 * max(0.0, hi - 0.5)
VERIFY_STATUS  = ("WEAK_EVIDENCE", "OPEN_UNVERIFIED_FLOOR", "NARROW")
# ---- active exploration (frontiers WITH evidence; the doorway judge stays the same)
EXPLORE        = False   # False = NO flying to frontiers: scan, detect, look again FROM HERE
                         #         (turn + slide), result.   True = frontier exploration.
MAX_EXPLORE    = 3       # frontiers to visit before giving up (only when EXPLORE = True)
VIEW_DIST      = (1.6, 2.0, 1.3, 1.0)   # how far in front of a frontier to look from (m)
CLEAR_M        = 0.45    # a viewpoint / path must stay this far from mapped obstacles (m)
STEP_FWD_S     = 0.25    # one forward push while flying to a viewpoint
ARRIVE_M       = 0.30    # close enough to the viewpoint
NEAR_STOP      = 500     # same obstacle limit as the circle (nearC)
dc = None                # drone_control, loaded only when flying

# ---- YOLO (step 13): the last, EXACT turn to the door comes from the CAMERA PICTURE ----
# door_watch.py (YOLOE, words "open doorway"/"hallway" + decoys) writes door_status.txt for
# every new picture of the SLAM program. The map turns the drone ROUGHLY to the opening;
# then small turns until the open door is in the MIDDLE of the picture. If the door is not
# in view, it looks a little left and right. If door_watch.py is not running, this step is
# skipped and everything works as before.
DOOR_STATUS     = os.path.join(os.path.dirname(STATUS_FILE), "door_status.txt")
YOLO_CENTER     = True    # False = old behaviour (map only)
YOLO_TOL_DEG    = 5.0     # "in the middle" when the door is less than this from straight ahead
YOLO_SEARCH     = 10      # door not in view: look up to this many small turns (~3 deg each) left and right
YOLO_MAX_STEPS  = 60      # safety limit for the whole YOLO step
YOLO_WAIT_S     = 4.0     # wait this long for a NEW picture result from door_watch.py

# ---- YOLO MEMORY (step 14): the door sightings of the WHOLE circle ----
# Real flight: the map found nothing (best score 0.13), but YOLOE saw the open door for 20 s
# during the circle (40 pictures, scores up to 0.62). door_watch_log.csv keeps every picture with
# the drone's position and look direction -> the direction to the door is known without the map.
DOOR_LOG        = os.path.join(os.path.dirname(STATUS_FILE), "door_watch_log.csv")
YOLO_MEMORY     = True    # False = do not use the circle's sightings
MEM_CENTER_DEG  = 15.0    # use only sightings with the door near the MIDDLE of the picture
                          # (then "where the camera looked" ~ "where the door is"; the circle passes the
                          # door from one side to the other, so +/- errors cancel in the average)
MEM_GROUP_DEG   = 25.0    # sightings within this angle = the same door
MEM_MIN_SEEN    = 3       # a door must be seen in at least this many pictures (one-off = false alarm)
MEM_DIST_M      = 2.0     # the turn needs a point: assume the door ~2 m in front (only the DIRECTION matters)


# ------------------------------------------------------------------ console
def disable_click_pause():
    """Windows 'QuickEdit': a click inside the PowerShell window FREEZES the program
    until a key is pressed (a real run hung at 'analysing the map'). Switch it off."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)                       # console input
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            QUICK_EDIT, EXTENDED = 0x0040, 0x0080
            k.SetConsoleMode(h, (mode.value | EXTENDED) & ~QUICK_EDIT)
    except Exception:
        pass


# ------------------------------------------------------------------ status / map
def read_pose():
    """Latest SLAM pose from nav_status.txt, or None if lost/unreadable."""
    try:
        p = open(STATUS_FILE).readline().strip().split(",")
        if len(p) < 20 or int(p[0]) != 1:
            return None
        return dict(pos=np.array([float(v) for v in p[1:4]]),
                    fwd=np.array([float(v) for v in p[17:20]]),
                    map_id=int(p[14]), seq=int(p[15]), nearC=int(p[9]))
    except (OSError, ValueError):
        return None


def wait_new_snapshot(after_t, timeout=12.0, fallback_after=None):
    """Wait for a map snapshot newer than after_t. The SLAM exe writes one every
    ~3 s, but ONLY while tracking is OK. If none comes, use the newest one written
    after fallback_after (e.g. the end of the scan) instead of waiting forever."""
    t0 = time.time(); said = False
    while time.time() - t0 < timeout:
        try:
            if os.path.getmtime(SNAP_FILE) > after_t:
                time.sleep(0.3)
                return rm.load_snapshot(SNAP_FILE)
        except (OSError, ValueError):
            pass
        if not said:
            print("  waiting for a fresh map from the SLAM program (it saves one every ~3 s while tracking)...")
            said = True
        time.sleep(0.3)
    if fallback_after is not None:
        try:
            if os.path.getmtime(SNAP_FILE) > fallback_after:
                age = time.time() - os.path.getmtime(SNAP_FILE)
                print(f"  no fresh map (SLAM not tracking right now?) -> using the last one, {age:.0f} s old")
                return rm.load_snapshot(SNAP_FILE)
        except (OSError, ValueError):
            pass
    raise RuntimeError("no usable map_snapshot.txt: is mono_realtime_localization.exe running and tracking?")


SCAN_START_T = None

RULER_FILE = os.path.join(os.path.dirname(STATUS_FILE), "climb_ruler.json")


def load_ruler():
    """The climb ruler written by the circle (DJI climb vs SLAM climb), or None."""
    try:
        with open(RULER_FILE) as f:
            r = json.load(f)
        if time.time() - float(r.get("t", 0)) > 3 * 3600:
            return None                            # from an old flight
        return r
    except (OSError, ValueError):
        return None


def detect(height, label):
    snap = wait_new_snapshot(time.time() - 0.5, fallback_after=SCAN_START_T)
    print(f"  analysing the map ({len(snap.pt_ids)} points)... a few seconds", flush=True)
    t0 = time.time()
    climb = load_ruler()
    h = height
    if climb is not None and climb.get("map_id") == int(snap.map_id) and climb.get("h_after"):
        h = float(climb["h_after"])                 # the height you typed after the circle
    summary, openings, ctx = od.detect(snap, h, climb=climb)
    print(f"  analysis done in {time.time() - t0:.1f} s", flush=True)
    print(f"\n----- detection ({label}) -----")
    od.report(summary, openings)
    base = os.path.join(os.path.dirname(STATUS_FILE), "openings")
    od.write_json(base + ".json", summary, openings)
    sys.stdout.flush()
    try:                      # the picture comes LAST: the result is already printed
        od.save_png(base + ".png", summary, openings, ctx, title=f"openings ({label})")
    except Exception as e:
        print("  (could not draw openings.png:", e, ")")
    return summary, openings, ctx


# ------------------------------------------------------------------ geometry
def heading_error_deg(pose, frame, target_slam):
    """Signed angle (deg) from where the camera looks to the target, on the floor.
    Positive = target is to the RIGHT."""
    B = np.stack([frame.e1, frame.e2, frame.up], 1)
    f = pose["fwd"] @ B                                  # forward in floor frame
    d = (np.asarray(target_slam) - pose["pos"]) @ B      # direction to target
    cur = math.atan2(f[0], f[1]); want = math.atan2(d[0], d[1])
    return math.degrees((want - cur + math.pi) % (2 * math.pi) - math.pi)


def distance_m(pose, frame, target_slam):
    d = frame.to_floor(np.asarray(target_slam)) - frame.to_floor(pose["pos"])
    return float(np.hypot(d[0], d[1]))


# ------------------------------------------------------------------ moves
def face(target_slam, frame, map_id, dry):
    """Turn in small nudges until the camera looks at the target. Learns the turn
    direction from the first nudge (in case SLAM's left/right is mirrored)."""
    sign = 1.0
    LAST_FACE.clear()
    hist = []                                        # SLAM error after each turn
    for i in range(FACE_MAX_NUDGES):
        pose = read_pose()
        if pose is None:
            # SLAM briefly lost (real flight: right after a loop correction) -> hover and wait for it
            print("  SLAM not tracking -> hovering, waiting up to 8 s for it to come back...")
            pose = wait_pose(8.0)
            if pose is None:
                print("  tracking lost while turning -> HOVER"); return False
        if pose["map_id"] != map_id:
            print("  SLAM started a NEW map (it lost the old one) -> the doorway positions are no longer "
                  "valid. Land and scan again."); return False
        err = heading_error_deg(pose, frame, target_slam)
        if abs(err) < FACE_TOL_DEG:
            print(f"  facing the candidate (error {err:+.0f} deg)"); return True
        hist.append(err)
        if i >= FREEZE_NUDGES and not dry:
            moved = abs(abs(hist[-1 - FREEZE_NUDGES]) - abs(err))
            if moved < FREEZE_MIN_DEG:
                print(f"  SLAM STOPPED FOLLOWING THE TURN ({FREEZE_NUDGES} turns, its direction changed only "
                      f"{moved:.1f} deg) -> stop turning by SLAM. Still {err:+.0f} deg to go.")
                # the last FREEZE_NUDGES turns did happen (SLAM just did not see them): count them
                done = FREEZE_NUDGES * DEG_PER_NUDGE
                left_deg = max(0.0, abs(err) - done)
                LAST_FACE.update(frozen=True, remaining_deg=left_deg,
                                 right=((err * sign) > 0))
                return False
        right = (err * sign) > 0
        if dry:
            print(f"  WOULD turn {'right' if right else 'left'} (error {err:+.0f} deg)"); return True
        # A candidate behind the drone needs many small turns (a real flight: 40 were not enough
        # for ~190 deg). Big turns are NOT used: they broke the map in another real flight.
        (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
        time.sleep(FACE_SETTLE_S)
        if i % 5 == 4:
            print(f"  turning to the candidate... error {err:+.0f} deg")
        if i == 0:
            p2 = read_pose()
            if p2 is not None:
                err2 = heading_error_deg(p2, frame, target_slam)
                if abs(err2) > abs(err) + 2:                 # turned the wrong way
                    sign = -sign
                    print("  (turn direction mirrored in SLAM: corrected)")
    print(f"  could not face the candidate (still {err:+.0f} deg off after {FACE_MAX_NUDGES} turns)"); return False


def look_around(dry):
    """Slide left and right: sideways motion gives monocular SLAM the parallax it
    needs to triangulate points BEYOND the opening (proof it is open)."""
    if dry:
        print("  WOULD slide left / right / back to centre"); return
    for move, t in ((dc.move_left, STRAFE_S), (dc.move_right, 2 * STRAFE_S), (dc.move_left, STRAFE_S)):
        move(t); time.sleep(SETTLE_S)


# ------------------------------------------------------------------ active exploration
def wait_pose(timeout=6.0):
    """Pose, waiting a little if SLAM is briefly lost/frozen (hover meanwhile)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = read_pose()
        if p is not None:
            return p
        time.sleep(0.3)
    return None


SUPPORT = ("CONFIRMED_OPEN", "WEAK_EVIDENCE", "NARROW", "OPEN_UNVERIFIED_FLOOR")

def corroborated(o, judge, evidence, frame):
    """A confirmation from a PARTIAL judge (one quarter of the scan / one viewpoint) only
    counts if a DIFFERENT judge also saw something at the same place: a real doorway is
    seen from more than one viewpoint, a fluke of a noisy map usually is not."""
    if judge == "whole map":
        return True
    c = frame.to_floor(np.array(o["center_slam"]))[:2]
    for j2, o2 in evidence:
        if j2 != judge and o2["status"] in SUPPORT:
            if np.hypot(*(frame.to_floor(np.array(o2["center_slam"]))[:2] - c)) < 0.8:
                return True
    return False


def pick_best(evidence, frame):
    for j, o in evidence:
        if o["status"] == "CONFIRMED_OPEN" and corroborated(o, j, evidence, frame):
            return o
    for j, o in evidence:
        if o["status"] == "CONFIRMED_OPEN":
            print(f"  ({j}: a doorway at {o['bearing_from_scan_center_deg']:.0f} deg, but no other viewpoint "
                  f"backs it up -> not trusted yet)")
    return None


def judge_parts(ctx, parts=4):
    """The same judge from each QUARTER of the scan path (each a different viewpoint).
    Measured from the circle's centre, a door the circle passed close to falls inside the
    ignored flight zone; from the part of the path in front of it, it does not."""
    ids = np.sort(ctx["snap"].kf_ids); out = []
    for k, chunk in enumerate(np.array_split(ids, parts)):
        if len(chunk) >= 8:
            for o in od.detect_local(ctx["snap"], ctx, int(chunk[0]) - 1, int(chunk[-1])):
                o["method"] = "exit-rays (part of the scan)"
                out.append((f"scan part {k + 1}", o))
    return out


def frontier_goals(openings, ctx, explored):
    """Where to look next, best first. Frontiers must carry SOME evidence:
    1. weak candidates of the doorway judge (some see-through, not enough yet)
    2. directions where the room's edge is not mapped at all (seen too little)
    Never raw 'unknown space': a plain wall is unknown too, and must not attract the drone."""
    fr = ctx["frame"]; goals = []
    for o in openings:
        if o["status"] in ("WEAK_EVIDENCE", "NARROW", "OPEN_UNVERIFIED_FLOOR"):
            goals.append(dict(kind="weak candidate", label=f"{o['status']} at {o['bearing_from_scan_center_deg']:.0f} deg",
                              target_slam=np.array(o["center_slam"]), normal_slam=np.array(o["outward_normal_slam"]),
                              score=10.0 + o["see_through_keyframes"] * min(o.get("depth_beyond_median_m", 1.0), 4.0)))
    for u in od.unexplored_directions(ctx):
        t = fr.to_world([u["target_floor"][0], u["target_floor"][1], fr.cam_h])
        goals.append(dict(kind="unexplored", label=f"unexplored direction {u['bearing']:.0f} deg ({u['width_deg']} deg wide)",
                          target_slam=np.array(t), normal_slam=np.array(fr.dir_to_world([*u["normal_floor"], 0.0])),
                          score=1.0 + u["width_deg"] / 30.0))
    keep = []
    for g in sorted(goals, key=lambda g: -g["score"]):
        tf = fr.to_floor(g["target_slam"])[:2]
        if any(np.hypot(*(tf - fr.to_floor(e)[:2])) < 1.0 for e in explored):
            continue                                      # already looked at that place
        keep.append(g)
    return keep


def _occupancy(ctx):
    fr, snap = ctx["frame"], ctx["snap"]
    g = rm.build_grid(ctx["kxy"], ctx["pxy"], snap.ray_kf, snap.ray_pt, ctx["band"], res=0.10)
    occ = g.occupied(); free = g.free()
    r = int(round(CLEAR_M / g.res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = (xx ** 2 + yy ** 2) <= r * r
    near = np.zeros_like(occ)
    for dy, dx in zip(*np.nonzero(disk)):                 # dilate obstacles by CLEAR_M
        dy -= r; dx -= r
        near |= np.roll(np.roll(occ, dy, 0), dx, 1)
    return g, free, near


def vantage(goal, ctx, pose):
    """A viewpoint in front of the frontier: inside KNOWN free space, away from mapped
    obstacles, with a free straight path from the drone. None if there is none."""
    fr = ctx["frame"]; g, free, near = _occupancy(ctx)
    cell = lambda p: (int((p[1] - g.y0) / g.res), int((p[0] - g.x0) / g.res))
    def ok(p, need_free=True):
        iy, ix = cell(p)
        if not (0 <= iy < g.ny and 0 <= ix < g.nx) or near[iy, ix]:
            return False
        return free[iy, ix] or not need_free
    t = fr.to_floor(goal["target_slam"])[:2]
    n = fr.to_floor(goal["target_slam"] + goal["normal_slam"])[:2] - t
    n = n / max(np.linalg.norm(n), 1e-9); side = np.array([n[1], -n[0]])
    cur = fr.to_floor(pose["pos"])[:2]
    for d in VIEW_DIST:
        for off in (0.0, -0.4, 0.4):
            p = t - n * d + side * off
            if not ok(p) or np.hypot(*(p - cur)) > 4.0:
                continue
            seg = [cur + (p - cur) * s for s in np.linspace(0, 1, max(2, int(np.hypot(*(p - cur)) / 0.1)))]
            if all(ok(q, need_free=False) for q in seg[2:]) and np.mean([ok(q) for q in seg]) >= 0.7:
                return fr.to_world([p[0], p[1], fr.cam_h])
    return None


_turn_sign = 1.0
def fly_to(target_slam, frame, map_id):
    """Fly to a point in short pushes, re-checking SLAM's position after every push.
    Aborts on obstacles, tracking loss, a new map, or no progress."""
    global _turn_sign
    best, stalls = None, 0
    for i in range(40):
        pose = wait_pose()
        if pose is None:
            print("  SLAM lost while moving -> HOVER, stop moving"); return False
        if pose["map_id"] != map_id:
            print("  SLAM started a new map -> stop moving"); return False
        cur = frame.to_floor(pose["pos"])[:2]; tgt = frame.to_floor(target_slam)[:2]
        dist = float(np.hypot(*(tgt - cur)))
        if dist < ARRIVE_M:
            print(f"  arrived at the viewpoint ({dist:.2f} m)"); return True
        err = heading_error_deg(pose, frame, target_slam)
        if abs(err) > 20:
            e0 = err
            (dc.rotate_right if err * _turn_sign > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(SETTLE_S)
            p2 = read_pose()
            if p2 is not None and abs(heading_error_deg(p2, frame, target_slam)) > abs(e0) + 2:
                _turn_sign = -_turn_sign
            continue
        if pose["nearC"] >= NEAR_STOP:
            print(f"  obstacle ahead (nearC={pose['nearC']}) -> stop here"); return False
        dc.forward(STEP_FWD_S); time.sleep(SETTLE_S)
        if best is None or dist < best - 0.05:
            best, stalls = dist, 0
        else:
            stalls += 1
            if stalls >= 4:
                print("  not getting closer -> stop here"); return False
    return False


def look_closely(target_slam, frame, map_id):
    """Face the frontier and slide left/right twice: sideways motion is what lets a single
    camera see THROUGH an opening (parallax)."""
    if not face(target_slam, frame, map_id, False):
        return
    look_around(False); look_around(False)


def same_opening(a, b, frame=None, tol_m=0.6):
    """Same place? With a frame: compared through ONE (the newest) map's frame using the SLAM
    coordinates - each detection measures the floor again, so its metres can change."""
    if frame is None:
        return np.hypot(*(np.array(a["center_floor"][:2]) - np.array(b["center_floor"][:2]))) < tol_m
    pa = frame.to_floor(np.array(a["center_slam"]))[:2]
    pb = frame.to_floor(np.array(b["center_slam"]))[:2]
    return float(np.hypot(*(pa - pb))) < tol_m


def save_result(o, summary):
    summary = summary or {}
    res = dict(found=o is not None, opening=o, map_id=summary.get("map_id"),
               frame=summary.get("frame"), time=time.time())
    with open(OUT_FILE, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nwrote {OUT_FILE}")


# ------------------------------------------------------------------ YOLO centring (step 13)
def read_door():
    """Last result of door_watch.py, or None."""
    try:
        p = open(DOOR_STATUS).readline().strip().split(",")
        return dict(seq=int(p[0]), t=float(p[1]), done=float(p[2]), found=int(p[3]), score=float(p[4]),
                    x=float(p[5]), angle=float(p[6]), w=float(p[7]), label=p[11] if len(p) > 11 else "",
                    fw=float(p[12]) if len(p) > 13 else float(p[7]),     # whole door frame (step 34)
                    fh=float(p[13]) if len(p) > 13 else 0.0)
    except (OSError, ValueError, IndexError):
        return None


DOOR_CANDS = os.path.join(os.path.dirname(STATUS_FILE), "door_cands.txt")


def read_cands(seq):
    """Step 48: all open-word boxes of picture 'seq' (also weak ones), from door_watch.py. [] if none."""
    try:
        s = open(DOOR_CANDS).readline().strip()
        head, _, rest = s.partition(";")
        if int(head) != int(seq) or not rest:
            return []
        out = []
        for c in rest.split("|"):
            p = c.split(",")
            out.append(dict(label=p[0], score=float(p[1]), angle=float(p[2]), w=float(p[3]), h=float(p[4])))
        return out
    except (OSError, ValueError, IndexError):
        return []


YOLO_SLOW_WAIT_S = 15.0   # door_watch late -> wait this much longer once before stopping


def door_after(t_after, timeout=YOLO_WAIT_S):
    """Wait for a door_watch result of a picture taken AFTER t_after (= after the drone stopped)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = read_door()
        if d is not None and d["t"] > t_after:
            return d
        time.sleep(0.1)
    return None


def yolo_center(dry, last_angle=None):
    """Turn in small steps until the OPEN DOOR seen by YOLO is in the middle of the picture.
    True = facing the door, False = no open door seen around here, None = YOLO not available."""
    d = read_door()
    if d is None or time.time() - d["done"] > 5.0:
        print("\n  (door_watch.py is not running -> YOLO step skipped, map result only)")
        return None
    print("\n=== 5. YOLO: turn until the OPEN DOOR is in the MIDDLE of the picture ===")
    t_ref, misses, sweep = time.time(), 0, None
    for _ in range(YOLO_MAX_STEPS):
        d = door_after(t_ref + 0.2)
        if d is None:
            print("  no new result from door_watch.py -> YOLO step stopped"); return None
        if d["found"]:
            misses, sweep = 0, None
            last_angle = d["angle"]                   # remember where it was
            if abs(d["angle"]) < YOLO_TOL_DEG:
                print(f"  OPEN DOOR in the middle ({d['label']} {d['score']:.2f}, {d['angle']:+.0f} deg) "
                      f"-> FACING THE DOOR")
                return True
            right = d["angle"] > 0
            n = 2 if abs(d["angle"]) > 15 else 1
            print(f"  open door at {d['x'] * 100:.0f}% of the picture ({d['angle']:+.0f} deg) "
                  f"-> small turn {'right' if right else 'left'}")
            if dry:
                return True
            for _k in range(n):
                wait_slam()                             # 30b
                wiggle()                                        # step forward FIRST, then turn (like the circle)
                (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
                time.sleep(NUDGE_PAUSE_S)               # 0.25 -> 0.45 s
        else:
            misses += 1
            if misses == 1:                       # one more picture before moving
                t_ref = time.time(); continue
            if sweep is None:
                # look FIRST to the side where the door was last seen (before: always right first,
                # which turned AWAY from a door seen on the left)
                first, other = ("left", "right") if (last_angle is not None and last_angle < 0) else ("right", "left")
                print(f"  no open door in view -> looking {first} first, then {other} "
                      f"(about {YOLO_SEARCH * 3} deg each side)")
                sweep = ([first] * YOLO_SEARCH + [other] * (2 * YOLO_SEARCH) + [first] * YOLO_SEARCH)
            if not sweep:
                print("  YOLO did not see an open door around here")
                return False
            if dry:
                return False
            wait_slam()                                 # 30b
            wiggle()                                        # step forward FIRST, then turn (like the circle)
            (dc.rotate_right if sweep.pop(0) == "right" else dc.rotate_left)(YAW_NUDGE_S)
        time.sleep(FACE_SETTLE_S)
        t_ref = time.time()
    print("  YOLO step: too many steps -> stopped")
    return False


# ------------------------------------------------------------------ YOLO memory (step 14)
def _bearing(frame, fwd):
    """Floor direction (deg) the camera looked, in the map's floor frame."""
    f = np.asarray(fwd) @ np.stack([frame.e1, frame.e2, frame.up], 1)
    return math.degrees(math.atan2(f[0], f[1])), f


def yolo_memory(frame, map_id, t_from):
    """The OPEN DOOR seen by door_watch.py during the circle, from door_watch_log.csv.
    Returns dict(target_slam, seen, best_score, bearing) or None."""
    try:
        rows = open(DOOR_LOG).read().splitlines()
    except OSError:
        print("\n  (no door_watch_log.csv -> no YOLO sightings from the circle)"); return None
    seen, total = [], 0
    for r in rows[1:]:
        p = r.split(",")
        if len(p) < 19:
            continue                                  # old log format (no position)
        try:
            t, found, score, ang = float(p[1]), int(p[3]), float(p[4]), float(p[6])
            mid, trk = int(p[9]), int(p[12])
            pos = np.array([float(v) for v in p[13:16]]); fwd = np.array([float(v) for v in p[16:19]])
        except ValueError:
            continue
        if t < t_from or mid != map_id or trk != 1:
            continue
        total += 1
        if found and abs(ang) <= MEM_CENTER_DEG:
            b, f = _bearing(frame, fwd)
            if math.hypot(f[0], f[1]) > 0.3:          # camera not looking straight up/down
                seen.append(dict(t=t, score=score, angle=ang, bearing=b, pos=pos, f=f))
    print(f"\n  YOLO during the flight: {total} pictures, OPEN DOOR in the MIDDLE in {len(seen)} of them")
    if not seen:
        return None
    # group by direction (the circle may pass the door twice: same direction, same group)
    groups = []
    for s_ in sorted(seen, key=lambda s_: -s_["score"]):
        for g in groups:
            if abs((s_["bearing"] - g[0]["bearing"] + 180) % 360 - 180) < MEM_GROUP_DEG:
                g.append(s_); break
        else:
            groups.append([s_])
    groups.sort(key=lambda g: -sum(s_["score"] for s_ in g))
    def mean_dir(g):
        return math.degrees(math.atan2(sum(math.sin(math.radians(x["bearing"])) for x in g),
                                       sum(math.cos(math.radians(x["bearing"])) for x in g)))
    for k, g in enumerate(groups[:3]):
        print(f"    door direction {mean_dir(g):6.1f} deg: seen {len(g)} times, best score {g[0]['score']:.2f}"
              + ("   <- chosen" if k == 0 and len(g) >= MEM_MIN_SEEN else ""))
    g = groups[0]
    if len(g) < MEM_MIN_SEEN:
        print(f"    (seen fewer than {MEM_MIN_SEEN} times -> not trusted)"); return None
    # average of all pictures of that door (score-weighted): one picture can be 5-8 deg off
    w = np.array([s_["score"] for s_ in g])
    d = sum(wi * np.array([s_["f"][0], s_["f"][1]]) / math.hypot(s_["f"][0], s_["f"][1]) for wi, s_ in zip(w, g))
    d /= np.linalg.norm(d)
    p = np.average([frame.to_floor(s_["pos"]) for s_ in g], axis=0, weights=w)
    tgt = frame.to_world([p[0] + d[0] * MEM_DIST_M, p[1] + d[1] * MEM_DIST_M, p[2]])
    return dict(target_slam=np.asarray(tgt), seen=len(g), best_score=g[0]["score"],
                bearing=math.degrees(math.atan2(d[0], d[1])))


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def memory_side(t_from):
    """Which way to turn first, WITHOUT the map: compare SLAM's heading now with SLAM's heading
    when YOLO saw the door in the middle of the picture during the circle. 'right' if unknown."""
    try:
        rows = open(DOOR_LOG).read().splitlines()[1:]
    except OSError:
        return "right", 0
    hs = []
    for r in rows:
        p = r.split(",")
        if len(p) < 19:
            continue
        try:
            t, found, ang, head, trk = float(p[1]), int(p[3]), float(p[6]), float(p[8]), int(p[12])
        except ValueError:
            continue
        if t >= t_from and found and trk == 1 and abs(ang) <= MEM_CENTER_DEG:
            hs.append(head + ang)                         # where the door was (SLAM heading)
    try:
        p = open(STATUS_FILE).readline().strip().split(",")
        now_ok, now = int(p[0]) == 1, float(p[4])
    except (OSError, ValueError, IndexError):
        now_ok, now = False, 0.0
    if len(hs) < MEM_MIN_SEEN or not now_ok:
        return "right", len(hs)
    door = math.degrees(math.atan2(sum(math.sin(math.radians(h)) for h in hs),
                                   sum(math.cos(math.radians(h)) for h in hs)))
    return ("right" if _wrap(door - now) > 0 else "left"), len(hs)


CIRCLE_LOG = "circle_log.csv"     # written by autopilot_circle.py: one line per step (time, action)
COUNT_DEG_TOTAL = 400.0           # the circle turns about this much in total (414 by SLAM / 72 counted steps)


def count_side(t_from):
    """Step 36: which way to turn first WITHOUT SLAM: count the circle steps flown AFTER YOLO saw
    the door in the middle. Each step turns about the same (COUNT_DEG_TOTAL / steps).
    Returns (side, sightings, deg) - deg = where the door is now (+ right / - left) - or None."""
    try:
        arc = [float(r.split(",")[0]) for r in open(CIRCLE_LOG).read().splitlines()[1:]
               if r.split(",")[1].startswith("ARC_") and float(r.split(",")[0]) >= t_from]
        rows = open(DOOR_LOG).read().splitlines()[1:]
    except (OSError, ValueError, IndexError):
        return None
    if len(arc) < 20:
        return None
    dps = COUNT_DEG_TOTAL / len(arc)
    rel = []
    for r in rows:
        p = r.split(",")
        try:
            t, found, ang = float(p[1]), int(p[3]), float(p[6])
        except (ValueError, IndexError):
            continue
        if t >= arc[0] and t <= arc[-1] + 2 and found and abs(ang) <= MEM_CENTER_DEG:
            n_after = sum(1 for ta in arc if ta > t)
            rel.append(ang - n_after * dps)               # door direction now (+ right)
    if len(rel) < MEM_MIN_SEEN:
        return None
    deg = math.degrees(math.atan2(sum(math.sin(math.radians(x)) for x in rel),
                                  sum(math.cos(math.radians(x)) for x in rel)))
    return ("right" if deg > 0 else "left"), len(rel), deg


def wait_slam(max_s=TURN_SLAM_WAIT_S):
    """30b: hover until SLAM is tracking again (at most max_s). True = tracking."""
    if read_near() is not None:
        return True
    print(f"     (SLAM not tracking - hovering up to {max_s:.0f} s before turning on)")
    t0 = time.time()
    while time.time() - t0 < max_s:
        time.sleep(0.3)
        if read_near() is not None:
            print("     (SLAM is back)"); return True
    print("     (SLAM still lost - turning on slowly)")
    return False


def wiggle():
    """30d: a small step FORWARD with every turning nudge (like the circle: forward + turn) -> SLAM gets parallax.
    Something close ahead (SLAM nearC) -> no step, only the turn."""
    if not TURN_WIGGLE:
        return
    nr = read_near()
    if nr is not None and nr[1] >= TURN_STEP_NEAR_C:
        return
    dc.forward(TURN_WIGGLE_S)


def slow_turn(side, nudges=SEARCH_NUDGES):
    """30b: turn in small nudges with a pause after each, waiting for SLAM before each nudge."""
    for _ in range(nudges):
        wait_slam()
        wiggle()                                        # step forward FIRST, then turn (like the circle)
        (dc.rotate_right if side == "right" else dc.rotate_left)(SEARCH_YAW_S)   # circle-size turn
        time.sleep(NUDGE_PAUSE_S)


# the slides away from the wardrobe happened DURING the approach, when the drone was
#   already near door 1 -> its side hit the frame. Now all the sliding is done at the START, while the drone is
#   still far: facing door 1 -> slide right 4 times -> turn to face door 1 again -> approach with NO slides.
PRE_SLIDE_N    = 4        # slides before the approach (0 = off, like 30e)
PRE_SLIDE_DIR  = "right"  # away from the wardrobe (it is on the LEFT of door 1)
PRE_SLIDE_WAIT = 0.6      # hover after each slide


def pre_slide():
    print(f"\n=== 5b. SLIDE {PRE_SLIDE_DIR.upper()} {PRE_SLIDE_N}x (away from the wardrobe, while still far), "
          f"then face door 1 again ===")
    for k in range(PRE_SLIDE_N):
        wait_slam()
        (dc.move_right if PRE_SLIDE_DIR == "right" else dc.move_left)(MORE_SLIDE_S)
        print(f"  slide {PRE_SLIDE_DIR} {k + 1}/{PRE_SLIDE_N}")
        time.sleep(PRE_SLIDE_WAIT)
    ok = yolo_center(False)                            # small turns (with the step forward) until door 1 is in the middle
    if not ok:
        print("  (door 1 not centred again after the slides - approaching anyway, the approach keeps it in the middle)")


def turn_and_look(mem, frame, summary, side=None):
    """Turn in ~20 deg steps until YOLO sees the OPEN DOOR, then centre it. True = facing it."""
    d = read_door()
    if d is None or time.time() - d["done"] > 5.0:
        print("\n  (door_watch.py is not running -> no turn-and-look)"); return None
    if side is None:
        side = "right"
    if mem is not None:                                   # where YOLO saw it during the circle
        pose = read_pose()
        if pose is not None:
            side = "right" if heading_error_deg(pose, frame, mem["target_slam"]) > 0 else "left"
    print(f"\n=== 4b. TURN AND LOOK: turning {side} in ~{SEARCH_DEG_STEP} deg steps until YOLO sees the OPEN DOOR ===")
    if mem is not None:
        print(f"  (YOLO saw it {mem['seen']} times during the circle -> {side} is the shorter way)")
    turned, steps, switched = 0, 0, False
    t_ref = time.time()
    while True:
        d = None
        for _look in range(LOOKS_PER_STOP):              # pictures taken AFTER the drone stopped
            d = door_after(t_ref + 0.2)
            if d is None or d["found"]:
                break
            t_ref = d["t"]                                # next look: a NEWER picture
        if d is None:
            print("  no new picture result from door_watch.py -> stopped"); return None
        if d["found"]:
            print(f"  OPEN DOOR seen ({d['label']} {d['score']:.2f}, {d['angle']:+.0f} deg) after {steps} turns -> centring it")
            ok = yolo_center(False, d["angle"])
            if ok:
                o = dict(status="YOLO_OPEN_DOOR", method="turn and look (YOLO)", center_slam=None,
                         yolo_score=d["score"], turned_deg=turned, open_width_m=None)
                save_result(o, summary)
                print("The drone is HOVERING, facing the OPEN DOOR (found by YOLO). (Next: approach.)")
                if APPROACH:
                    if PRE_SLIDE_N > 0:
                        pre_slide()                     # slide right first (far from the door), face it again
                    r = approach_door()
                    if r == "through":                  # already through door 1
                        through_rest()                  # still do the blind pushes (fewer) + breadcrumbs
                    elif r and THROUGH:
                        through_door()
                return True
            print("  lost the door while centring -> looking on")
        if steps >= SEARCH_MAX_STEPS:
            print(f"  no open door seen after {steps} turns -> HOVERING"); return False
        if FIRST_LIMIT and not switched and steps >= FIRST_LIMIT:
            other = "left" if side == "right" else "right"
            print(f"  door not found within ~{steps * SEARCH_DEG_STEP} deg {side} (it should have been near) "
                  f"-> turning back and searching {other}")
            for _ in range(steps):
                slow_turn(other)                        # small nudges, not one big swipe
            side, switched = other, True
        slow_turn(side)                                 # small nudges, SLAM checked before each
        turned += SEARCH_DEG_STEP; steps += 1
        if steps % 3 == 0:
            print(f"  turn {steps}/{SEARCH_MAX_STEPS}: no open door yet")
        time.sleep(FACE_SETTLE_S)                         # video arrives late through phone/OBS
        t_ref = time.time()


SIZE_RATIO_MIN = 0.60   # a box under 60% of the followed door's width = something far behind it
SIZE_MIN_W     = 0.12   # ... only once the followed door is at least 12% wide
SIZE_COST      = 0.5    # 1% of width difference counts like 0.5 deg of angle difference


def too_small(w, follow_w):
    return follow_w >= SIZE_MIN_W and w < SIZE_RATIO_MIN * follow_w


def room2_ahead():
    """Step 55: room 2's wardrobe or bed seen AHEAD and FAR (through the doors) in the newest picture -> its name."""
    try:
        rest = open(DOOR_OBJECTS).readline().strip().partition(";")[2]
        for c in rest.split("|"):
            p = c.split(",")
            if p[0] in ("wardrobe", "bed") and float(p[1]) >= 0.45 and abs(float(p[2])) <= 20 \
                    and float(p[3]) <= 0.30:
                return p[0]
    except (OSError, ValueError, IndexError):
        pass
    return None


def side_furniture(seq, door_ang, door_w=0.0):
    """27o: the biggest closet-like box BESIDE the door in this picture -> ('left'/'right', word, width), or None."""
    try:
        head, _, rest = open(DOOR_OBJECTS).readline().strip().partition(";")
        if int(head) != int(seq) or not rest:
            return None
        best = None
        hfov = 2 * math.degrees(math.atan(CAM_W_PX / 2.0 / CAM_FX_PX))
        half = door_w * hfov / 2.0 + 3.0                 # the door box +-3 deg
        for c in rest.split("|"):
            p = c.split(",")
            word, sc, ang, w = p[0], float(p[1]), float(p[2]), float(p[3])
            if abs(ang - door_ang) <= half:
                continue                                 # seen THROUGH the door (room 2's wardrobe) = the goal, not in the way
            if word in SIDE_WORDS and sc >= SIDE_MIN_SCORE and w >= SIDE_MIN_W \
                    and abs(ang - door_ang) >= SIDE_MIN_DEG and (best is None or w > best[2]):
                best = ("left" if ang < door_ang else "right", word, w)
        return best
    except (OSError, ValueError, IndexError):
        return None


def side_still_close(away):
    """29a: the closet left the picture - slide again ONLY if SLAM still sees MORE close points on the closet side
    than on the other side (sometimes 3 slides are already enough -> then no extra slide)."""
    nr = read_near()
    if nr is None:
        return False                                     # no SLAM -> do not guess, no extra slide
    left, _mid, right = nr
    closet, other = (left, right) if away == "right" else (right, left)
    ok = closet >= SIDE_EXTRA_MIN and closet > SIDE_EXTRA_RATIO * max(other, 1)
    print(f"     (closet out of the picture - SLAM near: closet side {closet}, other side {other} -> "
          f"{'still close, slide again' if ok else 'far enough, no extra slide'})")
    return ok


def approach_door():
    """Fly toward the door YOLO sees in the middle of the picture, camera only. True = close to it."""
    print("\n=== 6. APPROACH: forward toward the OPEN DOOR, keeping it in the middle (camera only) ===")
    print(f"  stops when the door frame is {APPROACH_STOP_W*100:.0f}% wide or {APPROACH_STOP_H*100:.0f}% tall, or after "
          f"{APPROACH_MAX_PUSHES} pushes, or if YOLO loses the door  (Ctrl+C = stop, take over)")
    pushes, misses, close_run, relooks, slides = 0, 0, 0, 0, 0
    side_away, side_left_over = None, 0               # keep sliding away a bit after the closet leaves the picture
    last_ang = 0.0     # step 5 just CENTRED the door -> it is in the middle: follow the door boxes there
                       # from the FIRST picture (door boxed at 0.21-0.25, just under 0.25 -> it stopped at once)
    follow_w = 0.0                                      # how wide the followed door box was
    peak_fw, near_blocks = 0.0, 0                       # widest door 1 so far; 'frame ahead' steps in a row
    last_fw = 0.0                                       # how wide the door was in the last good picture
    t_ref = time.time()
    while True:
        d = door_after(t_ref + 0.2)
        if d is None:
            # the laptop FROZE for 2-4 s (SLAM "SLOW FRAME 3853 ms", door_watch "all 4807 ms")
            # -> one late picture stopped the whole mission. Now: wait longer once before giving up.
            print(f"  door_watch.py is SLOW (computer busy?) - waiting up to {YOLO_SLOW_WAIT_S:.0f} s more, hovering")
            d = door_after(t_ref + 0.2, timeout=YOLO_SLOW_WAIT_S)
        if d is None:
            print("  no new picture result from door_watch.py -> STOP, hovering"); return False
        big = (d["found"] and d["w"] >= BIG_NEAR_W and abs(d["angle"]) <= BIG_NEAR_DEG)
        if big and not APPROACH_USE_CLOSE and abs(d["angle"]) > APPROACH_CLOSE_DEG \
                and abs(last_ang) <= APPROACH_CLOSE_DEG:
            print(f"     (big box {d['w']*100:.0f}% wide at {d['angle']:+.0f} deg = one SIDE of the door frame "
                  f"- NOT turning to it)")
            d = dict(d, found=0); big = False
        if big:
            # while it follows the FAR wardrobe (8-15% wide), the NEAR door shows up
            # as a BIG 'hallway' box (47-55% wide) at +20..+25 deg. That big box = we are CLOSE to a door:
            # do not ignore it as a 'jump' -> it counts for the 'close' stop (2 pictures in a row).
            print(f"     (BIG door box {d['w'] * 100:.0f}% wide at {d['angle']:+.0f} deg = a door is CLOSE)")
        if last_ang is not None and not big:
            # FOLLOW the door already found: of all open-word boxes in this picture (also weak
            # ones, score >= 0.12) take the one NEAREST to where the door was. Real flight, far door
            # closed: the doorway was still boxed at 0.11-0.21 while the strongest box jumped to the
            # open door leaf or the wall.
            near = [c for c in read_cands(d["seq"]) if abs(c["angle"] - last_ang) <= APPROACH_JUMP_DEG
                    and not too_small(c["w"], follow_w)]          # not the far wardrobe
            if near:
                # nearest in angle AND in size (door 1 stays as wide or grows; the far wardrobe
                # behind it is half as wide, even when it is only 3 deg away)
                c = min(near, key=lambda c: abs(c["angle"] - last_ang)
                        + (SIZE_COST * abs(c["w"] - follow_w) * 100 if follow_w else 0.0))
                same = d["found"] and abs(d["angle"] - c["angle"]) < 1.0
                if not same:
                    print(f"     (following the door: {c['label']} {c['score']:.2f} at {c['angle']:+.0f} deg"
                          + (f", not the stronger box at {d['angle']:+.0f} deg" if d["found"] else "") + ")")
                    d = dict(d, found=1, angle=c["angle"], w=c["w"], fw=c["w"], fh=c["h"],
                             label=c["label"], score=c["score"])
        if d["found"] and not big and too_small(d["w"], follow_w):
            # much SMALLER than the door we follow = something far behind it (the wardrobe)
            print(f"     (box {d['w'] * 100:.0f}% wide is much smaller than the door ({follow_w * 100:.0f}%) "
                  f"- something far behind it, ignored)")
            d = dict(d, found=0)
        if d["found"] and last_ang is not None and not big and abs(d["angle"] - last_ang) > APPROACH_JUMP_DEG:
            # in the doorway YOLO boxed the WALL on the left (-27 deg, blue box)
            # while the door had been at +5 deg -> a box that JUMPS sideways is not the door.
            print(f"     (box jumped from {last_ang:+.0f} to {d['angle']:+.0f} deg - not the door, ignored)")
            d = dict(d, found=0)
        if not d["found"]:
            misses += 1
            print(f"  door not seen in this picture ({misses}/{APPROACH_MISSES})")
            if misses >= APPROACH_MISSES:
                if not APPROACH_USE_CLOSE and (last_fw >= LOST_CLOSE_W or pushes >= APPROACH_PASSED_PUSHES):
                    print(f"  YOLO lost the door after {pushes} pushes (last box {last_fw*100:.0f}% wide) "
                          f"-> the drone is IN door 1 -> {THROUGH_REST_PUSHES} blind pushes")
                    LIVE["last_fw"] = last_fw                    # how close door 1 was when it was lost
                    return "through"
                if not APPROACH_USE_CLOSE and relooks < APPROACH_RELOOK:
                    relooks += 1
                    print(f"  YOLO lost the door while still far ({pushes} pushes) -> look again ({relooks}/{APPROACH_RELOOK})")
                    if relook(last_ang):
                        misses = 0; t_ref = time.time(); continue
                if last_fw >= LOST_CLOSE_W:
                    print(f"  YOLO lost the door while it was already big ({last_fw*100:.0f}% wide): very close, "
                          "the whole door is not in the picture any more -> STOP here (close to the door)")
                    return True
                # the door was lost while still FAR (16% wide, ~3 m) and the
                # drone then flew 25 pushes BLIND. Lost while far = NOT close -> hover, never go through.
                r2 = room2_ahead()
                if pushes >= APPROACH_PASSED_PUSHES or (pushes >= 4 and r2):
                    # the approach followed the FAR door (room 2's door, behind door 1 at
                    # the same angle), so door 1 never looked big: after 10 pushes it was already at room 2's
                    # door when YOLO lost the 'far' door. Many pushes = door 1 is behind -> do NOT stop.
                    print(f"  YOLO lost the door after {pushes} pushes"
                          + (f", and room 2's {r2} is seen ahead" if r2 else "")
                          + " -> already THROUGH door 1 -> " + str(THROUGH_REST_PUSHES) + " blind pushes, then the bed")
                    return "through"
                print(f"  YOLO lost the door while it was still FAR ({last_fw*100:.0f}% wide) -> STOP, hovering. "
                      "NOT going through. Take over on the phone."); return False
            t_ref = d["t"]; continue
        misses = 0
        if not big and abs(d["angle"]) <= 5.0:          # door in the MIDDLE -> remember this heading
            q = track_pose()
            if q is not None:
                GOOD_HEAD["deg"], GOOD_HEAD["map"] = q[2], q[3]   # door within 5 deg of the middle
        if not big:                                     # a big near box does not change what we follow
            last_ang = d["angle"]
            follow_w = d["w"]                           # and how wide it was
        fw, fh = max(d["w"], d["fw"]), d["fh"]
        # a weak, HUGE "hallway" box (wardrobe + doorway, 59% wide) was taken
        # as the door frame when the doorway itself was only 14% wide -> it stopped ~2.5 m away.
        # A real door frame is at most ~3x as wide as the box YOLO chose -> bigger boxes are ignored.
        if d["fw"] > FRAME_MAX_RATIO * d["w"]:
            print(f"     (ignoring a too-big box: {d['fw']*100:.0f}% wide around a {d['w']*100:.0f}% doorway)")
            fw, fh = d["w"], 0.0
        last_fw = max(d["w"], d["fw"])   # RAW size (a 'too big' box ignored above may be the near door frame)
        if abs(d["angle"]) <= APPROACH_CLOSE_DEG:
            peak_fw = max(peak_fw, last_fw)              # how close door 1 has been (in the middle)
        dist = DOOR_WIDTH_M * CAM_FX_PX / max(fw * CAM_W_PX, 1.0)
        print(f"  door frame {fw*100:3.0f}% wide {fh*100:3.0f}% tall (~{dist:.1f} m), {d['angle']:+4.0f} deg  "
              f"({d['label']} {d['score']:.2f})")
        remember_room2(d, fw)                           # room 2's things seen THROUGH door 1 -> remember
        if (fw >= APPROACH_STOP_W or (fh >= APPROACH_STOP_H and fw >= APPROACH_TALL_MIN_W)) and \
                abs(d["angle"]) > APPROACH_CLOSE_DEG:
            # a 52% 'hallway' box at +22 deg (seen in many flights) was taken as 'close' -> the 30
            # pushes started ~1 m early and ended BEFORE door 2, beside it. 'Close' now only with the door in the middle.
            print(f"     (close, but the door is at {d['angle']:+.0f} deg - centre it first)")
            close_run = 0
        elif fw >= APPROACH_STOP_W or (fh >= APPROACH_STOP_H and fw >= APPROACH_TALL_MIN_W):   # step 48h
            close_run += 1
            if close_run < APPROACH_CLOSE_N:
                print(f"  (looks close - checking one more picture before stopping)")
                t_ref = d["t"]; continue
        else:
            close_run = 0
        if not APPROACH_USE_CLOSE:
            close_run = 0                               # size never stops the approach
        if close_run >= APPROACH_CLOSE_N:
            print(f"  -> CLOSE TO THE DOOR (frame {fw*100:.0f}% wide, {fh*100:.0f}% tall) after {pushes} pushes. "
                  f"HOVERING.")
            LIVE["door_m"] = dist                       # how far door 1 still is
            return True
        tol = APPROACH_NEAR_TOL if (not APPROACH_USE_CLOSE and pushes >= APPROACH_NEAR_STEPS) else APPROACH_TOL_DEG
        if abs(d["angle"]) > tol:                       # first turn so the door is in the middle again
            right = d["angle"] > 0
            n = 2 if abs(d["angle"]) > 15 else 1
            for _k in range(n):
                (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
                time.sleep(0.25)
        else:
            if pushes >= APPROACH_MAX_PUSHES:
                print(f"  {pushes} pushes done (safety limit) -> STOP, hovering"); return False
            k = min(approach_swipes(fw), APPROACH_MAX_K)        # max 2 swipes per step
            if peak_fw >= APPROACH_ONE_AFTER_W:
                if fw < peak_fw - 0.10:
                    print(f"     (door 1 was already {peak_fw*100:.0f}% wide - this {fw*100:.0f}% box is the hallway "
                          f"BEHIND it, not far -> one small push only)")
                k = 1                                   # door 1 was close -> one swipe at a time
            # SLAM must be tracking before a push (lost = it hovers and waits for SLAM to come back)
            nr = read_near()
            if nr is None:
                print(f"     (SLAM not tracking - hovering up to {APPROACH_SLAM_WAIT_S:.0f} s for it to come back)")
                t0 = time.time()
                while nr is None and time.time() - t0 < APPROACH_SLAM_WAIT_S:
                    time.sleep(0.3); nr = read_near()
                print("     (SLAM is back)" if nr is not None else "     (SLAM still lost - ONE small push only)")
                if nr is None:
                    k = 1
            if nr is not None and nr[1] >= APPROACH_NEAR_C and near_blocks < APPROACH_NEAR_MAX:
                near_blocks += 1
                print(f"     (SLAM: something right AHEAD (nearC={nr[1]}) = door 1's frame? -> NO push, "
                      f"centre the door again ({near_blocks}/{APPROACH_NEAR_MAX}))")
                time.sleep(APPROACH_WAIT_S); t_ref = time.time(); continue
            if near_blocks >= APPROACH_NEAR_MAX:
                k = 1
            near_blocks = 0
            if pushes < APPROACH_SLOW_STEPS and k > APPROACH_SLOW_K:
                k = APPROACH_SLOW_K                     # slow start - the circle may end close to door 1
            if not APPROACH_USE_CLOSE and pushes >= APPROACH_NEAR_STEPS and k > APPROACH_NEAR_K:
                k = APPROACH_NEAR_K                     # near the frame -> small pushes, no hitting it
            if SIDE_GUARD and PRE_SLIDE_N == 0 and slides < SIDE_MAX_SLIDES:   # no slides near door 1
                sd = side_furniture(d["seq"], d["angle"], d["w"])
                if sd:
                    slides += 1
                    away = "right" if sd[0] == "left" else "left"
                    side_away, side_left_over = away, SIDE_AFTER_SLIDES
                    print(f"     ({sd[1]} {sd[2]*100:.0f}% wide on the {sd[0]} beside the door -> slide {away} "
                          f"({slides}/{SIDE_MAX_SLIDES}))")
                    (dc.move_right if away == "right" else dc.move_left)(MORE_SLIDE_S); time.sleep(0.5)
                elif side_away is not None and side_left_over > 0 and side_still_close(side_away):
                    # the closet leaves the picture while the drone is still BESIDE it (it went
                    # 3 slides, then nearly hit door 1's frame). It is still there -> keep sliding away a bit more.
                    slides += 1
                    side_left_over -= 1
                    print(f"     (the closet is out of the picture but still beside the drone -> slide {side_away} "
                          f"again ({slides}/{SIDE_MAX_SLIDES}, {side_left_over} extra left))")
                    (dc.move_right if side_away == "right" else dc.move_left)(MORE_SLIDE_S); time.sleep(0.5)
            for _s in range(k):
                dc.forward(APPROACH_PUSH_S)
                if k > 1:
                    time.sleep(0.4)                     # a short pause between the swipes (smoother for SLAM)
            pushes += 1
            print(f"     forward x{k}")
            time.sleep(APPROACH_WAIT_S - FACE_SETTLE_S)  # hover longer after a push
        time.sleep(FACE_SETTLE_S)                          # video arrives late through phone/OBS
        t_ref = time.time()


def relook(ang):
    """27n: the door was lost while still far. Small turn left, look; small turn right twice, look; back.
    True = a door box seen again near the old angle (the drone faces it)."""
    for turn, n in (("left", 1), ("right", 2)):
        for _ in range(n):
            (dc.rotate_left if turn == "left" else dc.rotate_right)(YAW_NUDGE_S)
            time.sleep(FACE_SETTLE_S)
        d = door_after(time.time() + 0.2)
        if d is not None and d["found"] and abs(d["angle"]) <= APPROACH_JUMP_DEG:
            print(f"     door seen again at {d['angle']:+.0f} deg ({d['label']} {d['score']:.2f})")
            return True
    dc.rotate_left(YAW_NUDGE_S); time.sleep(FACE_SETTLE_S)   # back to the old direction
    print("     not seen again")
    return False


LIVE = dict(close=0, slides=0)
PUSH_M = 0.20          # one push ~20 cm
LIVE_PAST_DOOR = 3     # watch only 3 pushes after passing door 1


def live_check(i):
    """Step 49b, before one push: the bed/desk seen -> small turn TOWARD it (the line to it goes through the
    door opening) but KEEP pushing; stop only when the bed is close (>= 50% wide). SLAM sees something close
    twice -> slide to the free side (2x), still close -> stop. Returns None (push), 'bed_close' or 'close'."""
    b = bed_seen()
    if b is not None:
        if b["w"] >= BED_CLOSE_W:
            print(f"  -> the {b['word']} is CLOSE ({b['w'] * 100:.0f}% wide) after {i} pushes = middle of room 2 -> stop")
            return "bed_close"
        if abs(b["angle"]) > 8:
            n = min(int(abs(b["angle"]) / DEG_PER_NUDGE), 3)
            print(f"     camera: {b['word']} {b['score']:.2f} at {b['angle']:+.0f} deg -> small turn "
                  f"{'right' if b['angle'] > 0 else 'left'} toward it, keep pushing")
            for _ in range(n):
                (dc.rotate_right if b["angle"] > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
        else:
            print(f"     camera: {b['word']} {b['score']:.2f} straight ahead ({b['w'] * 100:.0f}% wide), keep pushing")
    nr = read_near()
    if nr is not None and nr[1] >= LIVE_CLOSE:
        LIVE["close"] += 1
        print(f"     SLAM: something close ahead (nearC={nr[1]}) ({LIVE['close']}/2)")
        if LIVE["close"] >= 2:
            if LIVE["slides"] >= 2:
                print(f"  -> still close after 2 slides ({i} pushes) -> stop pushing, look for the bed"); return "close"
            go_left = nr[0] <= nr[2]
            LIVE["slides"] += 1; LIVE["close"] = 0
            print(f"     -> slide {'LEFT' if go_left else 'RIGHT'} ({LIVE['slides']}/2)")
            (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S); time.sleep(0.8)
    else:
        LIVE["close"] = 0
    return None


def through_door():
    """Step 37: from ~1 m in front of the door, fly THROUGH it (camera-centred first, then straight)."""
    print("\n=== 7. THROUGH THE DOOR: centre once more, then straight forward into the next room ===")
    # 1) last centring while YOLO still sees the doorway (up to 6 small turns)
    t_ref = time.time()
    for _ in range(6):
        d = door_after(t_ref + 0.2)
        if d is None or not d["found"] or abs(d["angle"]) > 15.0:
            # very close, YOLO may box a WALL far to the side (-27 deg in a real flight): never follow it
            print("  (YOLO does not see the doorway in front any more - too close: going on straight)"); break
        if abs(d["angle"]) <= THROUGH_TOL_DEG:
            print(f"  doorway in the middle ({d['angle']:+.0f} deg)"); break
        right = d["angle"] > 0
        print(f"  doorway at {d['angle']:+.0f} deg -> small turn {'right' if right else 'left'}")
        (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
        time.sleep(FACE_SETTLE_S)
        t_ref = time.time()
    # 2) countdown: last chance to cancel
    for k in (3, 2, 1):
        print(f"  flying THROUGH in {k}...  (Ctrl+C = cancel, the drone hovers)")
        time.sleep(1.0)
    # 3) straight pushes; if YOLO still sees the doorway clearly off-centre, correct first
    early = None                                        # why the pushes stopped early (None = all 25)
    LIVE["close"] = LIVE["slides"] = 0
    # the camera starts watching only AFTER door 1 is behind the drone (then the bed of room 1 is
    # behind it and cannot be seen). Door 1 ~1.5 m away -> ~8 pushes to it + 3 more = from push 11.
    live_from = max(LIVE_FROM, int(round(LIVE.get("door_m", 1.6) / PUSH_M)) + LIVE_PAST_DOOR)
    if LIVE_PUSHES:
        print(f"  (door 1 about {LIVE.get('door_m', 1.6):.1f} m away -> pushes 1-{live_from} blind, "
              f"then the camera watches: door 1 and room 1 are behind the drone by then)")
    track_start()                                       # from here every push is remembered
    n_push = THROUGH_PUSHES                             # ALWAYS 30 (worked), no estimate
    for i in range(n_push):
        if LIVE_PUSHES and i >= live_from:              # LIVE camera + SLAM during the pushes (no door search)
            r = live_check(i)
            if r == "close":
                early = "close"; break
            if r == "bed_close":
                early = "bed"; break
        d = read_door()
        if d is not None and d["found"] and time.time() - d["done"] < 2.0 and 8.0 < abs(d["angle"]) <= 15.0:
            right = d["angle"] > 0
            (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
            time.sleep(0.4)
        dc.forward(THROUGH_PUSH_S)
        print(f"  push {i + 1}/{n_push}")
        time.sleep(0.6)
    if early is None:
        print(f"  -> {n_push} pushes done.")
    after_pushes(early)


# ---- YOLO lost door 1 AFTER passing it (pictures 365-377) -> "already through" skipped
# ALL blind pushes and the breadcrumbs, so the drone went to door 2 with the bed-follow turn (+63 deg) and hit
# door 2's right frame. Now: the drone is IN door 1, so do the rest of the 30 (about 20) blind pushes.
THROUGH_REST_PUSHES = 23   # 13 blind + 10 looking for room 2
FRAME_FROM         = 0       # it hit door 1's FRAME at the start of the pushes -> check from push 1
FRAME_SIDE_CLOSE   = 600     # one side this close and 1.5x the other = a frame post -> slide away
FRAME_SLIDES_MAX   = 4
DOOR_NUDGE_IN_PUSHES = True   # small turn toward door 1 during the pushes is BACK (like 27v)
HOLD_DURING_PUSHES = False # heading hold only BEFORE the pushes. During them it is off - holding the door-1
#                            direction took it past door 2 into the hallway wall


GOOD_HEAD = dict(deg=None, map=None)
HEAD_SIGN = [1]          # +1: heading grows when turning right (checked on the first nudge)


def head_diff():
    """degrees to turn to the remembered door heading (+ = right), or None (no heading / SLAM lost / new map)."""
    q = track_pose()
    if q is None or GOOD_HEAD["deg"] is None or q[3] != GOOD_HEAD["map"]:
        return None
    return HEAD_SIGN[0] * _wrap(GOOD_HEAD["deg"] - q[2])


def hold_heading(tol, max_n, why):
    """27p: turn back to the heading the door had when it was in the middle."""
    for n in range(max_n):
        a = head_diff()
        if a is None:
            print(f"  ({why}: no SLAM heading - going on without it)"); return
        if abs(a) <= tol:
            if n:
                print(f"  ({why}: facing the door direction again, {a:+.0f} deg)")
            return
        (dc.rotate_right if a > 0 else dc.rotate_left)(YAW_NUDGE_S)
        time.sleep(FACE_SETTLE_S)
        b = head_diff()
        if b is not None and abs(b) > abs(a) + 1.0:       # turned the wrong way -> the sign is the other way
            HEAD_SIGN[0] = -HEAD_SIGN[0]
            print("  (heading sign flipped)")
        print(f"  ({why}: {a:+.0f} deg off the door direction -> small turn {'right' if a > 0 else 'left'})")


# ---- the 30 blind pushes ended OUTSIDE door 2 (in the hallway), so "continue forward"
# went the wrong way and the bed was only seen far (6% wide). Door 2 is ~25-30 deg to the RIGHT of the door-1
# direction. Now: from push 11 the camera watches for ROOM 2 on the right (bed, wardrobe, chair...). When it sees
# it, the drone TURNS to door 2's opening (checking with the camera after every few small turns, not by counting),
# and the remaining pushes go straight through door 2 (frame check still on).
R2_FROM        = 13      # look for room 2 from push 14
R2_WORDS       = ("bed", "wardrobe", "chair", "cabinet", "dresser", "table", "lamp", "shelf", "couch", "sofa")
R2_MIN_SCORE   = 0.15
R2_MIN_DEG     = -8.0    # room 2 is on the RIGHT: only things from about straight (-8) ...
R2_MAX_DEG     = 45.0    # ... to +45 deg count (the radiator / closed door on the LEFT never count)
R2_FACE_TOL    = 6.0     # door 2's middle within this angle = facing it
R2_FACE_TRIES  = 8


def room2_boxes():
    """Room-2 things in the NEWEST picture on the right: list of (word, score, angle, width), plus its seq."""
    d = door_after(time.time() + 0.2)
    if d is None:
        return [], None
    try:
        head, _, rest = open(DOOR_OBJECTS).readline().strip().partition(";")
        if int(head) != int(d["seq"]) or not rest:
            return [], d["seq"]
        out = []
        for c in rest.split("|"):
            p = c.split(",")
            b = (p[0], float(p[1]), float(p[2]), float(p[3]))
            if b[0] in R2_WORDS and b[1] >= R2_MIN_SCORE and R2_MIN_DEG <= b[2] <= R2_MAX_DEG:
                out.append(b)
        return out, d["seq"]
    except (OSError, ValueError, IndexError):
        return [], d["seq"]


def door2_aim(boxes, seq):
    """Angle of door 2's opening: an open-door box around room 2's things, else the middle of all of them."""
    hfov = 2 * math.degrees(math.atan(CAM_W_PX / 2.0 / CAM_FX_PX))
    if not boxes:
        return None, ""
    lo = min(b[2] - b[3] * hfov / 2 for b in boxes)
    hi = max(b[2] + b[3] * hfov / 2 for b in boxes)
    best = None
    for c in read_cands(seq):
        if c["label"] == "closed door" or c["w"] < 0.20 or c["w"] >= 0.70:
            continue
        half = c["w"] * hfov / 2 + 4.0
        if any(abs(c["angle"] - b[2]) <= half for b in boxes) and (best is None or c["w"] < best["w"]):
            best = c
    if best is not None:
        return best["angle"], f"door 2's box ({best['label']} {best['w']*100:.0f}% wide)"
    if len(boxes) >= 2:
        return (lo + hi) / 2, f"the middle of room 2's things ({len(boxes)}: {lo:+.0f}..{hi:+.0f} deg)"
    return boxes[0][2] * 0.6, f"{boxes[0][0]} ({boxes[0][2]:+.0f} deg), 60% of the way"


def face_door2(i, first=None):
    """Turn (small turns, camera check after each round) until door 2's opening is in the middle.
    29e: returns True if it turned (or is already facing door 2), False if it did nothing."""
    turned = False
    for t in range(R2_FACE_TRIES):
        if t == 0 and first is not None:
            boxes, seq = first                           # use the picture that SAW room 2 -
        else:                                            # a second picture often misses it (YOLO flickers)
            boxes, seq = room2_boxes()
        ang, what = door2_aim(boxes, seq)
        if ang is None:
            print(f"     (room 2 not seen any more - going on with this direction)"); return turned
        if abs(ang) <= R2_FACE_TOL:
            print(f"     facing {what} ({ang:+.0f} deg) -> straight on"); return True
        turned = True
        n = max(1, min(int(abs(ang) / DEG_PER_NUDGE), 4))
        print(f"     {what} at {ang:+.0f} deg -> {n} small turn(s) {'right' if ang > 0 else 'left'}")
        for _ in range(n):
            (dc.rotate_right if ang > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
        time.sleep(FACE_SETTLE_S)
    print("     (still not centred after 8 rounds - going on)")
    return turned


# ---- room 2's things are already seen THROUGH door 1 during the approach. Keep following door 1 (no
# slides), but REMEMBER where room 2's things are (SLAM heading). After door 1: start looking for room 2 after
# fewer or more pushes depending on how close door 1 was when YOLO lost it (it ends in a different place every
# run), and first turn toward the remembered direction.
R2_MEMORY = dict(head=None, map=None, n=0, label="")
R2_MEM_MIN_SEEN = 2          # seen through door 1 in at least 2 pictures -> trusted
R2_PUSHES_NEAR = 4           # door 1 was lost while BIG (>= 55% wide, the drone is in it) -> look after 4 pushes
R2_PUSHES_FAR = 13           # door 1 lost while small (<= 20% wide) -> after 13 pushes (as before)


def remember_room2(d, fw):
    """room 2's furniture INSIDE door 1's box (seen through the doorway) -> remember its SLAM heading"""
    q = track_pose()
    if q is None or not d.get("found"):
        return
    try:
        head, _, rest = open(DOOR_OBJECTS).readline().strip().partition(";")
        if int(head) != int(d["seq"]) or not rest:
            return
    except (OSError, ValueError):
        return
    hfov = 2 * math.degrees(math.atan(CAM_W_PX / 2.0 / CAM_FX_PX))
    half = max(fw, d["w"]) * hfov / 2.0                 # door 1's box, in degrees each side of its middle
    for c in rest.split("|"):
        p = c.split(",")
        try:
            word, score, ang, w = p[0], float(p[1]), float(p[2]), float(p[3])
        except (ValueError, IndexError):
            continue
        if word in R2_WORDS and score >= R2_MIN_SCORE and abs(ang - d["angle"]) <= half and w < max(fw, d["w"]):
            heading = q[2] + ang / HEAD_SIGN[0]
            if R2_MEMORY["head"] is None or R2_MEMORY["map"] != q[3]:
                R2_MEMORY.update(head=heading, map=q[3], n=1, label=word)
            else:                                       # running average of the direction
                k = R2_MEMORY["n"]
                R2_MEMORY["head"] = R2_MEMORY["head"] + _wrap(heading - R2_MEMORY["head"]) / (k + 1)
                R2_MEMORY["n"] = k + 1
            if R2_MEMORY["n"] in (1, R2_MEM_MIN_SEEN):
                print(f"     (room 2's {word} seen THROUGH door 1 at {ang:+.0f} deg -> remembered "
                      f"({R2_MEMORY['n']}x))")
            return


def r2_start_push():
    """after how many blind pushes to look for room 2: door 1 BIG when lost = in it -> early; small -> later"""
    fw = LIVE.get("last_fw")
    if fw is None:
        n = R2_FROM
    else:
        t = min(1.0, max(0.0, (fw - 0.20) / (0.55 - 0.20)))   # 0 = far (20%), 1 = in the door (55%)
        n = int(round(R2_PUSHES_FAR + t * (R2_PUSHES_NEAR - R2_PUSHES_FAR)))
    mem = (f"room 2's {R2_MEMORY['label']} remembered ({R2_MEMORY['n']}x)" if R2_MEMORY["n"] >= R2_MEM_MIN_SEEN
           else "nothing remembered")
    if R2_MEMORY["n"] < R2_MEM_MIN_SEEN:
        R2_MEMORY["head"] = None
    print(f"  (door 1 was {fw*100:.0f}% wide when lost -> look for room 2 from push {n + 1}; {mem})"
          if fw is not None else f"  (look for room 2 from push {n + 1}; {mem})")
    return n


def turn_to_room2_memory():
    """turn (small nudges) toward the remembered room-2 direction"""
    q = track_pose()
    if q is None or q[3] != R2_MEMORY["map"]:
        print("     (SLAM lost / new map - the remembered direction cannot be used)"); return
    a = HEAD_SIGN[0] * _wrap(R2_MEMORY["head"] - q[2])
    print(f"     turning toward room 2's {R2_MEMORY['label']} (remembered through door 1): {a:+.0f} deg")
    for _ in range(8):
        q = track_pose()
        if q is None:
            return
        a = HEAD_SIGN[0] * _wrap(R2_MEMORY["head"] - q[2])
        if abs(a) <= 6:
            print(f"     facing it ({a:+.0f} deg)"); return
        (dc.rotate_right if a > 0 else dc.rotate_left)(YAW_NUDGE_S)
        time.sleep(0.4)


def through_rest():
    print(f"\n=== 7b. ALREADY IN DOOR 1: {THROUGH_REST_PUSHES} blind pushes straight on (across the hallway) ===")
    if HOLD_HEADING:
        hold_heading(HOLD_TOL_DEG, HOLD_MAX_NUDGES, "before the pushes")
    track_start()                                       # breadcrumbs for the way back
    fslides = 0
    r2_done = False
    r2_from = r2_start_push()                            # depends on how close door 1 was (not a fixed 13)
    for i in range(THROUGH_REST_PUSHES):
        if not r2_done and i == r2_from and R2_MEMORY["head"] is not None:
            # the drone is past door 1 now - turn toward the room-2 things it saw THROUGH door 1
            turn_to_room2_memory()
        if not r2_done and i >= r2_from:
            boxes, _seq = room2_boxes()
            if boxes:
                names = ", ".join(f"{b[0]} {b[2]:+.0f}" for b in boxes[:4])
                print(f"  push {i + 1}: ROOM 2 seen on the right ({names}) -> turn to door 2's opening")
                if face_door2(i, first=(boxes, _seq)):
                    r2_done = True
                else:                                    # nothing done -> keep looking on the next pushes
                    print(f"     (no turn made - keep looking for room 2 on the next pushes)")
        if HOLD_HEADING and HOLD_DURING_PUSHES and i < 15 and head_diff() is not None:
            if abs(head_diff()) > HOLD_PUSH_DEG:
                hold_heading(HOLD_TOL_DEG, 3, f"push {i + 1}")
            dc.forward(THROUGH_PUSH_S)
            print(f"  push {i + 1}/{THROUGH_REST_PUSHES}")
            time.sleep(0.6)
            continue
        d = read_door()
        if DOOR_NUDGE_IN_PUSHES and d is not None and d["found"] and time.time() - d["done"] < 2.0 and 8.0 < abs(d["angle"]) <= 15.0:
            right = d["angle"] > 0
            (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
            time.sleep(0.4)
        if i >= FRAME_FROM and fslides < FRAME_SLIDES_MAX:
            # it hit door 2's RIGHT frame during these pushes -> SLAM sees one side
            # close (a frame post) -> slide away from it before the push
            nr = read_near()
            if nr is not None:
                left, _mid, right = nr
                if max(left, right) >= FRAME_SIDE_CLOSE and max(left, right) >= 1.5 * max(1, min(left, right)):
                    go_left = right > left
                    fslides += 1
                    print(f"  push {i + 1}: door FRAME close on the {'RIGHT' if go_left else 'LEFT'} (left {left}, "
                          f"right {right}) -> slide {'LEFT' if go_left else 'RIGHT'} ({fslides}/{FRAME_SLIDES_MAX})")
                    (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S); time.sleep(0.6)
        dc.forward(THROUGH_PUSH_S)
        print(f"  push {i + 1}/{THROUGH_REST_PUSHES}")
        time.sleep(0.6)
    print(f"  -> {THROUGH_REST_PUSHES} pushes done.")
    after_pushes(None)


def after_pushes(early):
    """The 30 more pushes toward the bed, go to the bed, scan room 2."""
    track_mark_door2()                                  # the 30 pushes end about IN door 2
    if CONTINUE_FORWARD and early is None:              # stopped early -> no extra blind pushes
        continue_forward()
    if ROOM2_CIRCLE:
        if ROOM2_SCAN in ("spin", "rect", "tri", "loop", "corner1", "look"):
            if GO_TO_BED:
                go_to_bed()
            for k in range(BED_CLIMB_PUSHES):           # at the bed, climb a little before the scan
                print(f"  at the bed: climb up push {k + 1}/{BED_CLIMB_PUSHES}")
                dc.up(BED_CLIMB_S)
                time.sleep(0.8)
            {"look": room2_look, "corner1": room2_corner1, "loop": room2_loop, "tri": room2_tri,
             "rect": room2_rect}.get(ROOM2_SCAN, room2_spin)()
            print("  -> DONE. HOVERING - land it."); return
        if ROOM2_SCAN in ("turn", "small", "lines"):
            if GO_TO_BED:
                go_to_bed()
            if ROOM2_SCAN == "lines":
                room2_lines()
            else:
                room2_small_circle() if ROOM2_SCAN == "small" else room2_turn()
            if EXIT_ROOM2 and ROOM2_SCAN in ("small", "lines"):
                lines_exit() if ROOM2_SCAN == "lines" else exit_room2()   # lines -> turn-and-look exit
        else:
            room2_circle()
    print("  -> DONE. HOVERING - land it.")


# ---- CIRCLE in room 2 (the same circle as room 1, but no climb, no height question, and SMALLER,
# because room 2 is small). It turns toward the side where SLAM sees fewer close things.
ROOM2_CIRCLE   = True    # False = hover right after 'continue forward' (step 48c)
ROOM2_FWD_TIME = 0.28    # forward part of each circle step: the SAME as room 1 (0.28) -> the same circle as room 1
ROOM2_STEPS    = 72      # circle steps (~1 full turn, like room 1)


# ---- the circle started in a bad place (next to the bed) and hit it. Better:
# go forward toward the bed (the middle of the room; 'continue forward' stops when SLAM sees it close),
# then TURN IN PLACE one full turn to scan. No forward moves = nothing to hit, and ~45 s instead of ~2 min.
ROOM2_SCAN       = "look"   # bed 85% -> 15 pushes -> look left + right -> hover + message. "loop" = 29c: back to the LOOP (round end fixed). "corner1" = 29b: start + side 1 + corner 1 of the triangle, then back the same way. "loop" = 28x: "loop" = LONG LOOP. "tri" = 28o: "tri" = TRIANGLE (3 left corners). 28n: "rect" = RECTANGLE (4 x corner with tiny pushes + straight line). 28k: "spin" = turn around itself (small turn + tiny push), stop facing door 2
ROOM2_SCAN_28J   = "lines"  # "lines" = two straight lines (left, right) | "small" = the two-quarter scan
ROOM2_SCAN_28E   = "small"  # "small" = SMALL CIRCLE (turn + a little forward each step: SLAM sees depth)
#                   "turn" = one full turn in place (lost tracking in room 2) | "circle" = the big room-1 circle
ROOM2_SCAN_OLD   = "turn"   # "turn" = one full turn in place (safe, saves battery) | "circle" = the circle
ROOM2_TURN_STEPS = 100      # SMALLER turns (~3.5-4 deg each) -> ~1 full turn, SLAM keeps up
ROOM2_TURN_S     = 0.16     # one small turn (was 0.24: SLAM lost tracking while turning)
ROOM2_TURN_WAIT  = 0.9      # wait after each small turn so SLAM sees the new view
ROOM2_RECOVER    = 4        # SLAM lost -> turn BACK to where it knew the room (at most 4 times)


# ---- after the pushes, go to the BED (the middle of room 2) with the camera, THEN turn in place.
GO_TO_BED      = True     # False = turn in place right where the pushes ended
BED_CLIMB_PUSHES = 1     # at the bed, climb up this many pushes before the scan
BED_CLIMB_S    = 0.30     # one climb push (same as the climb at the start of the room-1 circle)
BED_MAX_PUSHES = 25       # 15 -> 25 so it can reach 85%. at most this many pushes toward the bed
TRI_BED_W      = 0.85     # 0.70 -> 0.85, closer to the bed. 29f: go forward to the bed first (70%), then the loop.  28w was 0.50: 28w: triangle scan starts EARLIER (bed 50% wide, not 70%) -> more room,
#                            corner 2 stays away from the wall where it got stuck (BED_CLOSE_W is not changed)
BED_CLOSE_W    = 0.70     # 0.50 stopped at the room-2 door -> go CLOSER: stop at 70% wide
BED_LOOK_STEPS = 8        # bed not in the picture: look for it in up to 8 x ~11 deg turns (right, then left)
BED_CLOSE_W_BLIND = 0.35  # SLAM lost (no obstacle check) -> stop earlier, at 35% wide
BED_FRAME_W    = 0.40     # 'close' while the bed is smaller than this = the door frame, not the bed
BED_SIDE_MAX   = 3        # slides beside the door frame while going to the bed
BED_ALSO       = ("sofa", "couch", "table")   # no "desk" - in the hallway the RADIATOR is "desk"   # step 48k: no "bed" box -> go to one of these instead
DOOR_OBJECTS   = os.path.join(os.path.dirname(STATUS_FILE), "door_objects.txt")   # written by the new door_watch.py


def bed_seen():
    """The bed box in the newest picture (score >= 0.20), or None. Needs the NEW door_watch.py."""
    d = door_after(time.time() + 0.2)
    if d is None:
        return None
    try:
        head, _, rest = open(DOOR_OBJECTS).readline().strip().partition(";")
        if int(head) != int(d["seq"]) or not rest:
            return None
        beds, others = [], []
        for c in rest.split("|"):
            p = c.split(",")
            b = dict(word=p[0], score=float(p[1]), angle=float(p[2]), w=float(p[3]), h=float(p[4]))
            if p[0] == "bed" and b["score"] >= 0.20:
                beds.append(b)
            elif p[0] in BED_ALSO and b["score"] >= 0.25:   # YOLO called your bed "desk" (0.34)
                others.append(b)
        pick = beds or others
        return max(pick, key=lambda b: b["w"] * b["h"]) if pick else None
    except (OSError, ValueError, IndexError):
        return None


def go_to_bed():
    print(f"\n=== 8b. GO TO THE BED (the middle of room 2) with the camera, then scan ===")
    time.sleep(FACE_SETTLE_S)
    b = bed_seen()
    if b is None:                                       # not in the picture: look right, then left
        for side, n in (("right", BED_LOOK_STEPS), ("left", 2 * BED_LOOK_STEPS)):
            for _ in range(n):
                for _ in range(4):
                    (dc.rotate_right if side == "right" else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
                time.sleep(FACE_SETTLE_S)
                b = bed_seen()
                if b is not None:
                    break
            if b is not None:
                break
    if b is None:
        print("  no bed seen -> scanning from here"); return
    print(f"  bed seen ({b['word']} {b['score']:.2f} at {b['angle']:+.0f} deg) -> going to it")
    for _ in range(6):                                  # FACE it before the 1st push (no push toward the frame)
        if b is None or abs(b["angle"]) <= 10:
            break
        print(f"  turning {'right' if b['angle'] > 0 else 'left'} to face it ({b['angle']:+.0f} deg), no push yet")
        for _ in range(3):                              # small turns, then wait: SLAM keeps up
            (dc.rotate_right if b["angle"] > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
        time.sleep(FACE_SETTLE_S)
        b = bed_seen()
    pushes = close = slides = 0
    while pushes < BED_MAX_PUSHES:
        if b is None:
            time.sleep(FACE_SETTLE_S); b = bed_seen()
            if b is None:
                print("  bed lost -> scanning from here"); return
        stop_w = TRI_BED_W if ROOM2_SCAN in ("tri", "loop", "look") else BED_CLOSE_W   # "corner1" -> 70% (it worked there)   # 28w: the triangle starts EARLIER
        if b["w"] >= stop_w:
            print(f"  bed is {b['w'] * 100:.0f}% of the picture wide (stop at {stop_w * 100:.0f}%) -> stop here, start the scan"); return
        if abs(b["angle"]) > 8:                          # keep the bed in the middle
            n = min(int(abs(b["angle"]) / DEG_PER_NUDGE), 3)   # small turns (big ones lose SLAM)
            for _ in range(n):
                (dc.rotate_right if b["angle"] > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
        nr = read_near()
        if nr is None:                                   # SLAM lost -> hover, let it come back
            print("  SLAM lost -> hovering up to 4 s so it can find itself again")
            t_end = time.time() + 4
            while nr is None and time.time() < t_end:
                time.sleep(0.5); nr = read_near()
            print("  SLAM is back" if nr is not None else "  SLAM still lost -> going on with the CAMERA only (stops earlier)")
        if nr is None and b["w"] >= BED_CLOSE_W_BLIND:
            print(f"  bed {b['w'] * 100:.0f}% wide and no SLAM -> stop here (safety)"); return
        if nr is not None and nr[1] >= MORE_SLAM_CLOSE:
            close += 1
            if close >= 2:
                # 'close' while the bed is still SMALL (18%) = the DOOR FRAME, not the bed
                # -> slide to the free side and go on (it stopped in the frame and scanned there)
                if b["w"] < BED_FRAME_W and slides < BED_SIDE_MAX:
                    slides += 1; close = 1      # still near the frame: ONE more 'close' = slide again (no push)
                    go_left = nr[0] <= nr[2]
                    print(f"  something close (nearC={nr[1]}) but the bed is still small ({b['w'] * 100:.0f}%) = the "
                          f"DOOR FRAME -> slide {'LEFT' if go_left else 'RIGHT'} ({slides}/{BED_SIDE_MAX})")
                    (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S); time.sleep(0.8)
                    time.sleep(FACE_SETTLE_S); b = bed_seen()
                    continue
                print(f"  SLAM sees something CLOSE (nearC={nr[1]}) twice -> stop here"); return
        else:
            close = 0
        dc.forward(THROUGH_PUSH_S)
        pushes += 1
        print(f"  toward the bed: push {pushes}/{BED_MAX_PUSHES}  ({b['word']} {b['score']:.2f} at {b['angle']:+.0f} deg, "
              f"{b['w'] * 100:.0f}% wide)")
        time.sleep(0.6 + FACE_SETTLE_S)
        b = bed_seen()
    print(f"  {BED_MAX_PUSHES} pushes toward the bed done")


def room2_turn():
    """Step 51: one full turn IN PLACE, slowly (small turns + a pause). SLAM lost -> wait; still lost ->
    turn BACK 3 small turns (to a view SLAM knows), wait, then go on. Turning alone gives SLAM no depth,
    so it must be slow."""
    nr = read_near()
    side = "left" if (nr is not None and nr[0] < nr[2]) else "right"
    turn = dc.rotate_left if side == "left" else dc.rotate_right
    back = dc.rotate_right if side == "left" else dc.rotate_left
    print(f"\n=== 9. SCAN ROOM 2: one full turn IN PLACE to the {side.upper()}, SLOWLY "
          f"({ROOM2_TURN_STEPS} small turns) ===")
    i = recov = 0
    while i < ROOM2_TURN_STEPS:
        turn(ROOM2_TURN_S)
        time.sleep(ROOM2_TURN_WAIT)
        i += 1
        if read_near() is None:                          # SLAM lost
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)
            if read_near() is None:
                if recov >= ROOM2_RECOVER:
                    print(f"  SLAM lost again (turn {i}) - already went back {recov} times -> going on anyway")
                else:
                    recov += 1
                    print(f"  SLAM lost at turn {i} -> turning BACK 3 small turns so it finds itself ({recov}/{ROOM2_RECOVER})")
                    for _ in range(3):
                        back(ROOM2_TURN_S); time.sleep(0.6)
                    i = max(0, i - 3)
                    t_end = time.time() + 4
                    while read_near() is None and time.time() < t_end:
                        time.sleep(0.5)
                    print("  SLAM is back -> going on, slowly" if read_near() is not None
                          else "  SLAM still lost -> going on anyway")
        if i % 10 == 0:
            print(f"  turn {i}/{ROOM2_TURN_STEPS}")
    print("  -> room 2 scan (full turn) done.")


# ---- SMALL CIRCLE in room 2. Turning IN PLACE gives SLAM no depth (no parallax) ->
# it lost tracking in room 2. Now every step = a small turn + a SHORT push forward, so the camera MOVES while it
# turns (like the room-1 circle, which keeps tracking) but the circle is about HALF the size (battery, small room).
ROOM2_SC_STEPS   = 72       # steps for ~1 full circle (like room 1)
ROOM2_SC_TURN_S  = 0.20     # turn part of each step (~4-5 deg)
ROOM2_SC_FWD_S   = 0.14     # forward part of each step: HALF of room 1 (0.28) -> about half the circle size
ROOM2_SC_WAIT    = 0.6      # wait after each step so SLAM sees the new view
ROOM2_SC_CLOSE   = 650      # nearC this high = something close ahead -> only turn, no push (same as room-1 circle)
ROOM2_LEFT_FWD_S = 0.07     # LEFT quarter (toward the radiator): half the forward of each step
ROOM2_LEFT_CLOSE = 450      # LEFT quarter: back off earlier (650 elsewhere)
ROOM2_SC_BACK_S  = 0.20     # one short push BACK when something is close (instead of turning right next to it)
ROOM2_SC_RECOVER = 4        # SLAM lost -> turn back 3 small turns (at most 4 times), like the old turn


# ---- scan room 2 BOTH WAYS and end facing door 2 (battery: ~72 steps, no extra half circle).
# 1) a QUARTER circle to one side, 2) back the other way past the bed and the other side until it faces door 2.
# Every step = small push + small turn (never a turn in place).
ROOM2_BOTH_WAYS    = True    # False = the 27i circle (one way, stops when it sees door 2)
ROOM2_QUARTER      = 18      # part 1: quarter circle (~18 x 5 deg = 90 deg)
ROOM2_BACK_MAX     = 36      # TWO QUARTERS: left 18, then right 36 (= back 18 + right quarter 18)
ROOM2_BACK_MAX_OLD = 66      # part 2: at most this many steps back (door 2 expected at ~54)
ROOM2_BACK_LOOK    = 24      # look for the way back from step 24 (in the right quarter)
ROOM2_BACK_LOOK_OLD = 45      # part 2: look for door 2 from this step on


ROOM2_QUARTER_SIDE = "left"   # 14: the quarter ALWAYS starts to the LEFT, then back to the right
#                               (None = the old choice by SLAM: quarter toward the side with more close things)


# ---- scan room 2 as TWO STRAIGHT LINES from the bed:
# turn LEFT ~90 deg -> straight line -> back to the middle -> turn RIGHT ~180 deg -> straight line -> back.
# Straight pushes give SLAM good depth. A line stops early when something is close (radiator, wall, furniture).
LINE_TURN_STEPS = 18      # ~18 x 5 deg = ~90 deg (each step = small turn + a tiny push, so SLAM keeps tracking)
LINE_TURN_FWD_S = 0.05    # the tiny push in each turning step
LINE_PUSHES     = 8       # pushes along each line (at most)
LINE_CLOSE      = 450     # SLAM nearC this high = something close ahead -> the line stops here


def room2_lines():
    global ROOM2_SIDE, EXIT_FOUND
    ROOM2_SIDE = "right"                                 # the exit keeps turning to the right
    EXIT_FOUND = None
    TRACK["on"] = False                                  # the scan is not part of the way in
    print(f"\n=== 9. SCAN ROOM 2 AS TWO LINES: turn LEFT ~90 deg, line of up to {LINE_PUSHES} pushes, back; "
          f"turn RIGHT ~180 deg, line of up to {LINE_PUSHES} pushes, back ===")

    def turn_steps(side, n, name):
        rot = dc.rotate_left if side == "left" else dc.rotate_right
        print(f"  --- {name}: turning {side.upper()} ({n} small steps)")
        for k in range(n):
            if read_near() is None:                      # SLAM lost: wait a little before moving on
                t_end = time.time() + 3
                while read_near() is None and time.time() < t_end:
                    time.sleep(0.5)
            dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
            rot(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)

    def line(name):
        print(f"  --- {name}: straight line (up to {LINE_PUSHES} pushes)")
        done = 0
        for k in range(LINE_PUSHES):
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> line stops after {done} pushes")
                break
            dc.forward(THROUGH_PUSH_S)
            done += 1
            print(f"  line push {done}/{LINE_PUSHES}" + (f"  (nearC={nr[1]})" if nr else ""))
            time.sleep(0.6)
        return done

    def back(n):
        print(f"  back to the middle ({n} pushes back)")
        for _ in range(n):
            dc.backward(THROUGH_PUSH_S); time.sleep(0.6)

    turn_steps("left", LINE_TURN_STEPS, "1) face LEFT")
    back(line("LEFT line"))
    turn_steps("right", 2 * LINE_TURN_STEPS, "2) face RIGHT")
    back(line("RIGHT line"))
    print("  -> two lines done")


# ---- the line scan turned 90 + 180 deg with tiny pushes and did NOT lose tracking.
# After the lines the drone faces RIGHT; door 2 is ~90 deg more to the right (it came in facing the bed).
# If the SLAM way back cannot be used (lost tracking / new map, like this flight): turn RIGHT the same way (small turn
# + tiny push), look with the camera after every step, STOP when it faces door 2 (up to a full circle).
# Not seen in a full circle -> turn to door 2 by COUNTING (18 steps = 90 deg) and push out carefully.
LINES_EXIT_USE_SLAM = False   # losing tracking destroys the map -> do NOT use the SLAM way back;
#                               always turn around itself (small turn + tiny push) and stop when it faces door 2
LINE_EXIT_MAX    = 72     # a full circle of small steps (~5 deg each)
LINE_EXIT_LOOK   = 4      # start looking from this step
LINE_EXIT_BLIND  = 10     # door 2 never seen: pushes straight out after facing it by counting


def lines_exit():
    global EXIT_FOUND
    if LINES_EXIT_USE_SLAM and track_ok():
        exit_room2(); return                             # the SLAM way back works -> use it (as before)
    print(f"\n=== 10. EXIT ROOM 2: turning RIGHT around itself with small steps (turn + tiny push, like "
          f"the line scan) and looking for door 2 (it should be ~{LINE_TURN_STEPS} steps = ~90 deg away) ===")
    found = None
    for k in range(1, LINE_EXIT_MAX + 1):
        if read_near() is None:                          # SLAM lost: wait a little (it helps it come back)
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)
        dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
        dc.rotate_right(ROOM2_SC_TURN_S)
        t_stop = time.time()
        time.sleep(ROOM2_SC_WAIT)
        if k == LINE_TURN_STEPS:
            print(f"  step {k}: ~90 deg turned = door 2 should be about in front (by counting) - still looking")
        if k >= LINE_EXIT_LOOK:
            b = exit_seen(t_stop, k)
            if b is not None:
                found = b
                break
        if k % 10 == 0:
            print(f"  step {k}/{LINE_EXIT_MAX}, door 2 not seen yet")
    if found is not None:
        EXIT_FOUND = found
        exit_room2()                                     # goes straight to 'go to door 2' (no more turning)
        return
    print(f"  door 2 not seen in a full circle -> {LINE_TURN_STEPS} more steps = facing door 2 by COUNTING, "
          f"then up to {LINE_EXIT_BLIND} careful pushes")
    for k in range(LINE_TURN_STEPS):
        dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
        dc.rotate_right(ROOM2_SC_TURN_S); time.sleep(ROOM2_SC_WAIT)
    for k in range(LINE_EXIT_BLIND):
        nr = read_near()
        if nr is not None and nr[1] >= LINE_CLOSE:
            left, mid, right = nr
            go_left = left < right
            print(f"  something close ahead (nearC={mid}) -> slide {'LEFT' if go_left else 'RIGHT'}, no push")
            (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S); time.sleep(0.6)
            continue
        dc.forward(THROUGH_PUSH_S)
        print(f"  exit push {k + 1}/{LINE_EXIT_BLIND}")
        time.sleep(0.6)
    print("  -> exit pushes done, HOVERING - land it.")


# ---- scan room 2 as a LONG LOOP = TWO LINES with ROUND ends (like a racetrack).
# start (bed 50%): small turn LEFT -> line 1 (up) -> ROUND turn RIGHT ~180 deg (circle steps: turn + push)
# -> line 2 BACK TO THE START (SLAM keeps it pointed at the start point) -> ROUND turn RIGHT ~180 deg -> hover.
# Only 2 corners, both round = the drone is always moving -> SLAM keeps tracking (the triangle already did).
LOOP_FIRST_STEPS = 3      # small turn LEFT at the start (~15 deg, tiny pushes) so line 1 is beside line 2
LOOP_PUSHES      = 15     # line 1 = 15 pushes. 29d: 4 -> 8. 28y: 6 -> 4, smaller loop (the way to the bed already saw the front).   pushes along line 1 (at most; stops early if something is close ahead)
LINE2_PUSHES     = 15     # line 2 = at most 15 pushes (still steered to the start, stops early there)
LOOP_TURN_STEPS  = 36     # each round end: ~36 x 5 deg = ~180 deg to the RIGHT (corner 1 of the triangle: 24 = 121 deg)
LOOP_TURN_MIN    = 24     # end 1 stops when it faces the start point (SLAM), but not before this many steps
LOOP_TURN_MAX    = 54     # ... and at most this many steps
LOOP_END_FWD_S   = 0.14   # 0.08 was TOO SMALL - SLAM saw the drone NOT MOVING (0.02 in 95 deg of
#                           turning) = a turn in place -> LOST after ~95 deg. 0.14 = the triangle corner that kept tracking
LOOP_DIR         = "right" # the round ends turn RIGHT ("left" = 29j)
LOOP_SPLIT       = True   # end 1 = round ~90 + short straight + round ~90 (False = one round 180 turn)
LOOP_HALF_STEPS  = 18     # each round half ~18 x 5 = ~90 deg
LOOP_HALF_MIN    = 8      # the 2nd half stops when it faces the start, but not before this many steps
LOOP_HALF_MAX    = 30     # ... and at most this many steps
LOOP_MID_PUSHES  = 3      # the short straight part between the two halves
LOOP_STUCK_CHECK = 3      # every 3 round steps SLAM must see the drone move ...
LOOP_STUCK_MIN   = 0.3    # ... at least 0.3 line pushes, else = BAD VIEW (frozen) -> go back the same way
LOOP_END_FWD_MAX = 0.22   # if SLAM still sees almost no movement in a round end, the push grows up to this
LOOP_MOVE_CHECK  = 6      # every 6 round steps, check the movement (SLAM) ...
LOOP_MOVE_MIN    = 0.5    # ... it must have moved at least half a line push, else the push grows by 0.02


def room2_loop():
    global EXIT_FOUND, ROOM2_SIDE
    ROOM2_SIDE = "right"
    EXIT_FOUND = None
    TRACK["on"] = False
    print(f"\n=== 9. SCAN ROOM 2 AS A LONG LOOP: line of up to {LOOP_PUSHES} pushes, ROUND turn {LOOP_DIR.upper()} ~180 deg, "
          f"line back to the start (no turn at the end) ===")

    def wait_slam():
        if read_near() is None:
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)

    ref = {"step": None}                                 # SLAM length of one line push (from line 1)

    def round_steps(rot, n, tag, fwd, stop=None, adapt=False):
        """29i: returns (steps done, stuck?, history). adapt=True: every LOOP_STUCK_CHECK steps SLAM must see the
        drone MOVE. Frozen position (or SLAM lost) = the camera looks at a BAD VIEW -> stop at once (stuck)."""
        print(f"  --- {tag} ({n} steps at most)")
        hist = []                                        # ("fwd"|"back", size) of every step, to undo them
        q_chk = track_pose()
        for k in range(1, n + 1):
            if adapt and k > 1 and (k - 1) % LOOP_STUCK_CHECK == 0 and ref["step"]:
                q = track_pose()
                if q is None or q_chk is None or q[3] != q_chk[3]:
                    print(f"  {tag} step {k}: SLAM lost / new map -> BAD VIEW")
                    return k - 1, True, hist
                moved = math.hypot(q[0] - q_chk[0], q[1] - q_chk[1]) / ref["step"]
                if moved < LOOP_STUCK_MIN:
                    print(f"  {tag} step {k}: SLAM position FROZEN ({moved:.2f} pushes in {LOOP_STUCK_CHECK} steps) "
                          f"= the camera looks at a BAD VIEW -> stop the turn")
                    return k - 1, True, hist
                print(f"  {tag} step {k}: moving OK ({moved:.2f} pushes in {LOOP_STUCK_CHECK} steps)")
                q_chk = q
            wait_slam()
            nr = read_near()
            if nr is not None and nr[1] >= ROOM2_SC_CLOSE:   # something close ahead -> short push BACK
                print(f"  {tag} step {k}: something close ahead (nearC={nr[1]}) -> short push BACK with the turn")
                dc.backward(ROOM2_SC_BACK_S); hist.append(("back", ROOM2_SC_BACK_S))
            else:
                dc.forward(fwd); hist.append(("fwd", fwd))
            time.sleep(0.15)
            rot(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)
            if stop is not None and stop(k):
                return k, False, hist
        return n, False, hist

    def undo_steps(rot_back, hist, tag):
        """29i: go back the SAME way: each step in reverse order = turn back, then the push in reverse."""
        print(f"  --- {tag}: {len(hist)} steps back the same way (the camera sees only what it already saw)")
        for kind, size in reversed(hist):
            rot_back(ROOM2_SC_TURN_S); time.sleep(0.15)
            (dc.backward if kind == "fwd" else dc.forward)(size)
            time.sleep(ROOM2_SC_WAIT)

    start = None
    sign = {"right": None}                                # which way SLAM's heading moves for a RIGHT turn

    def same_map(q):
        return q is not None and start is not None and q[3] == start[3]

    def to_start():
        """(distance, degrees to turn RIGHT to face the start) or None"""
        q = track_pose()
        if not same_map(q) or sign["right"] is None:
            return None
        dx, dz = start[0] - q[0], start[1] - q[1]
        return math.hypot(dx, dz), sign["right"] * _wrap(math.degrees(math.atan2(dx, dz)) - q[2])

    # start: small LEFT turn (tiny pushes), remember the start point
    # the round end turns LEFT now -> the small start turn goes RIGHT, so line 2 comes back beside line 1
    # LOOP_DIR = the way the round ends turn; the small start turn goes the OTHER way (lines side by side)
    TURN = dc.rotate_right if LOOP_DIR == "right" else dc.rotate_left
    BACK = dc.rotate_left if LOOP_DIR == "right" else dc.rotate_right
    R_SIGN = 1 if LOOP_DIR == "right" else -1             # heading grows with TURN -> sign of a RIGHT turn
    round_steps(BACK, LOOP_FIRST_STEPS, f"start: small turn {'LEFT' if LOOP_DIR == 'right' else 'RIGHT'}",
                LINE_TURN_FWD_S)
    start = track_pose()
    print(f"  start point remembered" if start else "  SLAM lost at the start -> line 2 by COUNTING pushes")

    # line 1
    print(f"  --- line 1: straight (up to {LOOP_PUSHES} pushes)")
    q0, n1 = track_pose(), 0
    for k in range(1, LOOP_PUSHES + 1):
        nr = read_near()
        if nr is not None and nr[1] >= LINE_CLOSE:
            print(f"  something close ahead (nearC={nr[1]}) -> line 1 stops after {n1} pushes"); break
        dc.forward(THROUGH_PUSH_S); n1 += 1
        print(f"  line 1 push {k}/{LOOP_PUSHES}" + (f"  (nearC={nr[1]})" if nr else ""))
        time.sleep(0.6)
    q1 = track_pose()
    step = None
    if same_map(q0) and same_map(q1) and n1 > 0:
        step = math.hypot(q1[0] - q0[0], q1[1] - q0[1]) / n1
        ref["step"] = step if step > 1e-6 else None

    # end 1: ROUND turn RIGHT; learn the sign from the first steps, stop when facing the start
    h0 = track_pose()

    def end1_stop(k):
        if sign["right"] is None and k >= 6:
            h = track_pose()
            if same_map(h0) and same_map(h):
                d = _wrap(h[2] - h0[2])
                if abs(d) > 10:
                    sign["right"] = R_SIGN if d > 0 else -R_SIGN   # works for both directions
        if k < LOOP_TURN_MIN:
            return False
        t = to_start()
        if t is not None and abs(t[1]) <= TRI_FACE_TOL:
            print(f"  end 1 step {k}: facing the start point ({t[1]:+.0f} deg) -> line 2")
            return True
        return t is None and k >= LOOP_TURN_STEPS          # SLAM lost: stop by counting (~180 deg)
    def go_back(parts):
        """29i/29j: BAD VIEW -> go back the same way: undo the parts in reverse order, then line 1 backwards."""
        print("  -> BAD VIEW: go back the way it came")
        for kind, data in reversed(parts):
            if kind == "round":
                undo_steps(BACK, data, "round turn backwards")
            else:
                print(f"  --- straight part backwards: {data} pushes")
                for _ in range(data):
                    dc.backward(THROUGH_PUSH_S); time.sleep(0.6)
        print(f"  --- line 1 backwards: {n1} pushes back to the start")
        for k in range(1, n1 + 1):
            dc.backward(THROUGH_PUSH_S)
            print(f"  back push {k}/{n1}")
            time.sleep(0.6)
        print("  -> LOOP SCAN DONE (came back the same way). HOVERING - land it.")

    if not LOOP_SPLIT:
        _k, stuck, hist = round_steps(TURN, LOOP_TURN_MAX, f"end 1: ROUND turn {LOOP_DIR.upper()} ~180 deg",
                                      LOOP_END_FWD_S, end1_stop, adapt=True)
        if stuck:
            go_back([("round", hist)])
            return
    else:
        # tracking was lost at ~95-120 deg of ONE long round turn, in 2 flights at 2 DIFFERENT places
        # -> it is the long turn itself, not the spot. The triangle's 121 deg corner + a straight side kept
        # tracking. So end 1 = ROUND ~90 deg + a SHORT STRAIGHT part (SLAM builds new points of the new view)
        # + ROUND ~90 deg until it faces the start.
        parts = []
        def half1_stop(k):
            if sign["right"] is None and k >= 6:
                h = track_pose()
                if same_map(h0) and same_map(h):
                    d = _wrap(h[2] - h0[2])
                    if abs(d) > 10:
                        sign["right"] = R_SIGN if d > 0 else -R_SIGN
            return False
        _k, stuck, hist = round_steps(TURN, LOOP_HALF_STEPS, f"end 1a: ROUND turn {LOOP_DIR.upper()} ~90 deg",
                                      LOOP_END_FWD_S, half1_stop, adapt=True)
        parts.append(("round", hist))
        if stuck:
            go_back(parts); return
        print(f"  --- end 1 middle: straight part (up to {LOOP_MID_PUSHES} pushes) - SLAM builds the new view")
        nm = 0
        for k in range(1, LOOP_MID_PUSHES + 1):
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> middle part stops after {nm} pushes"); break
            dc.forward(THROUGH_PUSH_S); nm += 1
            print(f"  middle push {k}/{LOOP_MID_PUSHES}" + (f"  (nearC={nr[1]})" if nr else ""))
            time.sleep(0.6)
        parts.append(("line", nm))
        if track_pose() is None:
            go_back(parts); return

        def half2_stop(k):
            if k < LOOP_HALF_MIN:
                return False
            t = to_start()
            if t is not None and abs(t[1]) <= TRI_FACE_TOL:
                print(f"  end 1b step {k}: facing the start point ({t[1]:+.0f} deg) -> line 2")
                return True
            return t is None and k >= LOOP_HALF_STEPS
        _k, stuck, hist = round_steps(TURN, LOOP_HALF_MAX, f"end 1b: ROUND turn {LOOP_DIR.upper()} ~90 deg",
                                      LOOP_END_FWD_S, half2_stop, adapt=True)
        parts.append(("round", hist))
        if stuck:
            go_back(parts); return

    # line 2: back to the start
    t = to_start()
    if t is None or step is None or step <= 1e-6:
        print(f"  --- line 2: SLAM lost -> back by COUNTING ({LINE2_PUSHES} pushes)")
        for k in range(1, LINE2_PUSHES + 1):
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> line 2 done"); break
            dc.forward(THROUGH_PUSH_S); time.sleep(0.6)
            print(f"  line 2 push {k}")
    else:
        n_max = LINE2_PUSHES                             # fixed 15 (was: distance + 3)
        print(f"  --- line 2: BACK TO THE START (~{t[0] / step:.1f} pushes away, at most {n_max})")
        best = t[0]
        for k in range(1, n_max + 1):
            t = to_start()
            if t is None:
                print("  SLAM lost on line 2 -> one more push"); dc.forward(THROUGH_PUSH_S); time.sleep(0.6); break
            if t[0] <= TRI_HOME_PUSHES * step:
                print(f"  back at the start (~{t[0] / step:.1f} pushes away) -> line 2 done"); break
            if t[0] > best + step:
                print("  getting FARTHER from the start -> line 2 done"); break
            best = min(best, t[0])
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> line 2 done"); break
            n_fix = 0
            while abs(t[1]) > TRI_FACE_TOL and n_fix < 6:   # off course: small turns, each with a tiny push
                dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
                (dc.rotate_right if t[1] > 0 else dc.rotate_left)(ROOM2_SC_TURN_S)
                time.sleep(0.4)
                n_fix += 1
                t2 = to_start()
                if t2 is None:
                    break
                t = t2
            dc.forward(THROUGH_PUSH_S)
            print(f"  line 2 push {k}/{n_max}: {t[0] / step:.1f} pushes from the start, {t[1]:+.0f} deg")
            time.sleep(0.6)

    # NO end 2 - it stops after line 2 (back at the start, facing back the way line 1 came)
    print("  -> LOOP SCAN DONE. HOVERING - land it.")


# ---- the triangle's START + SIDE 1 + CORNER 1 worked (no lost tracking).
# Side 2 + corner 2 brought the camera to the bad spots. So: do only start + side 1 + corner 1, then GO BACK THE SAME
# WAY in reverse (backward pushes): the camera only sees what it already saw = no new bad spot, and backward
# pushes are straight moves = SLAM keeps depth. Ends at the start point, facing the bed again.
C1_BACK_HOME = True       # line back: stop early when SLAM says it is at the start point


def room2_corner1():
    global EXIT_FOUND, ROOM2_SIDE
    ROOM2_SIDE = "right"
    EXIT_FOUND = None
    TRACK["on"] = False
    print(f"\n=== 9. SCAN ROOM 2: START + SIDE 1 + CORNER 1 of the triangle, then BACK THE SAME WAY (reverse) ===")

    def wait_slam():
        if read_near() is None:
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)

    def steps(rot, n, tag, move, size):
        print(f"  --- {tag} ({n} steps)")
        for k in range(1, n + 1):
            wait_slam()
            nr = read_near()
            if move == "fwd" and nr is not None and nr[1] >= ROOM2_SC_CLOSE:
                print(f"  {tag} step {k}: something close ahead (nearC={nr[1]}) -> short push BACK with the turn")
                dc.backward(ROOM2_SC_BACK_S)
            elif move == "fwd":
                dc.forward(size)
            else:                                        # reverse = undo the step: turn first, then push back
                rot(ROOM2_SC_TURN_S); time.sleep(0.15)
                dc.backward(size)
                time.sleep(ROOM2_SC_WAIT)
                continue
            time.sleep(0.15)
            rot(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)

    # 1) start: small turn RIGHT (tiny pushes)
    steps(dc.rotate_right, TRI_FIRST_STEPS, "1) start: small turn RIGHT", "fwd", LINE_TURN_FWD_S)
    start = track_pose()
    # 2) side 1
    print(f"  --- 2) side 1: straight line (up to {TRI_PUSHES} pushes)")
    n1 = 0
    for k in range(1, TRI_PUSHES + 1):
        nr = read_near()
        if nr is not None and nr[1] >= LINE_CLOSE:
            print(f"  something close ahead (nearC={nr[1]}) -> side 1 stops after {n1} pushes"); break
        dc.forward(THROUGH_PUSH_S); n1 += 1
        print(f"  side 1 push {k}/{TRI_PUSHES}" + (f"  (nearC={nr[1]})" if nr else ""))
        time.sleep(0.6)
    # 3) corner 1: ROUND turn LEFT
    steps(dc.rotate_left, TRI_TURN_STEPS, "3) corner 1: ROUND turn LEFT", "fwd", TRI_CORNER_FWD_S)
    # 4) corner 1 in REVERSE: backward push + turn RIGHT each step (the same arc, backwards)
    steps(dc.rotate_right, TRI_TURN_STEPS, "4) corner 1 BACKWARDS: push BACK + turn RIGHT", "back", TRI_CORNER_FWD_S)
    # 5) side 1 in REVERSE: backward pushes to the start (the way it just came = free)
    print(f"  --- 5) side 1 BACKWARDS: {n1} pushes back to the start")
    for k in range(1, n1 + 1):
        dc.backward(THROUGH_PUSH_S)
        time.sleep(0.6)
        q = track_pose()
        d = None
        if q is not None and start is not None and q[3] == start[3]:
            d = math.hypot(q[0] - start[0], q[1] - start[1])
        print(f"  back push {k}/{n1}" + (f"  (SLAM: {d:.3f} from the start)" if d is not None else ""))
    # 6) start turn in REVERSE: face the bed again
    steps(dc.rotate_left, TRI_FIRST_STEPS, "6) small turn LEFT (face the bed again)", "back", LINE_TURN_FWD_S)
    print("  -> SCAN DONE (back at the start). HOVERING - land it.")


# ---- the END of mission 1 = bed (85%) -> 15 pushes forward -> look LEFT and RIGHT (small turn +
# small push every step, never a turn in place) -> HOVER + message on the MOSQUITO window for drone 2.
LOOK_PUSHES     = 15       # straight pushes after the bed (stops early if something is close ahead)
LOOK_SIDE_STEPS = 12       # each side: 12 steps x ~5 deg = ~60 deg
LOOK_FWD_S      = 0.10     # the small push in every look step (0.05 = almost a turn in place -> tracking lost;
#                            0.08 lost tracking in a round turn; 0.14 kept it) - raise it if tracking is lost
HANDOFF_MSG     = "DRONE 2: CONTINUE THE SEARCH - MY BATTERY IS LOW"
M1_SIGHTINGS    = os.path.join(os.path.dirname(STATUS_FILE), "search_sightings_drone1.csv")   # 29m
SEARCH_WORD, SEARCH_REC, SEARCH_DONE = None, None, False


def search_report():
    """29m: FOUND? + where (once) - at the end of the look, or after Ctrl+C"""
    global SEARCH_DONE
    if SEARCH_DONE or SEARCH_REC is None:
        return None
    SEARCH_DONE = True
    if not SEARCH_WORD:
        SEARCH_REC.stop_flag = True
        return None
    return stg.report(SEARCH_WORD, SEARCH_REC, tag="_drone1")
MOSQUITO_MSG    = os.path.join(os.path.dirname(STATUS_FILE), "mosquito_msg.txt")


def mosquito_message(text):
    """29l: the message for drone 2 - (1) written to mosquito_msg.txt (the SLAM program shows it BIG on the
    MOSQUITO window, after the small C++ change), (2) printed big in the terminal."""
    try:
        with open(MOSQUITO_MSG, "w") as f:
            f.write(text + "\n")
    except OSError as e:
        print("  (could not write", MOSQUITO_MSG, e, ")")
    print("\n" + "#" * 70 + f"\n#  {text}\n" + "#" * 70)
    # (no extra pop-up window: the message is on the MOSQUITO window + in the terminal)


def room2_look():
    global ROOM2_SIDE
    ROOM2_SIDE = "right"
    TRACK["on"] = False
    print(f"\n=== 9. ROOM 2: {LOOK_PUSHES} pushes forward, then LOOK LEFT and RIGHT (~{LOOK_SIDE_STEPS * 5} deg each "
          f"side, small push {LOOK_FWD_S} s every step), then HOVER ===")
    n = 0
    for k in range(1, LOOK_PUSHES + 1):
        nr = read_near()
        if nr is not None and nr[1] >= LINE_CLOSE:
            print(f"  something close ahead (nearC={nr[1]}) -> stop after {n} pushes"); break
        dc.forward(THROUGH_PUSH_S); n += 1
        print(f"  forward push {k}/{LOOK_PUSHES}" + (f"  (nearC={nr[1]})" if nr else "  (SLAM lost)"))
        time.sleep(0.6)

    def look_steps(rot, steps, tag):
        print(f"  --- {tag} ({steps} steps)")
        lost = 0
        for k in range(1, steps + 1):
            nr = read_near()
            if nr is None:
                lost += 1
            if nr is not None and nr[1] >= ROOM2_SC_CLOSE:
                dc.backward(ROOM2_SC_BACK_S)             # something close ahead -> small push BACK instead
            else:
                dc.forward(LOOK_FWD_S)
            time.sleep(0.15)
            rot(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)
        if lost:
            print(f"     (SLAM was lost in {lost} of these steps)")

    look_steps(dc.rotate_left, LOOK_SIDE_STEPS, "look LEFT")
    look_steps(dc.rotate_right, 2 * LOOK_SIDE_STEPS, "look RIGHT (back past the middle)")
    look_steps(dc.rotate_left, LOOK_SIDE_STEPS, "back to the middle")
    print("  -> LOOK DONE. HOVERING - land it.")
    msg = HANDOFF_MSG
    if SEARCH_WORD:                                     # drone 1 searched too
        place = search_report()
        if place is not None:                           # found -> drone 2 still searches for ANOTHER one
            msg = (f"DRONE 1 FOUND A {SEARCH_WORD.upper()} - DRONE 2: CONTINUE THE SEARCH FOR ANOTHER "
                   f"{SEARCH_WORD.upper()} - MY BATTERY IS LOW")
        else:
            msg = f"DRONE 2: CONTINUE THE SEARCH FOR THE {SEARCH_WORD.upper()} - MY BATTERY IS LOW"
    mosquito_message(msg)


# ---- scan room 2 as a TRIANGLE, turning LEFT. Fewer corners than the rectangle
# (3 instead of 4) = less turning = less chance to lose tracking. Headings (0 = the way it faces at the start, + = right):
#   start: small turn RIGHT ~30 deg -> side 1 (forward-right, +30) -> corner LEFT ~120 -> side 2 (to the left, -90)
#   -> corner LEFT ~120 -> side 3 (back to the start, +150). Door 2 is behind (+180) -> side 3 almost faces it:
#   it looks for door 2 during side 3, then turns RIGHT (small turn + tiny push) until it faces door 2 -> out.
TRI_FIRST_STEPS = 6       # first small turn RIGHT (~6 x 5 = 30 deg)
TRI_TURN_STEPS  = 24      # each corner: ~24 x 5 = 120 deg to the LEFT
TRI_CORNER_FWD_S = 0.14   # ROUND corners like a circle: each corner step pushes
#                           forward this much (room-2 circle size) instead of the tiny 0.05 -> more movement, SLAM keeps tracking
TRI_PUSHES      = 6       # pushes along each side (at most; stops early if something is close ahead)
TRI_LOOK_SIDE   = 3       # look for door 2 from this side on
TRI_FACE_TOL    = 15      # corner 2 stops when it faces the start point within this many degrees (SLAM)
TRI_HOME_PUSHES = 0.7     # side 3 stops when the start point is closer than this many pushes
ROOM2_EXIT      = False   # the goal is a GOOD SCAN of room 2; no need to go out through door 2
TRI_EXIT_MAX    = 60      # after the triangle: at most this many turn steps to the RIGHT looking for door 2


def room2_tri():
    global EXIT_FOUND, ROOM2_SIDE
    ROOM2_SIDE = "right"
    EXIT_FOUND = None
    TRACK["on"] = False
    print(f"\n=== 9. SCAN ROOM 2 AS A TRIANGLE (turning LEFT): turn right ~30 deg, then 3 sides of up to "
          f"{TRI_PUSHES} pushes with ~120 deg LEFT corners (tiny pushes); then turn RIGHT until it faces door 2 ===")

    def wait_slam():
        if read_near() is None:
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)

    def look(tag, k):
        global EXIT_FOUND
        if not ROOM2_EXIT:                               # scan only - never stop the scan for door 2
            return False
        b = exit_seen(time.time() - 0.1, k)
        if b is not None:
            EXIT_FOUND = b
            print(f"  -> {tag}: facing door 2 -> scan done, go out")
            exit_room2()
            return True
        return False

    def corner(side_name, rot, n, looking, tag, fwd=None, stop=None):
        print(f"  --- {tag}: ROUND corner {side_name} ({n} circle steps: turn + push, like the room-1 circle)")
        for k in range(1, n + 1):
            wait_slam()
            nr = read_near()
            if nr is not None and nr[1] >= ROOM2_SC_CLOSE:   # something close ahead -> short push BACK
                # (corner 2 kept pushing forward while nearC went 825 -> 1587 = into the wall)
                print(f"  {tag} step {k}: something close ahead (nearC={nr[1]}) -> short push BACK with the turn")
                dc.backward(ROOM2_SC_BACK_S)
            else:
                dc.forward(TRI_CORNER_FWD_S if fwd is None else fwd)
            time.sleep(0.15)
            rot(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)
            if looking and look(f"{tag} step {k}", k):
                return True
            if stop is not None and stop(k):
                return False
        return False

    # the START point (at the bed) is a sharp point -> tiny pushes only there;
    # the two far corners are ROUND
    if corner("RIGHT", dc.rotate_right, TRI_FIRST_STEPS, False, "start", fwd=LINE_TURN_FWD_S):
        return
    # the corners do NOT have to be 120 deg - what matters is NOT losing tracking and
    # COMING BACK to the start. SLAM is only used for a few seconds here (start point -> back), so drift is small.
    start = track_pose()                                 # (x, z, heading, map) at the start point
    if start is not None:
        print(f"  start point remembered (SLAM map {start[3]})")
    else:
        print("  SLAM lost at the start -> the triangle goes back by COUNTING pushes")
    sign = {"left": None}                                # which way SLAM's heading moves when the drone turns LEFT

    def same_map(q):
        return q is not None and start is not None and q[3] == start[3]

    def to_start():
        """(distance, degrees to turn LEFT to face the start) or None"""
        q = track_pose()
        if not same_map(q) or sign["left"] is None:
            return None
        dx, dz = start[0] - q[0], start[1] - q[1]
        bearing = math.degrees(math.atan2(dx, dz))
        return math.hypot(dx, dz), sign["left"] * _wrap(bearing - q[2])

    def side_line(side, looking, n_max):
        print(f"  --- side {side}/3: straight line (up to {n_max} pushes)")
        done = 0
        for k in range(1, n_max + 1):
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> side {side} stops after {k - 1} pushes")
                break
            dc.forward(THROUGH_PUSH_S)
            done += 1
            print(f"  side {side} push {k}/{n_max}" + (f"  (nearC={nr[1]})" if nr else ""))
            time.sleep(0.6)
            if looking and look(f"side {side} push {k}", k):
                return None
        return done

    # side 1
    q0 = track_pose()
    n1 = side_line(1, False, TRI_PUSHES)
    if n1 is None:
        return
    q1 = track_pose()
    step = None
    if same_map(q0) and same_map(q1) and n1 > 0:
        step = math.hypot(q1[0] - q0[0], q1[1] - q0[1]) / n1      # SLAM length of one push
    # corner 1 (by counting) - and learn which way SLAM's heading moves for a LEFT turn
    h_before = track_pose()
    if corner("LEFT", dc.rotate_left, TRI_TURN_STEPS, False, "corner 1"):
        return
    h_after = track_pose()
    if same_map(h_before) and same_map(h_after):
        d = _wrap(h_after[2] - h_before[2])
        if abs(d) > 20:
            sign["left"] = 1 if d > 0 else -1
            print(f"  corner 1 turned ~{abs(d):.0f} deg (SLAM) - fine, it does not have to be 120")
    # side 2
    n2 = side_line(2, TRI_LOOK_SIDE <= 2, TRI_PUSHES)
    if n2 is None:
        return

    # corner 2: turn LEFT until it FACES THE START (SLAM), else by counting
    def facing_start(k):
        t = to_start()
        if t is not None and abs(t[1]) <= TRI_FACE_TOL:
            print(f"  corner 2 step {k}: facing the start point ({t[1]:+.0f} deg) -> stop the corner")
            return True
        return False
    use_slam = to_start() is not None
    print(f"  corner 2: {'turn until it faces the START (SLAM)' if use_slam else 'SLAM lost -> by counting'}")
    if corner("LEFT", dc.rotate_left, TRI_TURN_STEPS + 30 if use_slam else TRI_TURN_STEPS,
              TRI_LOOK_SIDE <= 3, "corner 2", stop=facing_start if use_slam else None):
        return
    # side 3: BACK TO THE START - keep facing it, stop when it is there
    t = to_start()
    if t is None or step is None or step <= 1e-6:
        print("  side 3: SLAM lost -> back by COUNTING pushes")
        if side_line(3, TRI_LOOK_SIDE <= 3, max(n1, n2, 2)) is None:
            return
    else:
        n_max = int(t[0] / step) + 3
        print(f"  --- side 3: BACK TO THE START (~{t[0] / step:.1f} pushes away, at most {n_max})")
        best = t[0]
        for k in range(1, n_max + 1):
            t = to_start()
            if t is None:
                print("  SLAM lost on side 3 -> one more push, then the exit turn")
                dc.forward(THROUGH_PUSH_S); time.sleep(0.6)
                break
            if t[0] <= TRI_HOME_PUSHES * step:
                print(f"  back at the start (~{t[0] / step:.1f} pushes away) -> side 3 done"); break
            if t[0] > best + step:
                print("  getting FARTHER from the start -> side 3 done"); break
            best = min(best, t[0])
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> side 3 done"); break
            n_fix = 0
            while abs(t[1]) > TRI_FACE_TOL and n_fix < 6:   # off course: small turns, each with a tiny push
                dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
                (dc.rotate_left if t[1] > 0 else dc.rotate_right)(ROOM2_SC_TURN_S)
                time.sleep(0.4)
                n_fix += 1
                t2 = to_start()
                if t2 is None:
                    break
                t = t2
            dc.forward(THROUGH_PUSH_S)
            print(f"  side 3 push {k}/{n_max}: {t[0] / step:.1f} pushes from the start, {t[1]:+.0f} deg")
            time.sleep(0.6)
            if TRI_LOOK_SIDE <= 3 and look(f"side 3 push {k}", k):
                return
    if not ROOM2_EXIT:
        print("  -> TRIANGLE SCAN DONE (back at the start). No exit (ROOM2_EXIT = False) -> HOVERING - land it.")
        return
    print("  -> triangle done. Door 2 is a little to the RIGHT -> turn RIGHT (small turn + tiny push) until facing it")
    for k in range(1, TRI_EXIT_MAX + 1):
        wait_slam()
        dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
        dc.rotate_right(ROOM2_SC_TURN_S)
        time.sleep(ROOM2_SC_WAIT)
        if look(f"exit turn step {k}", k):
            return
        if k % 10 == 0:
            print(f"  exit turn step {k}/{TRI_EXIT_MAX}")
    print(f"  door 2 not seen in {TRI_EXIT_MAX} steps -> HOVERING - land it.")


# ---- the spin lost tracking many times -> scan room 2 as a RECTANGLE.
# From the bed: 4 x (turn RIGHT ~90 deg with tiny pushes, then a straight line). Straight lines give SLAM depth,
# the corners are small turn + tiny push (never a turn in place), and it never hovers between a corner and a line.
# A line stops early when something is close ahead (wall, radiator, furniture).
# After the 4th corner+line it faces the bed again; door 2 is behind it -> it keeps turning RIGHT with tiny pushes
# and looks for door 2 after every step; facing door 2 -> go out (camera only).
RECT_SIDES      = 4       # sides of the rectangle
RECT_PUSHES     = 6       # pushes along each side (at most)
RECT_LOOK_SIDE  = 4       # also look for door 2 during this side's corner and line (and after)
RECT_EXIT_MAX   = 60      # after the rectangle: at most this many turn steps looking for door 2


def room2_rect():
    global EXIT_FOUND, ROOM2_SIDE
    ROOM2_SIDE = "right"
    EXIT_FOUND = None
    TRACK["on"] = False
    print(f"\n=== 9. SCAN ROOM 2 AS A RECTANGLE: {RECT_SIDES} x (turn RIGHT ~90 deg with tiny pushes, then a line of "
          f"up to {RECT_PUSHES} pushes); then turn RIGHT until it faces door 2 and go out ===")

    def wait_slam():
        if read_near() is None:                          # SLAM lost: wait a little before moving on
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)

    def look(tag, k):
        global EXIT_FOUND
        b = exit_seen(time.time() - 0.1, k)
        if b is not None:
            EXIT_FOUND = b
            print(f"  -> {tag}: facing door 2 -> scan done, go out")
            exit_room2()
            return True
        return False

    for side in range(1, RECT_SIDES + 1):
        looking = side >= RECT_LOOK_SIDE
        print(f"  --- side {side}/{RECT_SIDES}: corner (turn RIGHT {LINE_TURN_STEPS} small steps)")
        for k in range(1, LINE_TURN_STEPS + 1):
            wait_slam()
            dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
            dc.rotate_right(ROOM2_SC_TURN_S)
            time.sleep(ROOM2_SC_WAIT)
            if looking and look(f"side {side} corner step {k}", k):
                return
        print(f"  --- side {side}/{RECT_SIDES}: straight line (up to {RECT_PUSHES} pushes)")
        for k in range(1, RECT_PUSHES + 1):
            nr = read_near()
            if nr is not None and nr[1] >= LINE_CLOSE:
                print(f"  something close ahead (nearC={nr[1]}) -> side {side} stops after {k - 1} pushes")
                break
            dc.forward(THROUGH_PUSH_S)
            print(f"  side {side} push {k}/{RECT_PUSHES}" + (f"  (nearC={nr[1]})" if nr else ""))
            time.sleep(0.6)
            if looking and look(f"side {side} push {k}", k):
                return
    print(f"  -> rectangle done. Door 2 is behind -> turn RIGHT (small turn + tiny push) until it faces door 2")
    for k in range(1, RECT_EXIT_MAX + 1):
        wait_slam()
        dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
        dc.rotate_right(ROOM2_SC_TURN_S)
        time.sleep(ROOM2_SC_WAIT)
        if look(f"exit turn step {k}", k):
            return
        if k % 10 == 0:
            print(f"  exit turn step {k}/{RECT_EXIT_MAX}")
    print(f"  door 2 not seen in {RECT_EXIT_MAX} steps -> HOVERING - land it.")


# ---- the line scan's TURN (small turn + tiny push, no stop) kept tracking; it lost
# tracking when it STOPPED after the 90 deg. So the whole scan is now ONE turn around itself that never stops:
# a full circle to see room 2, and it goes on turning until the camera sees door 2 -> then out through door 2.
SPIN_LOOK_FROM = 72       # look for door 2 only after one full circle (so all of room 2 is seen first)
SPIN_MAX       = 130      # door 2 is expected ~step 108 (360 + 180 deg: it faces the bed at the start)


def room2_spin():
    global EXIT_FOUND, ROOM2_SIDE
    ROOM2_SIDE = "right"
    TRACK["on"] = False
    print(f"\n=== 9. SCAN ROOM 2: TURN AROUND ITSELF to the RIGHT (small turn + tiny push every step, never stops). "
          f"Full circle, then it looks for door 2 (from step {SPIN_LOOK_FROM}) and goes out ===")
    for k in range(1, SPIN_MAX + 1):
        if read_near() is None:                          # SLAM lost: wait a little, keep the steps going
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)
        dc.forward(LINE_TURN_FWD_S); time.sleep(0.15)
        dc.rotate_right(ROOM2_SC_TURN_S)
        t_stop = time.time()
        time.sleep(ROOM2_SC_WAIT)
        if k == 72:
            print("  step 72: one full circle done - now looking for door 2")
        if k >= SPIN_LOOK_FROM:
            b = exit_seen(t_stop, k)
            if b is not None:
                EXIT_FOUND = b
                print(f"  -> step {k}: facing door 2 -> scan done, go out")
                exit_room2()
                return
        if k % 10 == 0:
            print(f"  step {k}/{SPIN_MAX}")
    print(f"  door 2 not seen in {SPIN_MAX} steps -> HOVERING - land it.")


def room2_small_circle():
    nr = read_near()
    side = "left" if (nr is not None and nr[0] < nr[2]) else "right"
    if ROOM2_QUARTER_SIDE in ("left", "right"):
        side = "right" if ROOM2_QUARTER_SIDE == "left" else "left"   # 'side' = the long way back
    other = "right" if side == "left" else "left"
    rot = {"left": dc.rotate_left, "right": dc.rotate_right}
    global ROOM2_SIDE, EXIT_FOUND
    ROOM2_SIDE = side                                    # the exit keeps turning the same way
    if ROOM2_BOTH_WAYS:
        # the quarter goes to the side with MORE close things, the long way back to the more open side
        parts = [(other, ROOM2_QUARTER, None, "1) QUARTER circle"),
                 (side, ROOM2_BACK_MAX, ROOM2_BACK_LOOK, "2) BACK the other way, past the bed, until door 2")]
        print(f"\n=== 9. SCAN ROOM 2: TWO QUARTERS - {ROOM2_QUARTER} to the {other.upper()}, then {ROOM2_BACK_MAX} back to the other side; ", end="")
        print(f"(first: quarter circle to the {other.upper()} ({ROOM2_QUARTER} steps), "
              f"then back to the {side.upper()} until it faces door 2 (~54 steps). Push + turn every step ===")
    else:
        parts = [(side, ROOM2_SC_STEPS, EXIT_LOOK_FROM if (EXIT_ROOM2 and EXIT_IN_CIRCLE) else None,
                  "small circle")]
        print(f"\n=== 9. SCAN ROOM 2: SMALL CIRCLE to the {side.upper()} ({ROOM2_SC_STEPS} steps: "
              f"turn {ROOM2_SC_TURN_S} s + forward {ROOM2_SC_FWD_S} s each) ===")
    TRACK["on"] = False                                  # the scan is not part of the way in
    back_run = 0
    way_ok = track_ok()
    if way_ok:
        print(f"  (27k: SLAM remembers the way in ({len(TRACK['pts'])} points) -> the scan stops when it FACES "
              f"the way back, then it flies back along it)")
    recov = no_push = 0
    for pside, steps, look_from, name in parts:
        turn = rot[pside]
        back = rot["right" if pside == "left" else "left"]
        print(f"  --- {name}: turning {pside.upper()} (up to {steps} steps)")
        i = 0
        while i < steps:
            nr = read_near()
            if nr is None:                                   # SLAM lost: do NOT move forward blind
                t_end = time.time() + 3
                while read_near() is None and time.time() < t_end:
                    time.sleep(0.5)
                if read_near() is None:
                    if recov >= ROOM2_SC_RECOVER:
                        print(f"  SLAM lost again (step {i}) - already went back {recov} times -> only turning now")
                    else:
                        recov += 1
                        print(f"  SLAM lost at step {i} -> turning BACK 3 small turns so it finds itself "
                              f"({recov}/{ROOM2_SC_RECOVER})")
                        for _ in range(3):
                            back(ROOM2_TURN_S); time.sleep(0.6)
                        i = max(0, i - 2)
                        t_end = time.time() + 4
                        while read_near() is None and time.time() < t_end:
                            time.sleep(0.5)
                        print("  SLAM is back -> going on" if read_near() is not None
                              else "  SLAM still lost -> going on (turn only)")
                        continue
            # stay away from room 2's RADIATOR (under the window, left of the bed): in the LEFT
            # quarter push forward only half as much, and back off earlier (smaller 'close' number)
            left_q = (pside == "left")
            close_at = ROOM2_LEFT_CLOSE if left_q else ROOM2_SC_CLOSE
            fwd_s = ROOM2_LEFT_FWD_S if left_q else ROOM2_SC_FWD_S
            close = nr is None or nr[1] >= close_at
            if close and back_run >= EXIT_BACK_RUN_MAX:
                # 19 pushes back in a row near door 2 = turning without moving (that crashed SLAM on
                # the normal small push forward again.
                print(f"  (nearC={nr[1] if nr else '-'}: already {back_run} pushes back -> small push forward this time)")
                close = False
                back_run = 0
            elif close:
                back_run += 1
            else:
                back_run = 0
            if close:
                no_push += 1
                if nr is not None:
                    # turning in place right next to the white door lost SLAM (nearC=826): from further
                    # away a turn moves the picture less -> first a short push BACK, then the turn.
                    print(f"  something close ahead (nearC={nr[1]}) -> short push BACK, then turn")
                    dc.backward(ROOM2_SC_BACK_S)
                    time.sleep(0.4)
            else:
                dc.forward(fwd_s)
                time.sleep(0.15)
            turn(ROOM2_SC_TURN_S)
            t_stop = time.time()
            time.sleep(ROOM2_SC_WAIT)
            i += 1
            save_view(f"scan_part{parts.index((pside, steps, look_from, name)) + 1}_step{i:02d}")
            if way_ok and look_from is not None and i >= EXIT_SLAM_LOOK_FROM:
                diff = track_facing()
                if diff is not None and abs(diff) <= EXIT_SLAM_FACE_DEG:
                    print(f"  -> step {i}: SLAM: facing the WAY BACK ({diff:+.0f} deg) -> scan stops, fly back")
                    EXIT_FOUND = "slam"
                    return
            if EXIT_ROOM2 and look_from is not None and i >= look_from:
                b = exit_seen(t_stop, i)
                if b is not None:
                    EXIT_FOUND = b
                    print(f"  -> room 2 scan stopped at step {i} of '{name}': facing door 2")
                    return
            if i % 10 == 0:
                print(f"  step {i}/{steps}")
    print(f"  -> room 2 scan done ({no_push} steps without a push, SLAM went back {recov} times).")


# ---- EXIT ROOM 2 through door 2 (the same door it came in by).
# The small circle ends FACING THE BED, so door 2 is about BEHIND the drone (~180 deg).
# NEVER a turn in place (that lost SLAM): every turn is done together with a small push, exactly like the
# small-circle steps. Small corrections toward the door are SLIDES (left/right), not turns.
EXIT_ROOM2         = True    # False = hover after the room-2 circle (= file 27h)
EXIT_TURN_MAX      = 50      # at most this many circle steps while looking for door 2 (~50 x 4-5 deg = ~220 deg)
EXIT_LOOK_FROM     = 25      # door 2 is BEHIND: do not look before step 25 (~1/3 circle) -> no wrong "door" in front
EXIT_SEE_DEG       = 35.0    # door seen this close to straight ahead -> stop turning, go to it
EXIT_MIN_W         = 0.06    # a door box narrower than this = something far / tiny -> ignored
EXIT_CENTER_DEG    = 8.0     # door within this angle -> push straight
EXIT_SLIDE_DEG     = 20.0    # 8-20 deg -> SLIDE toward it; more than 20 deg -> small turn TOGETHER with a push
EXIT_STOP_W        = 0.45    # door frame this wide (~1 m) in 2 pictures in a row -> go through (same as door 1)
EXIT_APPROACH_MAX  = 25      # at most this many approach steps
EXIT_MISSES        = 4       # door not seen this many pictures in a row -> stop (or go through if it was big)
EXIT_PUSHES        = 25      # straight pushes THROUGH door 2 (~1 m to the door + ~1 m past it)
EXIT_WATCH_YOLO    = 8       # in the first 8 through-pushes the camera still keeps the doorway in the middle (slides)
EXIT_SIDE_CLOSE    = 650     # SLAM nearL / nearR this high (and the other side free) = a door-frame post beside
EXIT_SLIDES_MAX    = 3       # at most 3 slides away from a post while going through
ROOM2_SIDE         = "right" # set by the small circle
EXIT_IN_CIRCLE     = True    # battery: the circle looks for door 2 from step EXIT_LOOK_FROM and STOPS when it faces it
#                               (~36 steps instead of 72 + 36). False = full circle first, then the half circle
EXIT_FOUND         = None    # door 2 seen by the circle (set by the circle)


# ---- EXIT ROOM 2 WITH SLAM = fly back the SAME WAY IT CAME IN ("breadcrumbs").
# from inside room 2 YOLO never saw door 2 (twice), but SLAM kept ONE map in room 2.
# So every push from door 1 to the bed is remembered (SLAM x,z), and the exit flies those points backwards.
# No SLAM units needed: "close enough" is measured in pushes (the typical distance of one push of the way in).
# Never a turn in place: every turn comes together with a push.
EXIT_SLAM_LOOK_FROM = 30     # in the scan's way back: check the SLAM direction from this step on
EXIT_SLAM_FACE_DEG  = 15.0   # facing the way back within 15 deg -> scan stops
EXIT_BACK_RUN_MAX   = 2      # scan: at most 2 pushes BACK in a row (then a small push forward again)
EXIT_PAST_DOOR2     = 6      # fly back this many pushes PAST door 2 (into the hall) -> then hover
EXIT_WP_EVERY       = 3      # one target point every 3 pushes of the way in
EXIT_REACH_PUSHES   = 2.0    # a point counts as reached within 2 pushes
EXIT_SLAM_MAX       = 90     # at most this many steps on the way back
EXIT_TURN_DEG       = 10.0   # off by more than this -> push + turn together
EXIT_BIG_DEG        = 35.0   # off by more than this -> push + 2 turns
EXIT_SLAM_CLOSE     = 650    # way back: nearC this high = something close ahead -> push back + slide, no push forward
EXIT_AVOID_MAX      = 4      # at most 4 back+slide in a row, then hover (safety)
EXIT_STUCK_STEPS    = 12     # the distance to the target did not get smaller in 12 steps -> stop (safety)
TRACK = dict(on=False, pts=[], door2=None)
SAVE_VIEWS = True            # save what the camera sees (with door_watch's boxes) at every room-2 step
VIEW_JPG   = os.path.join(os.path.dirname(STATUS_FILE), "door_watch_last.jpg")
VIEW_DIR   = os.path.join(os.path.dirname(STATUS_FILE), "room2_views", time.strftime("%Y%m%d_%H%M%S"))


def save_view(tag):
    """27k: copy door_watch's last picture (with its boxes) to room2_views/<time>/<tag>_<heading>_nearC.jpg"""
    if not SAVE_VIEWS:
        return
    try:
        import shutil
        os.makedirs(VIEW_DIR, exist_ok=True)
        q, nr = track_pose(), read_near()
        h = f"{q[2]:+04.0f}deg" if q else "lost"
        nc = f"nearC{nr[1]}" if nr else "nearC-"
        shutil.copy(VIEW_JPG, os.path.join(VIEW_DIR, f"{tag}_{h}_{nc}.jpg"))
    except Exception:
        pass


def track_pose():
    """(x, z, heading_deg, map_id) from SLAM or None."""
    p = read_pose()
    if p is None:
        return None
    f = p["fwd"]
    return float(p["pos"][0]), float(p["pos"][2]), math.degrees(math.atan2(f[0], f[2])), p["map_id"]


def track_install():
    """27k: every dc.forward() remembers where the drone was (only while TRACK['on'])."""
    fwd = dc.forward
    def forward_rec(t, *a, **k):
        if TRACK["on"]:
            q = track_pose()
            if q is not None:
                TRACK["pts"].append(q)
        return fwd(t, *a, **k)
    dc.forward = forward_rec


def track_start():
    TRACK.update(on=True, pts=[], door2=None)


def track_mark_door2():
    TRACK["door2"] = len(TRACK["pts"])
    print(f"  (27k: about IN door 2 now - SLAM point {TRACK['door2']} of the way in)")


def track_step():
    """typical distance of one push of the way in (SLAM units)"""
    pts = TRACK["pts"]
    d = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    d = sorted(x for x in d if x > 1e-6)
    return d[len(d) // 2] if d else None


def track_ok():
    pts, d2 = TRACK["pts"], TRACK["door2"]
    if d2 is None or len(pts) < 8 or track_step() is None:
        return False
    now = track_pose()
    if now is None:
        return False
    first = max(0, d2 - EXIT_PAST_DOOR2)
    return all(p[3] == now[3] for p in pts[first:])       # same SLAM map as the way in (no new map)


def track_waypoints():
    pts, d2 = TRACK["pts"], TRACK["door2"]
    first = max(0, d2 - EXIT_PAST_DOOR2)
    idx = list(range(len(pts) - 1 - EXIT_WP_EVERY, first, -EXIT_WP_EVERY))
    if not idx or idx[-1] != first:
        idx.append(first)
    return [(i, pts[i]) for i in idx]


def track_facing():
    """degrees from the heading to the way back (the point ~door 2), + = it is to the right"""
    now = track_pose()
    if now is None or TRACK["door2"] is None or TRACK["door2"] >= len(TRACK["pts"]):
        return None
    t = TRACK["pts"][TRACK["door2"]]
    return _wrap(math.degrees(math.atan2(t[0] - now[0], t[1] - now[1])) - now[2])


def exit_slam():
    step = track_step()
    wps = track_waypoints()
    tol = EXIT_REACH_PUSHES * step
    print(f"\n=== 10. EXIT ROOM 2 WITH SLAM: fly back the way it came in ({len(wps)} points, last one "
          f"{EXIT_PAST_DOOR2} pushes past door 2). Push every step, turns only together with a push ===")
    k, best, stuck, lost, avoid = 0, None, 0, 0, 0
    now = track_pose()
    if now is not None:                                  # start at the point NEAREST to the drone (the scan moved it)
        dd = [math.hypot(t[0] - now[0], t[1] - now[1]) for _, t in wps]
        k = dd.index(min(dd))
        if dd[k] <= 2 * tol and k + 1 < len(wps):
            k += 1
        print(f"  starting at point {wps[k][0]}")
    for n in range(1, EXIT_SLAM_MAX + 1):
        now = track_pose()
        if now is None:
            t_end = time.time() + 3
            while track_pose() is None and time.time() < t_end:
                time.sleep(0.5)
            now = track_pose()
            if now is None:
                lost += 1
                print(f"  SLAM lost ({lost}) -> hovering, waiting")
                if lost >= 3:
                    print("  SLAM lost 3 times -> STOP, HOVERING - land it."); return True
                continue
        lost = 0
        if now[3] != wps[0][1][3]:
            print("  SLAM switched to a NEW MAP -> the way back is lost"); return False
        nr = read_near()
        if nr is not None and nr[1] >= EXIT_SLAM_CLOSE:
            # the scan ended right in front of the dresser (nearC 662-801) and the way back pushed
            # 21 times straight into it. Now: something close ahead -> 1 push BACK + 1 slide to the freer side.
            avoid += 1
            if avoid > EXIT_AVOID_MAX:
                print(f"  still something close ahead (nearC={nr[1]}) after {EXIT_AVOID_MAX} tries -> STOP, "
                      f"HOVERING (safety) - land it."); return True
            go_left = nr[0] < nr[2]
            print(f"  step {n}: something CLOSE ahead (nearC={nr[1]}, left {nr[0]}, right {nr[2]}) -> push BACK + "
                  f"slide {'LEFT' if go_left else 'RIGHT'} ({avoid}/{EXIT_AVOID_MAX})")
            dc.backward(ROOM2_SC_BACK_S); time.sleep(0.5)
            (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S); time.sleep(0.8)
            continue
        avoid = 0
        idx, t = wps[k]
        dist = math.hypot(t[0] - now[0], t[1] - now[1])
        if dist <= tol:
            print(f"  reached point {idx} ({dist / step:.1f} pushes away)")
            k += 1
            best, stuck = None, 0
            if k >= len(wps):
                print("  -> BACK THROUGH DOOR 2 (the way in, flown backwards). HOVERING - land it.")
                return True
            continue
        if best is None or dist < best - 0.3 * step:
            best, stuck = dist, 0
        else:
            stuck += 1
            if stuck >= EXIT_STUCK_STEPS:
                print(f"  not getting closer to point {idx} for {stuck} steps -> STOP, HOVERING (safety)")
                return True
        diff = _wrap(math.degrees(math.atan2(t[0] - now[0], t[1] - now[1])) - now[2])
        right = diff > 0
        rot = dc.rotate_right if right else dc.rotate_left
        a = abs(diff)
        save_view(f"exit_step{n:02d}_point{idx}")
        print(f"  step {n}: point {idx}: {dist / step:4.1f} pushes away, {diff:+4.0f} deg", end="")
        if a > EXIT_BIG_DEG:
            print(f" -> small push + turn {'right' if right else 'left'} (x2)")
            dc.forward(ROOM2_SC_FWD_S); time.sleep(0.15)
            rot(ROOM2_SC_TURN_S); time.sleep(0.2); rot(ROOM2_SC_TURN_S)
        elif a > EXIT_TURN_DEG:
            print(f" -> push + small turn {'right' if right else 'left'}")
            dc.forward(ROOM2_SC_FWD_S); time.sleep(0.15)
            rot(YAW_NUDGE_S)
        else:
            print(" -> push")
            dc.forward(THROUGH_PUSH_S)
        time.sleep(ROOM2_SC_WAIT)
    print(f"  {EXIT_SLAM_MAX} steps -> STOP, HOVERING - land it.")
    return True


def exit_door(d, last_ang):
    """27i: the door-2 box in this picture (dict with angle / w) or None. Uses the weak boxes too
    (like the approach to door 1), never a 'closed' box (wardrobe / door leaf)."""
    if d is None:
        return None
    best = None
    if d["found"] and not d["label"].startswith("closed") and d["w"] >= EXIT_MIN_W:
        best = dict(angle=d["angle"], w=max(d["w"], d["fw"]) if d["fw"] <= FRAME_MAX_RATIO * d["w"] else d["w"],
                    label=d["label"], score=d["score"])
    cands = [c for c in read_cands(d["seq"]) if not c["label"].startswith("closed") and c["w"] >= EXIT_MIN_W]
    if last_ang is not None:
        near = [c for c in cands if c["w"] >= EXIT_MIN_W
                and abs(c["angle"] - last_ang) <= APPROACH_JUMP_DEG]
        if best is not None and abs(best["angle"] - last_ang) > APPROACH_JUMP_DEG:
            print(f"     (box jumped from {last_ang:+.0f} to {best['angle']:+.0f} deg - not the door, ignored)")
            best = None
        if best is None and near:
            c = max(near, key=lambda c: c["w"])     # the WIDEST = door 2 itself, not the far door behind it
            best = dict(angle=c["angle"], w=c["w"], label=c["label"], score=c["score"])
            print(f"     (following door 2: weak box {c['label']} {c['score']:.2f} at {c['angle']:+.0f} deg)")
    if best is not None:
        # through door 2 you see the NEXT door down the hall (8-9% wide) -> the size jumped 15% <-> 8%.
        # Door 2's own frame is the WIDEST open box at about the same angle -> use its width.
        same = [c["w"] for c in cands if abs(c["angle"] - best["angle"]) <= 8.0]
        if same and max(same) > best["w"]:
            best["w"] = max(same)
    return best


def exit_seen(t_stop, i):
    """27i: door 2 seen (twice) in the pictures after t_stop -> its box, else None."""
    b = exit_door(door_after(t_stop + 0.2), None)
    if b is None or abs(b["angle"]) > EXIT_SEE_DEG:
        return None
    print(f"  step {i}: door 2? {b['label']} {b['score']:.2f} at {b['angle']:+.0f} deg, "
          f"{b['w'] * 100:.0f}% wide -> one more picture to be sure (hovering)")
    b2 = exit_door(door_after(time.time() + 0.2), b["angle"])
    if b2 is None:
        print("     not seen again -> keep turning")
        return None
    print(f"  -> DOOR 2 SEEN again at {b2['angle']:+.0f} deg -> stop turning, go to it")
    return b2


def exit_room2():
    if EXIT_FOUND == "slam" or (EXIT_FOUND is None and track_ok()):
        if exit_slam():
            return
        print("  (SLAM way back failed -> trying the camera way)")
    d = read_door()
    if d is None or time.time() - d["done"] > 5.0:
        print("\n  (door_watch.py is not running -> no exit, HOVERING)"); return
    side = ROOM2_SIDE
    turn = dc.rotate_left if side == "left" else dc.rotate_right
    if isinstance(EXIT_FOUND, dict):
        print("\n=== 10. EXIT ROOM 2: the circle stopped facing door 2 -> go to it ===")
    else:
      print(f"\n=== 10. EXIT ROOM 2: door 2 is BEHIND (the drone faces the bed). Circle steps to the "
          f"{side.upper()} (turn + small push, never in place) until the camera sees door 2 ===")

    # --- a) turn around with circle steps, look after every step (skipped: the circle already stopped at door 2)
    found, last_near = (EXIT_FOUND if isinstance(EXIT_FOUND, dict) else None), 0
    if found is not None:
        print("  the circle already stopped facing door 2 -> no extra turning")
    for i in range(1, 0 if found is not None else (15 if ROOM2_BOTH_WAYS else EXIT_TURN_MAX) + 1):   # door is near
        nr = read_near()
        if nr is None:
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)
            nr = read_near()
        if nr is not None:
            last_near = nr[1]
        if nr is not None and nr[1] < ROOM2_SC_CLOSE:
            dc.forward(ROOM2_SC_FWD_S)
        elif nr is not None or last_near >= MORE_SLAM_CLOSE:
            print(f"  something close ahead (nearC={nr[1] if nr else last_near}) -> short push BACK with the turn")
            dc.backward(ROOM2_SC_BACK_S)
        else:
            print("  SLAM lost (nothing was close before) -> small push with the turn")
            dc.forward(ROOM2_SC_FWD_S)
        time.sleep(0.15)
        turn(ROOM2_SC_TURN_S)
        t_stop = time.time()
        time.sleep(ROOM2_SC_WAIT)
        if i < (1 if ROOM2_BOTH_WAYS else EXIT_LOOK_FROM):
            if i % 10 == 0:
                print(f"  step {i}/{EXIT_TURN_MAX} (door 2 is still behind, not looking yet)")
            continue
        found = exit_seen(t_stop, i)
        if found is not None:
            break
        if i % 10 == 0:
            print(f"  step {i}/{EXIT_TURN_MAX}, door 2 not seen yet")
    if found is None:
        print(f"  door 2 not seen in {EXIT_TURN_MAX} steps -> HOVERING - land it."); return

    # --- b) go to door 2: push / slide / turn+push, never a turn in place
    print("\n=== 11. GO TO DOOR 2 (slides and pushes keep it in the middle) ===")
    last_ang, last_w, misses, close_run = found["angle"], found["w"], 0, 0
    slide_run = 0
    t_ref = time.time()
    for k in range(1, EXIT_APPROACH_MAX + 1):
        b = exit_door(door_after(t_ref + 0.2), last_ang)
        if b is None:
            misses += 1
            print(f"  door 2 not seen in this picture ({misses}/{EXIT_MISSES})")
            if misses >= EXIT_MISSES:
                if last_w >= LOST_CLOSE_W:
                    print(f"  door 2 lost while already big ({last_w * 100:.0f}% wide) = very close -> go through")
                    break
                print("  door 2 lost while still far -> STOP, HOVERING - land it."); return
            t_ref = time.time()
            continue
        misses = 0
        last_ang, last_w = b["angle"], b["w"]
        dist = DOOR_WIDTH_M * CAM_FX_PX / max(b["w"] * CAM_W_PX, 1.0)
        print(f"  door 2: {b['w'] * 100:3.0f}% wide (~{dist:.1f} m), {b['angle']:+4.0f} deg")
        close_run = close_run + 1 if (b["w"] >= EXIT_STOP_W and abs(b["angle"]) <= EXIT_SLIDE_DEG) else 0
        if close_run >= APPROACH_CLOSE_N:
            print(f"  -> CLOSE TO DOOR 2 ({b['w'] * 100:.0f}% wide) -> go through"); break
        right = b["angle"] > 0
        a = abs(b["angle"])
        nr = read_near()
        if a > EXIT_SLIDE_DEG and (b["w"] < EXIT_STOP_W or slide_run >= 4):   # near: slides first (27j: max 4 in a row)
            slide_run = 0
            print(f"     far off the middle -> small push + small turn {'right' if right else 'left'} together")
            dc.forward(ROOM2_SC_FWD_S); time.sleep(0.15)
            (dc.rotate_right if right else dc.rotate_left)(YAW_NUDGE_S)
        elif a > EXIT_CENTER_DEG:
            # NOT because of nearC any more. Door 2 was in the middle (+-2 deg), 15% wide (~3 m away),
            # but nearC 700-985 (the chair / dresser / papers) -> it slid left-right 20 times and never came closer.
            print(f"     slide {'right' if right else 'left'}")
            (dc.move_right if right else dc.move_left)(MORE_SLIDE_S)
            slide_run += 1
        else:
            slide_run = 0
            dc.forward(THROUGH_PUSH_S)
            print("     forward")
        time.sleep(FACE_SETTLE_S)
        t_ref = time.time()
    else:
        print(f"  {EXIT_APPROACH_MAX} steps and still not close -> STOP, HOVERING - land it."); return

    # --- c) through door 2: straight pushes, slides keep it off the posts
    print(f"\n=== 12. THROUGH DOOR 2: {EXIT_PUSHES} straight pushes (slides away from a post, no turns) ===")
    slides = 0
    for i in range(1, EXIT_PUSHES + 1):
        if i <= EXIT_WATCH_YOLO and slides < EXIT_SLIDES_MAX:
            b = exit_door(door_after(time.time() + 0.2, timeout=2.0), last_ang)
            if b is not None:
                last_ang = b["angle"]
                if abs(b["angle"]) > EXIT_CENTER_DEG:
                    slides += 1
                    print(f"     doorway at {b['angle']:+.0f} deg -> slide {'right' if b['angle'] > 0 else 'left'}")
                    (dc.move_right if b["angle"] > 0 else dc.move_left)(MORE_SLIDE_S); time.sleep(0.8)
        nr = read_near()
        if nr is not None and slides < EXIT_SLIDES_MAX:
            if nr[0] >= EXIT_SIDE_CLOSE and nr[2] < nr[0] / 2:
                slides += 1
                print(f"     post close on the LEFT (nearL={nr[0]}) -> slide right")
                dc.move_right(MORE_SLIDE_S); time.sleep(0.8)
            elif nr[2] >= EXIT_SIDE_CLOSE and nr[0] < nr[2] / 2:
                slides += 1
                print(f"     post close on the RIGHT (nearR={nr[2]}) -> slide left")
                dc.move_left(MORE_SLIDE_S); time.sleep(0.8)
        dc.forward(THROUGH_PUSH_S)
        time.sleep(0.5)
        if i % 5 == 0:
            print(f"  push {i}/{EXIT_PUSHES}")
    print("  -> OUT OF ROOM 2.")


def room2_circle():
    import builtins
    import autopilot_circle as ac
    nr = read_near()
    side = "left" if (nr is not None and nr[0] < nr[2]) else "right"
    print(f"\n=== 9. CIRCLE IN ROOM 2: turning {side.upper()} (the more open side"
          f"{'' if nr is None else f': left {nr[0]}, right {nr[2]}'}), the same circle as room 1, no climb ===")
    ac.DRY_RUN = False
    ac.TURN_DIR = side
    ac.CLIMB_STEPS = 0
    ac.ASK_HEIGHTS = False
    ac.FWD_TIME = ROOM2_FWD_TIME
    ac.TURN_STEPS_MAX = ROOM2_STEPS
    old_input = builtins.input
    builtins.input = lambda *a: ""          # no ENTER question in the middle of the flight
    try:
        ac.main()
    except KeyboardInterrupt:
        print("\n[ROOM 2 CIRCLE ENDED BY YOU]")
    finally:
        builtins.input = old_input
    print("  -> room 2 circle done.")


# ---- the 25 pushes ended IN the door frame of room 2. So: keep going forward
# one push at a time while SLAM sees nothing close in front; if something is close, slide BESIDE it.
CONTINUE_FORWARD = True    # False = old step 48 (hover right after the 25 pushes)
MORE_MAX_PUSHES  = 30      # the number that got the drone into room 2 (kept). It stops earlier by itself if SLAM sees the bed close
MORE_SLAM_CLOSE  = 350     # SLAM close points ahead (nearC) this high = something close in front
MORE_SIDE_MAX    = 4       # 2 -> 4: in the room-2 door frame 2 slides were not enough
MORE_SLIDE_S     = 0.30    # one slide


def read_near():
    """(nearL, nearC, nearR) from SLAM, or None if SLAM is not tracking."""
    try:
        p = open(STATUS_FILE).readline().strip().split(",")
        if int(p[0]) != 1:
            return None
        return int(p[8]), int(p[9]), int(p[10])
    except (OSError, ValueError, IndexError):
        return None


MORE_BED_FLIP_DEG = 15     # a 'bed' more than 15 deg to the OTHER side than the first turn = wrong box
MORE_EARLY_PUSHES = 8     # the first 8 pushes of step 8 = still IN door 2's opening: nearC 395-433 made
MORE_EARLY_CLOSE = 900    #   it slide 4x into door 2's plain frame. Now there it slides only if nearC >= 900.
MORE_STRAIGHT_FIRST = 5   # 8 -> 5. 27b: first pushes of step 8 with NO steering toward the bed (0 = file 27)


def continue_forward():
    print(f"\n=== 8. CONTINUE FORWARD: up to {MORE_MAX_PUSHES} more pushes; something close ahead "
          f"(nearC >= {MORE_SLAM_CLOSE}) -> slide beside it ===")
    pushes = slides = blind = turns = 0
    bed_side = None                                     # the side it first turned to (toward the bed)
    while pushes < MORE_MAX_PUSHES:
        time.sleep(0.5)
        if LIVE_MORE and pushes >= MORE_STRAIGHT_FIRST:   # the first 8 pushes STRAIGHT, then steer to the bed
            b = bed_seen()
            if b is not None and b["w"] >= BED_CLOSE_W:
                print(f"  the {b['word']} is CLOSE ({b['w'] * 100:.0f}% wide) = middle of room 2 -> stop here"); return
            if (b is not None and bed_side is not None and abs(b["angle"]) > MORE_BED_FLIP_DEG
                    and (b["angle"] > 0) != (bed_side > 0)):
                # the bed at +30 deg, then a WRONG 'bed' (the radiator) at -31 deg, again and again:
                # it turned right, left, right, left... Now: once it turned to one side, a box on the OTHER side is ignored.
                print(f"     (a {b['word']} {b['score']:.2f} on the OTHER side at {b['angle']:+.0f} deg - not the bed "
                      f"it was turning to, ignored)")
                b = None
            if b is not None and abs(b["angle"]) > 8 and turns < 12:
                turns += 1
                bed_side = b["angle"]
                print(f"  camera: {b['word']} {b['score']:.2f} at {b['angle']:+.0f} deg ({b['w'] * 100:.0f}% wide) "
                      f"-> turn {'right' if b['angle'] > 0 else 'left'} toward it")
                for _ in range(min(int(abs(b["angle"]) / DEG_PER_NUDGE), 3)):
                    (dc.rotate_right if b["angle"] > 0 else dc.rotate_left)(YAW_NUDGE_S); time.sleep(0.3)
                time.sleep(FACE_SETTLE_S)
                continue                                # look again (and SLAM sees the NEW view) before pushing
        nr = read_near()
        if nr is None:
            blind += 1
            if blind >= 2:
                print("  SLAM is not tracking (twice) -> stop (safety)"); return
            continue
        blind = 0
        nl, nc, nrr = nr
        if pushes < MORE_EARLY_PUSHES and MORE_SLAM_CLOSE <= nc < MORE_EARLY_CLOSE:
            print(f"     (nearC={nc} while still in door 2's opening - frame posts / the chair ahead: no slide, "
                  f"keep going straight)")
        elif nc >= MORE_SLAM_CLOSE:
            if slides >= MORE_SIDE_MAX:
                print(f"  still something close ahead (nearC={nc}) after {slides} slides -> stop here"); return
            go_left = nl <= nrr
            slides += 1
            print(f"  something close ahead (nearC={nc}, left {nl}, right {nrr}) -> slide "
                  f"{'LEFT' if go_left else 'RIGHT'} ({slides}/{MORE_SIDE_MAX})")
            (dc.move_left if go_left else dc.move_right)(MORE_SLIDE_S)
            time.sleep(0.8)
            continue
        dc.forward(THROUGH_PUSH_S)
        pushes += 1
        print(f"  more push {pushes}/{MORE_MAX_PUSHES}  (nearC={nc})")
        time.sleep(0.6)


def go_to_memory(mem, frame, map_id, summary):
    """Turn to the door YOLO saw during the circle, then centre it with YOLO. True = done."""
    print(f"\n=== 4b. YOLO MEMORY: turning to where YOLO saw the OPEN DOOR during the circle "
          f"({mem['seen']} pictures) ===")
    if not face(mem["target_slam"], frame, map_id, False):
        if not LAST_FACE.get("frozen"):
            return False
        # SLAM froze while turning: finish the turn by COUNTING small turns, then YOLO looks
        n = int(round(LAST_FACE["remaining_deg"] / DEG_PER_NUDGE))
        side = "right" if LAST_FACE["right"] else "left"
        print(f"  -> finishing the turn WITHOUT SLAM: {n} small turns {side} (~{n * DEG_PER_NUDGE:.0f} deg), "
              f"then YOLO looks for the door with a WIDER search")
        for _ in range(n):
            (dc.rotate_right if side == "right" else dc.rotate_left)(YAW_NUDGE_S)
            time.sleep(0.4)
        time.sleep(FACE_SETTLE_S)
        global YOLO_SEARCH
        YOLO_SEARCH = max(YOLO_SEARCH, 16)          # ~45 deg each side: counted turns are not exact
    ok = yolo_center(False)
    if ok is False:
        print("  YOLO does not see the open door there now -> not accepted")
        return False
    o = dict(status="YOLO_OPEN_DOOR", method="YOLO during the circle", center_slam=mem["target_slam"].tolist(),
             yolo_sightings=mem["seen"], yolo_best_score=mem["best_score"], open_width_m=None)
    save_result(o, summary)
    print("The drone is HOVERING, facing the OPEN DOOR (found by YOLO"
          + (", centred in the picture)." if ok else "; door_watch.py stopped, so NOT centred - check)."))
    return True


# ------------------------------------------------------------------ main
def clear_mosquito_message():
    """29l: remove the old drone-2 message, so it is NOT shown from the start of the next flight"""
    try:
        if os.path.exists(MOSQUITO_MSG):
            os.remove(MOSQUITO_MSG)
            print("  (old MOSQUITO message removed)")
    except OSError:
        pass


def main():
    global dc
    disable_click_pause()
    clear_mosquito_message()
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=float, default=1.0,
                    help="flight height shown in DJI Fly (m); used only if you did not type the height "
                         "after the circle")
    ap.add_argument("--no-scan", action="store_true", help="skip the circle (room already scanned)")
    ap.add_argument("--dry-run", action="store_true", help="detect only, never move the drone")
    ap.add_argument("--find", default=None, help="SEARCH: what to look for (e.g. chair). Not given -> it asks.")
    a = ap.parse_args()
    global SEARCH_WORD, SEARCH_REC
    SEARCH_WORD = stg.ask_word(a.find)                  # mission 1 searches too (and passes the word on)
    stg.save_word(SEARCH_WORD)
    print(f"  SEARCH for: {SEARCH_WORD}" if SEARCH_WORD else "  (no search - only the mission)")
    SEARCH_REC = stg.start_recording(SEARCH_WORD, M1_SIGHTINGS)   # records the WHOLE flight

    if not a.dry_run:
        import drone_control
        dc = drone_control
        track_install()                                  # remember the SLAM way in (breadcrumbs)
    global SCAN_START_T
    SCAN_START_T = time.time()
    if not a.no_scan and not a.dry_run:
        import autopilot_circle as ac
        ac.DRY_RUN = False
        global CIRCLE_LOG
        CIRCLE_LOG = os.path.abspath(getattr(ac, "LOG_FILE", CIRCLE_LOG))
        print("=== 1. SCAN ===")
        print("   (circle complete but it keeps going? press Ctrl+C ONCE: the scan ends and the")
        print("    doorway detection starts. A second Ctrl+C stops everything.)")
        try:
            ac.main()                               # returns when the circle is complete
            if getattr(ac, "RESULT", None) in ("MAP_LOST", "SLAM_FROZEN"):
                print("\nSTOP: SLAM lost its map / froze during the circle -> no doorway detection on a bad map.")
                print("The drone is HOVERING. Land it on the phone.")
                return
        except KeyboardInterrupt:
            print("\n[SCAN ENDED BY YOU] -> going on to detect the doorway (Ctrl+C again = stop all)")
        # SLAM keeps correcting the map for a few seconds after the circle (loop closure).
        # On the first good real flight the map right after the scan showed NO door, the
        # corrected one a few seconds later did. So: hover and wait for the correction.
        if USE_MAP:
            print("\n   waiting 8 s for SLAM to finish correcting the map (drone hovering)...")
            time.sleep(8.0)
    elif not a.dry_run:
        print("Using phone:", dc.connect())

    if not USE_MAP:
        # STEP 22: NO MAP. The door is found by the CAMERA only (YOLO): turn and look, centre.
        print("\n=== 2. FIND THE DOOR WITH THE CAMERA (YOLO) - the map is not used ===")
        if a.dry_run:
            print("  (dry run: nothing to do without flying)"); return
        side, n = memory_side(SCAN_START_T - (900 if a.no_scan else 0))
        cs = count_side(SCAN_START_T - (900 if a.no_scan else 0))
        if n >= MEM_MIN_SEEN:
            print(f"  SLAM heading: YOLO saw the open door {n} times in the middle -> {side}")
        if cs is not None:
            # SLAM headings can jump (SLAM lost / weak at the start), the step COUNT can not
            side = cs[0]
            global FIRST_LIMIT
            if abs(cs[2]) < NEAR_GUESS_DEG:
                FIRST_LIMIT = FIRST_SIDE_STEPS
            print(f"  step count: door about {abs(cs[2]):.0f} deg to the {cs[0]} "
                  f"(seen {cs[1]} times during the circle) -> turning {side} first (the shorter way)")
        elif n >= MEM_MIN_SEEN:
            print(f"  -> turning {side} first (the shorter way)")
        else:
            print(f"  (YOLO saw the door only {n} times in the middle during the circle -> turning right)")
        ok = turn_and_look(None, None, None, side=side)
        if not ok:
            print("No open door found with the camera. Drone HOVERING - land it.")
            save_result(None, None)
        return

    print("\n=== 2. DETECT ===")
    # STEP 20: a bad MAP is no reason to stop any more - the door is found by the CAMERA (YOLO,
    # turn and look). Real flight: SLAM did not see the drone turn for the whole circle
    # (turned 2/414 deg after 73 steps, while YOLO saw the door pass by) -> the map is useless,
    # but the camera still works.
    map_bad, summary = None, None
    try:
        summary, openings, ctx = detect(a.height, "after scan")
    except (RuntimeError, ValueError) as e:
        map_bad = f"no usable map: {e}"
    if summary is not None:
        if any(w.startswith("MAP CORRUPTED") for w in summary["warnings"]):
            map_bad = "the map is corrupted (points stuck on the camera)"
        elif summary.get("scan_incomplete", False):
            map_bad = f"the map covers only {summary['heading_coverage']*100:.0f}% of the directions"
        elif summary.get("map_distorted", False) and summary.get("path_shrink", 0) > 8.0:
            map_bad = f"the map is distorted (flight path x{summary['path_shrink']:.0f})"
    if map_bad:
        print(f"\n  The MAP is not usable ({map_bad}).")
        print("  -> the door is searched with the CAMERA only (YOLO): turn and look.")
        if a.dry_run:
            return
        ok = turn_and_look(None, None, summary)
        if not ok:
            print("No open door found with the camera. Drone HOVERING - land it.")
            save_result(None, summary)
        return
    # MAP DISTORTED (step 12): STOP only when the FLIGHT PATH collapsed (x8+), the same rule as
    # in VERIFY. 'View distances' alone is no reason to stop: in a SMALL room the camera sees a
    # desk 0.5 m away on one side and the next room through the door on the other, so that
    # number is naturally high (real small room, door found right TWICE: x7 and x15 -> STOP).
    # Then even a CONFIRMED door is not trusted from the scan alone: the drone faces it and
    # must see it AGAIN (one turn, which it needs anyway to face the door).
    shaky = False
    if summary.get("map_distorted", False):
        if summary.get("path_shrink", 0) > 8.0:                 # (handled above since step 20)
            print(f"\nSTOP: the map is distorted (flight path x{summary['path_shrink']:.0f}, view distances "
                  f"x{summary['scale_drift']:.0f}; good maps are below x4 / x5).")
            print("  The openings above are NOT trusted. Land, then scan again (full battery, open spot).")
            save_result(None, summary); return
        shaky = True
        print(f"\n  NOTE: view distances x{summary['scale_drift']:.0f} (normal in a small room), flight path "
              f"x{summary['path_shrink']:.0f} is OK -> going on, but the best candidate must be SEEN AGAIN.")

    evidence = [("whole map", o) for o in openings]
    best = None
    faced_top = False
    # ---- ONE best candidate, ranked WITHOUT relying on sizes in metres (the map's scale was off by
    # x2-x10 in real flights, so width/depth limits rejected the real door or passed a slit).
    # Signs that do not depend on scale: floor seen through it, directions it was seen from,
    # number of views, floor points just behind it, rays passing low. Picked the real door in
    # 8 of 10 saved flights. The drone turns to THIS ONE ONLY (battery, and turning in place
    # degrades the map).
    ranked = sorted([o for o in openings if o["status"] != "NO_SEE_THROUGH"], key=lambda o: -door_score(o))
    if ranked:
        print("\n  best candidates (scale-free door score):")
        for o in ranked[:3]:
            print(f"    #{o['id']} {o['status']:15s} bearing {o['bearing_from_scan_center_deg']:5.1f} deg  "
                  f"score {door_score(o):.2f}")
    top = ranked[0] if ranked and door_score(ranked[0]) >= MIN_DOOR_SCORE else None
    if top is not None and top["status"] == "CONFIRMED_OPEN" and not shaky:
        best = top                                  # strongest AND confirmed by the full judge: no extra look
    elif top is not None and not a.dry_run and not EXPLORE:
        print("\n=== 3. VERIFY (the best candidate only) ===")
        print(f"\ncandidate #{top['id']} {top['status']} at bearing {top['bearing_from_scan_center_deg']} deg, "
              f"score {door_score(top):.2f}")
        faced_top = face(top["center_slam"], ctx["frame"], summary["map_id"], False)
        if faced_top:
            look_around(False)
            summary, openings, ctx = detect(a.height, f"verify #{top['id']}")
            if any(w.startswith("MAP CORRUPTED") for w in summary["warnings"]) or summary.get("path_shrink", 0) > 8.0:
                print("\nSTOP: the map went bad. Land and scan again.")
                save_result(None, summary); return
            fr_ = ctx["frame"]
            tp = fr_.to_floor(np.array(top["center_slam"]))[:2]
            near = [o for o in openings if same_opening(o, top, fr_)]
            # the CLOSEST opening to the candidate's place (not just the first one within reach)
            again = min(near, key=lambda o: float(np.hypot(*(fr_.to_floor(np.array(o["center_slam"]))[:2] - tp))),
                        default=None)
            if again is not None and again["status"] != "NO_SEE_THROUGH" and door_score(again) >= ACCEPT_SCORE:
                best = again
                print(f"  -> seen AGAIN from here (score {door_score(again):.2f}): accepted as the doorway")
            else:
                print(f"  -> not seen as a doorway again "
                      f"({'not found' if again is None else f'score {door_score(again):.2f}'}): not accepted")
    if best is None and EXPLORE:
        parts = judge_parts(ctx)
        for j, o in parts:
            if o["status"] in ("CONFIRMED_OPEN", "WEAK_EVIDENCE", "NARROW"):
                print(f"  from {j}: {o['status']:<15} width {o['open_width_m']} m, "
                      f"{o['depth_beyond_median_m']} m deep, {o['see_through_keyframes']} views")
        evidence += parts
        best = pick_best(evidence, ctx["frame"])
        openings = openings + [o for _, o in parts if o["status"] != "CONFIRMED_OPEN"]

    explored, rounds = [], 0
    scale0 = summary["scale_m_per_unit"]                 # scale of the first (scan) map
    while EXPLORE and best is None and not a.dry_run and rounds < MAX_EXPLORE:
        last_kf = int(ctx["snap"].kf_ids.max())          # views after this = the new viewpoint
        goals = frontier_goals(openings, ctx, explored)
        if not goals:
            print("\n  no frontiers left to explore"); break
        g = goals[0]; explored.append(g["target_slam"]); rounds += 1
        print(f"\n=== 3. EXPLORE {rounds}/{MAX_EXPLORE}: {g['kind']} - {g['label']} ===")
        pose = wait_pose()
        if pose is None:
            print("  SLAM lost -> stop exploring"); break
        vp = vantage(g, ctx, pose)
        if vp is not None:
            d = distance_m(pose, ctx["frame"], vp)
            print(f"  flying {d:.1f} m to a viewpoint in front of it (known free space)")
            fly_to(vp, ctx["frame"], summary["map_id"])
        else:
            print("  no safe viewpoint in known free space -> looking from here")
        look_closely(g["target_slam"], ctx["frame"], summary["map_id"])
        summary, openings, ctx = detect(a.height, f"explore {rounds}")
        # health while exploring: the flight-path test assumes ONE circle (exploration adds
        # short flights and close looks), so check that the map keeps the SAME SCALE instead
        ratio = summary["scale_m_per_unit"] / scale0
        if any(w.startswith("MAP CORRUPTED") for w in summary["warnings"]) or not (0.6 < ratio < 1.7):
            print(f"\nSTOP: the map went bad while exploring (scale x{ratio:.2f} vs the scan). Land and scan again.")
            save_result(None, summary); return
        # judge again FROM THE CURRENT VIEWPOINT (only the new views) and on the whole map
        local = od.detect_local(ctx["snap"], ctx, last_kf)
        for o in local:
            print(f"  from this viewpoint: {o['status']:<15} width {o['open_width_m']} m, "
                  f"{o['depth_beyond_median_m']} m deep, {o['see_through_keyframes']} views")
        # the whole map is re-judged each round; keep the partial judges' evidence
        evidence = [e for e in evidence if e[0] != "whole map"] + [("whole map", o) for o in openings] \
                   + [(f"viewpoint {rounds}", o) for o in local]
        best = pick_best(evidence, ctx["frame"])
        openings = openings + [o for o in local if o["status"] != "CONFIRMED_OPEN"]

    print("\n=== 4. RESULT ===")
    mem = None
    if YOLO_MEMORY:
        t_from = SCAN_START_T - (900 if a.no_scan else 0)      # --no-scan: the last 15 minutes
        mem = yolo_memory(ctx["frame"], summary["map_id"], t_from)
    if best is None and faced_top and YOLO_CENTER and not a.dry_run:
        # the map's best candidate was not seen again - but the drone is facing it now:
        # YOLO looks there (and a little left/right). Real flight: the map picked a 2.9 m wide
        # area (closet corner) and the door was 12 deg to the right of it.
        if yolo_center(False):
            print("YOLO found an OPEN DOOR next to the map's candidate -> the drone faces it.")
            save_result(top, summary)
            print("The drone is HOVERING, facing the doorway (found by YOLO, near the map's candidate).")
            return
    if best is None and not a.dry_run:
        if turn_and_look(mem, ctx["frame"], summary):
            return
    if best is None and mem is not None and a.dry_run:
        print(f"WOULD turn to the open door YOLO saw during the circle (direction {mem['bearing']:.0f} deg)")
    if best is None:
        print("No CONFIRMED open doorway in this room.")
        print("  Check: is the door really open? Was the scan complete (coverage)? "
              "Fly the circle closer to the middle of the room.")
        save_result(None, summary); return

    print(f"OPEN DOORWAY  width ~{best['open_width_m']} m, "
          f"{best['see_through_points']} points seen through it from {best['see_through_keyframes']} views")
    face(best["center_slam"], ctx["frame"], summary["map_id"], a.dry_run)
    pose = read_pose()
    if pose is not None:
        print(f"  distance from the drone: {distance_m(pose, ctx['frame'], best['center_slam']):.2f} m")
    if YOLO_CENTER and not a.dry_run:
        ok = yolo_center(False)
        if ok is False:
            print("  WARNING: YOLO does not see an open door here - the map's doorway may be wrong")
            print("  -> turning and looking for the door with YOLO instead")
            if turn_and_look(mem, ctx["frame"], summary):
                return
    save_result(best, summary)
    print("The drone is HOVERING, facing the doorway. (Next: approach.)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped - drone HOVERING. Take over on the phone.")
    except RuntimeError as e:
        print("\nERROR:", e, "\nDrone HOVERING. Take over on the phone.")
    finally:
        search_report()                                  # the search result also after Ctrl+C
