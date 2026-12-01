# ============================================================
# mission2_route.py  -  DRONE 2: corridor -> living room, FOLLOWING THE FURNITURE (Nov 21)
#
# Start (photo Nov 21): in the corridor after door 2, facing ALONG the corridor toward the white door at its
# end (radiator on the right, the opening to the living room on the left, the TV seen past the wall).
#
# 1) LEAVE THE CORRIDOR BY ITSELF (no fixed route):
#    * fly along the corridor (straight pushes, slide away from a close wall)
#    * a CLOSED door ahead = NOT a way: it never flies to it. When it is big (the corridor ends there) the drone
#      turns to the OPEN side (the side with fewer SLAM dots = no wall) with push + turn steps
#    * the way to go = where the camera sees a ROOM: furniture (tv, sofa, chair, dining table).
#      Seen and the way there is open -> it locks on it and flies to it (that brings it into the living room)
#    * no furniture seen at all: after turning away from the closed door, 6 free pushes (nothing close, no
#      closed door ahead) = it is in the open place
# 2) SCAN the open place: a BIG CIRCLE (push + turn every step, never in place). Everything YOLO sees is saved
#    in Release\scan_seen.csv (what, where, SLAM heading) - next week the SEARCH uses it.
#    -> MISSION DONE: HOVER.  (FURNITURE_LEGS = True: instead on to the SOFA and the DINING TABLE)
# Change ROUTE / ROOM_CUES below if the order / turn sides / stop sizes are wrong.
#
# How each leg flies (the same pieces that work for drone 1):
#   * the thing is off the middle -> FORWARD + TURN toward it together (a full push, then the turn; never a
#     turn in place, no slides): > 20 deg off -> bigger turn (0.20 s), 8-20 deg -> small turn (0.15 s)
#   * in the middle                              -> push forward
#   * stop when its box is STOP_W wide in 2 pictures in a row (size in the picture = distance; nearC is NOT used,
#     it counts dots, and near furniture it is always high)
#   * not seen -> search: small push + small turn to the leg's side, look after every step
#   * in the corridor only: a wall close on one side (SLAM nearL / nearR) -> slide away from it (max 3)
#
# Needs running: the SLAM program (nav_status.txt, door_frame.txt) and door_watch.py (the version with YOLOv8:
# it writes det_merged.txt = the YOLOv8 + YOLOE boxes of every picture; tv / couch / dining table come from YOLOv8).
# RUN:   python mission2_route.py            (--dry-run = only look and print, never move)
# Next week: the SEARCH word (stop when the thing you typed is found) plugs in here.
# ============================================================
import argparse
import math
import os
import sys
import time

RELEASE = r"C:\Users\User\ORB_SLAM3\build_vs2022\Release"
NAV = os.path.join(RELEASE, "nav_status.txt")
DW_STATUS = os.path.join(RELEASE, "door_status.txt")
MERGED = os.path.join(RELEASE, "det_merged.txt")
FRAME_META = os.path.join(RELEASE, "door_frame.txt")

# ---- the route ----
# ---- 1) leave the corridor: what counts as "a room is THERE" (label: stop when this wide) ----
ROOM_CUES = {"tv": 0.24, "couch": 0.32, "sofa": 0.32, "chair": 0.20, "dining table": 0.26,
             "bed": 0.35, "bench": 0.26, "refrigerator": 0.20, "oven": 0.20, "potted plant": 0.15}
#            Nov 21 (3rd flight): the TV box was only 31% wide with the drone right in front of the TV cabinet
#            (~0.5 m) - YOLO boxes here are much SMALLER than the real size -> all stop sizes x0.6 (TV 40 -> 24%)
#            any of these FURNITURE = "a room is there" (label: arrived when this wide in the picture)
# Nov 21 (first flight: "done" after 2 pushes): NOT "hallway" / "open doorway" / "corridor" - standing IN the
# corridor, YOLOE calls the corridor itself "hallway" (a wide box) -> it thought it had arrived at once.
# Only FURNITURE says "a room is there".
CUE_MIN_SCORE = 0.30
CLOSED_WORDS = ("closed door", "door")
CLOSED_AHEAD_DEG = 25.0      # a closed door within +-25 deg ...
CLOSED_AHEAD_W = 0.16        # ... and this wide = the corridor ends there: NOT a way (Nov 21: the end door box was
                             #   only 10-18% wide all the way to the door -> 30% never came; 16% = about 1 m before it)
CUE_SIDE_DEG = 33.0          # Nov 21 (2nd flight: flew past the living room to the end door): a room cue seen this far
                             #   to the SIDE (and growing) = the drone is now BESIDE the opening -> turn into it now.
                             #   (from the take-off spot the TV was at -26..-31 deg = still behind the wall corner)
PASSED_MISSES = 4            # a room cue seen to the side, then NOT seen for 4 steps = it flew PAST the opening ->
                             #   turn to that side (like at a closed door)
CUE_GO_DEG = 10.0            # a room cue almost STRAIGHT ahead (+-10 deg) -> go to it now. Further to the side -> first
                             #   fly on to the end of the corridor (Nov 21: the TV was seen at -26 deg from the start,
                             #   PAST the corner of the wall - going to it there = into the wall corner, then it lost it)
CORRIDOR_PUSHES_MAX = 40     # safety: this many plain pushes along the corridor and still nothing -> STOP, hover
                             #   (Nov 21: 45 pushes went right up to the end door - its YOLO box stayed 10-18% wide,
                             #   so "closed door 30% wide" never came)
CORRIDOR_MAX = 60            # at most this many steps to leave the corridor
OPEN_PUSHES = 6              # after turning away from the closed door: this many free pushes (nothing close, no
                             #   closed door ahead) = it is IN THE OPEN PLACE, even if no furniture was seen
OPEN_NEAR_MAX = 300          # "nothing close" = SLAM nearC under this
OPEN_MIN_TURN = 14           # turn at least 14 push + turn steps (~70 deg) away from the closed door before pushing into
                             #   the open side (a plain white wall has few dots: nearC alone cannot see it)
SCAN_AFTER = True            # in the open place: a BIG CIRCLE scan (push + turn every step), then HOVER
SCAN_SIDE = None             # "left" / "right" = the circle always turns that way first; None = the side with fewer dots
SCAN_STEPS = 72              # ~5 deg each = one full circle
SCAN_FWD_S = 0.45            # Nov 26: 0.35 -> 0.45 = a BIGGER circle (~30% wider: reaches the kitchen side + far corners)
SCAN_TURN_S = 0.20           # turn part (~5 deg)
SCAN_WAIT_S = 0.6            # wait after each step so SLAM sees the new view
SCAN_CLOSE = 650             # nearC this high -> short push BACK with the turn (at most 2 in a row, then forward again)
SCAN_BACK_S = 0.20
SCAN_LOG = os.path.join(RELEASE, "scan_seen.csv")
ENTER_FIXED = 35             # Nov 21 (6th flight: "it almost entered the living room"): after turning into the room,
                             #   35 pushes in (following the furniture, steering + obstacle checks), then GO TO THE SOFA
ENTER_TOO_CLOSE = 0.30       # ...unless the furniture it follows is already this wide (close) -> stop earlier
GO_TO_SOFA = True            # then fly to the SOFA (= the middle of the room) and start the circle THERE
ENTER_BY_SIZE = False         # Nov 21 (6th flight): "no closed door in the picture" said "inside" too EARLY (after 21
                             #   pushes, still at the edge). The good flight (21:33) simply kept FOLLOWING the TV:
                             #   15% -> 24% wide took ~23 pushes and then it was well inside the living room.
                             #   True = inside when the furniture is its ROOM_CUES size (TV 24%) - the no-door rule is off
ENTER_MAX = 50               # Nov 21 (5th flight: 8 pushes and still at the END of the corridor -> circle there):
                             #   go on pushing toward the furniture (up to 25) until NO closed door is in the picture
                             #   any more (2 pictures in a row) = it is really inside the room
ENTER_PUSHES = 20             # Nov 21: the GOAL is the open place, NOT the furniture. Furniture seen + turned toward
                             #   it (in the middle) = it is IN the room -> only this many pushes forward, then the
                             #   big circle starts (the sofa / TV are just signs that the room is there)
# ---- OBSTACLES (Nov 21): something in the way ahead -> go AROUND it (slide to the free side), never push into it ----
OBST_DEG = 20.0              # a YOLO box whose middle is within +-20 deg ...
OBST_W = 0.35                # ... and that is this wide (close) = in the way
OBST_NEAR = 900              # or SLAM nearC this high (higher than 650: nearC counts dots, furniture always has many)
OBST_USE_YOLO = False        # Nov 26 14:00: obstacles by SLAM dots ONLY (nearC). True = also a big YOLO box in front.
OBST_W_LABEL = {"tv": 0.22}  # Nov 26: the TV box is SMALL even when close (max ~31%) -> at 35% it was never an obstacle
                             #   and the drone flew into it. A TV 22% wide in front = in the way.
OBST_SKIP = ("wall", "hallway", "corridor", "open doorway")   # not obstacles
OBST_SLIDES_MAX = 3          # at most 3 slides to get around it; still blocked -> no push this time
SCAN_BACK_FIRST = 4          # before the circle: 4 short pushes BACK (the way it came = free) -> room in front of it
FURNITURE_LEGS = False       # the MISSION = leave the corridor into the open place, then HOVER.
                             #   True = then also fly on to the sofa and the dining table (ROUTE below)

ROUTE = [
    dict(name="SOFA", labels=("couch", "sofa"), min_score=0.30, stop_w=0.32,
         turn="right", max_steps=40, corridor=False),
    dict(name="DINING TABLE", labels=("dining table", "table"), min_score=0.30, stop_w=0.45,
         turn="right", max_steps=40, corridor=False),
]

# ---- moves (same sizes as drone 1) ----
PUSH_S = 0.25          # one push forward
STEP_FWD_S = 0.14      # the push part of a push + turn step
STEP_TURN_S = 0.20     # the turn part of a push + turn step (~5 deg)
NUDGE_S = 0.15         # small turn while following (always together with a push)
SLIDE_S = 0.30         # one slide left/right
WAIT_S = 0.9           # wait after each move (video delay)

CENTER_DEG = 8.0       # within this -> push straight
SLIDE_DEG = 20.0       # more than this off -> forward + BIGGER turn; 8-20 deg -> forward + small turn
SLIDE_RUN_MAX = 4      # after 4 slides in a row and still off the middle -> push + turn together instead
CLOSE_N = 2            # STOP_W in this many pictures in a row = arrived
MISSES_MAX = 4         # lost this many pictures in a row -> search again (or arrived, if it was almost big enough)
SEARCH_MAX = 40        # at most this many search steps per leg (~200 deg)
NO_SEE_PUSHES = 4      # leg without a turn side (corridor): not seen -> at most this many plain pushes, then stop

WALL_CLOSE = 650       # corridor: nearL / nearR this high (and the other side under half) = a wall close on that side
WALL_SLIDES_MAX = 3

# ---- 0) CLIMB FIRST (same as drone 1's circle: 11 nudges up of 0.30 s, 1 s apart) ----
OUT_BY_WALLS = True          # Nov 26: "how does it know it is OUT of the corridor?" -> the WALLS: in the corridor
OUT_WALL_FRAC = 0.40         #   SLAM sees many dots close on the LEFT + RIGHT (the walls). Inside the room the sides
OUT_RUN = 3                  #   are open: nearL+nearR below 40% of the corridor's value, 3 pushes in a row = OUT
OUT_MIN_PUSHES = 8           #   (not before 8 pushes), then OUT_EXTRA more pushes to be well inside
OUT_EXTRA = 6
CORR_SIDES = []              # nearL + nearR measured while flying along the corridor
SCAN_MODE = "left_right"     # Nov 26 (2nd) - CHOSEN: left first, then the big circle right.: "halves" = go to the SOFA, then HALF a circle LEFT + HALF a circle RIGHT
                             #   "left_right" = a few steps to the LEFT first, then a big circle to the RIGHT
                             #   "free" = follow the free space (used too much battery), "circle" = the old big circle
SOFA_GUIDE = True            # Nov 26 (3rd): the sofa is a GUIDE to the middle: face it, then SOFA_GUIDE_PUSHES pushes
SOFA_GUIDE_PUSHES = 14       # (Nov 26: 10 -> 14, a little further so the left turn sees the KITCHEN, not the sofa)   toward it (keeping it in the middle), NO pushes back after. Stops earlier if the sofa is
SOFA_GUIDE_STOP_W = 0.80     # (0.70 -> 0.80 so the extra pushes really happen)   this wide (very close) or something blocks the way. Then the scan starts there.
KITCHEN_SCAN = False         # Nov 26 (4th: OFF - battery 46% after the mission) -: after the living room, go to the KITCHEN (open to it) and scan there too
KITCHEN_LABELS = ("dining table", "sink", "oven", "microwave", "refrigerator")
KITCHEN_SIDE = "left"        # where to search if the living-room scan did not see the kitchen (photo: past the
                             #   leather sofa, with the dining table)
KITCHEN_GUIDE_PUSHES = 12    # pushes toward the kitchen thing (dining table / sink ...)
KITCHEN_SCAN_STEPS = 48      # a smaller circle there (~240 deg) - battery
KITCHEN_HEAD = None          # SLAM heading where a kitchen thing was seen best during the living-room scan
KITCHEN_BEST = 0.0
HALF_STEPS = 30              # steps per half (~5 deg each = ~150 deg) - 60 steps in all (battery)
LEFT_FIRST_STEPS = 16        # Nov 26 (5th): 8 -> 16 = turn MORE LEFT first (toward the kitchen), so the circle RIGHT starts where it sees ALL spots incl. the kitchen
SOFA_ARRIVE_ANY_W = 0.45     # Nov 26: the sofa this wide = arrived, even if not in the middle (it got to 66% before)
FREE_SKIP_SOFA = True        # with the free scan: do NOT fly to the sofa first (it got 66% close and the circle hit it)
FREE_MAX_STEPS = 100         # safety limit
FREE_TARGET_DEG = 360.0      # done after the heading turned this much (SLAM), or ~5 deg per step counted when lost
FREE_FWD_S = 0.30            # push part of a step
FREE_TURN_S = 0.20           # normal turn part (~5 deg)
FREE_TURN_SMALL_S = 0.08     # small turn when the turning side is crowded (it moves along, away from the furniture)
FREE_TURN_BIG_S = 0.30       # bigger turn toward the FREE side when blocked ahead
FREE_CLOSE = 650             # nearC this high = blocked ahead
FREE_SIDE_CROWD = 300        # near dots on the turning side this many (and 2x the other side) = crowded side
LOOK_AROUND = True           # Nov 26: after the 35 pushes, LOOK AROUND (it faced only the TV, never saw the rest)
LOOK_SIDE_STEPS = 12         # push + turn steps to EACH side (~5 deg each = ~60 deg): first LEFT, then RIGHT past the start
LIVING_TYPES = 2             # this many DIFFERENT furniture types seen = "I am in the living room"
LOOK_MIN_SCORE = 0.30
FURNITURE_TYPES = {"tv": "tv", "couch": "sofa", "sofa": "sofa", "chair": "chair", "dining table": "table",
                   "table": "table", "bench": "bench", "refrigerator": "kitchen", "oven": "kitchen",
                   "microwave": "kitchen", "sink": "kitchen", "potted plant": "plant", "cabinet": "cabinet"}
CLIMB_FIRST = True
CLIMB_STEPS = 11
SCAN_HIGH_NUDGES = 4         # (Nov 26 14:01: 6 -> 4) Nov 26: before the scan, climb 6 more nudges (~0.5 m) so the SOFA is UNDER the drone
SCAN_HIGH_SKIP = ("couch", "sofa", "bed")   # ... and then a sofa box is NOT an obstacle any more (it is below)
HIGH = False                 # True after that climb
UP_S = 0.30
CLIMB_EVERY_S = 1.0
INIT_SLIDES_MAX = 6          # after the climb SLAM not tracking yet -> small slides left/right to start its map

dc = None
ARRIVED_CLOSE = False        # True = it stopped CLOSE to furniture (by size) -> back off before the circle


def climb_first(dry):
    print(f"\n=== 0. CLIMB to head height first ({CLIMB_STEPS} nudges up) ===")
    for i in range(CLIMB_STEPS, 0, -1):
        if i == CLIMB_STEPS or i % 4 == 0:
            print(f"  rising ({i} nudges left)")
        if not dry:
            dc.up(UP_S)
        time.sleep(CLIMB_EVERY_S)
    time.sleep(1.5)                                  # settle before moving on
    k = 0
    while read_near() is None and k < INIT_SLIDES_MAX:
        k += 1
        side = "left" if k % 2 else "right"
        print(f"  SLAM not tracking yet -> small slide {side} so it can start its map ({k}/{INIT_SLIDES_MAX})")
        if not dry:
            (dc.move_left if side == "left" else dc.move_right)(SLIDE_S)
        time.sleep(1.5)
    print("  SLAM is tracking" if read_near() is not None else
          "  SLAM still not tracking - going on with the camera only (no wall slides)")


def read_line(path):
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return ""


def read_near():
    p = read_line(NAV).split(",")
    try:
        if int(p[0]) != 1:
            return None
        return int(p[8]), int(p[9]), int(p[10])
    except (ValueError, IndexError):
        return None


def lens():
    """picture width, fx, cx from door_frame.txt (the SLAM program writes them)"""
    p = read_line(FRAME_META).split(",")
    try:
        w, fx, cx = int(p[14]), float(p[16]), float(p[17])
        if w > 0 and fx > 0:
            return w, fx, cx
    except (ValueError, IndexError):
        pass
    return 1018, 562.9, 516.5


def look(after_t, timeout=5.0):
    """the boxes (label, score, x1, x2) of the first picture taken after after_t, or None (door_watch not running)"""
    t_end = time.time() + timeout
    while time.time() < t_end:
        s = read_line(DW_STATUS).split(",")
        m = read_line(MERGED)
        try:
            seq, t_pic = int(s[0]), float(s[1])
            mseq, body = m.split(";", 1)
            if int(mseq) == seq and t_pic >= after_t:
                boxes = []
                for b in body.split("|"):
                    f = b.split(",")
                    if len(f) >= 7:
                        boxes.append((f[0].strip().lower(), float(f[1]), float(f[3]), float(f[5])))
                return seq, boxes
        except (ValueError, IndexError):
            pass
        time.sleep(0.1)
    return None


def find(leg, boxes, last_ang):
    """the leg's thing in this picture: dict(angle, w, label, score) or None. Several -> the one nearest the last
    angle (if known), else the biggest."""
    w_px, fx, cx = lens()
    hits = []
    for label, score, x1, x2 in boxes:
        if label in leg["labels"] and score >= leg["min_score"]:
            u = 0.5 * (x1 + x2)
            hits.append(dict(angle=math.degrees(math.atan((u - cx) / fx)), w=(x2 - x1) / w_px,
                             label=label, score=score))
    if not hits:
        return None
    if last_ang is not None:
        return min(hits, key=lambda h: abs(h["angle"] - last_ang))
    return max(hits, key=lambda h: h["w"])


def obstacle_ahead(boxes, ignore=()):
    """(blocked, free_side, why). Blocked = a close object in the middle of the picture (YOLO) or many SLAM dots
    right ahead. free_side = the side to slide to: away from the object (YOLO), else the side with fewer dots."""
    nr = read_near()
    for h in (sorted(boxes_hits(boxes, tuple({b[0] for b in boxes}), 0.30), key=lambda h: -h["w"])
              if OBST_USE_YOLO else []):
        if h["label"] in OBST_SKIP or h["label"] in ignore or (HIGH and h["label"] in SCAN_HIGH_SKIP):
            continue
        if abs(h["angle"]) <= OBST_DEG and h["w"] >= OBST_W_LABEL.get(h["label"], OBST_W):
            side = "right" if h["angle"] < 0 else "left"            # object on the left -> go right
            return True, side, f"{h['label']} {h['w'] * 100:.0f}% wide at {h['angle']:+.0f} deg"
    if nr is not None and nr[1] >= OBST_NEAR:
        side = "left" if nr[0] <= nr[2] else "right"
        return True, side, f"many dots right ahead (nearC={nr[1]})"
    return False, None, ""


def safe_push(push_s, ignore=(), boxes=None):
    """push forward, but first go AROUND anything in the way (slides to the free side). Returns True if it pushed."""
    for k in range(OBST_SLIDES_MAX + 1):
        if boxes is None:
            r = look(time.time(), timeout=3.0)
            boxes = r[1] if r else []
        blocked, side, why = obstacle_ahead(boxes, ignore)
        if not blocked:
            dc.forward(push_s)
            return True
        if k == OBST_SLIDES_MAX:
            print(f"     still something in the way ({why}) after {OBST_SLIDES_MAX} slides -> NO push this time")
            return False
        print(f"     OBSTACLE ahead: {why} -> slide {side}")
        (dc.move_left if side == "left" else dc.move_right)(SLIDE_S)
        time.sleep(WAIT_S)
        boxes = None
    return False


def follow_turn(right, a):
    """Nov 21: furniture off the middle -> TURN toward it while KEEPING FORWARD (a full push, then the turn), no
    slides. Far off (> 20 deg) -> a bigger turn, a bit off (8-20 deg) -> a small one."""
    turn_s = STEP_TURN_S if a > SLIDE_DEG else NUDGE_S
    print(f" -> forward + turn {'right' if right else 'left'} ({'big' if a > SLIDE_DEG else 'small'})")
    dc.forward(PUSH_S); time.sleep(0.15)
    (dc.rotate_right if right else dc.rotate_left)(turn_s)


def wall_slide(slides):
    nr = read_near()
    if nr is None or slides >= WALL_SLIDES_MAX:
        return slides
    if nr[0] >= WALL_CLOSE and nr[2] < nr[0] / 2:
        print(f"     wall close on the LEFT (nearL={nr[0]}) -> slide right")
        dc.move_right(SLIDE_S); time.sleep(WAIT_S); return slides + 1
    if nr[2] >= WALL_CLOSE and nr[0] < nr[2] / 2:
        print(f"     wall close on the RIGHT (nearR={nr[2]}) -> slide left")
        dc.move_left(SLIDE_S); time.sleep(WAIT_S); return slides + 1
    return slides


def search(leg, dry):
    """small push + small turn to the leg's side until the thing is seen (2 pictures in a row)"""
    side = leg["turn"]
    rot = (dc.rotate_left if side == "left" else dc.rotate_right) if dc else None
    for i in range(1, SEARCH_MAX + 1):
        t = time.time()
        r = look(t - 0.1)
        if r is None:
            print("  (no pictures from door_watch - is it running?)"); return None
        h = find(leg, r[1], None)
        if h is not None:
            r2 = look(time.time())
            h2 = find(leg, r2[1], h["angle"]) if r2 else None
            if h2 is not None:
                print(f"  {leg['name']} SEEN: {h2['label']} {h2['score']:.2f} at {h2['angle']:+.0f} deg, "
                      f"{h2['w'] * 100:.0f}% wide (search step {i - 1})")
                return h2
        if side is None:
            if i > NO_SEE_PUSHES:
                return None
            print(f"  {leg['name']} not seen -> one push forward ({i}/{NO_SEE_PUSHES})")
            if not dry:
                dc.forward(PUSH_S); time.sleep(WAIT_S)
            continue
        if i % 5 == 1:
            print(f"  {leg['name']} not seen -> small push + small turn {side} (step {i}/{SEARCH_MAX})")
        if not dry:
            dc.forward(STEP_FWD_S); time.sleep(0.15)
            rot(STEP_TURN_S); time.sleep(WAIT_S)
    return None


def boxes_hits(boxes, words, min_score):
    w_px, fx, cx = lens()
    out = []
    for label, score, x1, x2 in boxes:
        if label in words and score >= min_score:
            u = 0.5 * (x1 + x2)
            out.append(dict(angle=math.degrees(math.atan((u - cx) / fx)), w=(x2 - x1) / w_px, label=label,
                            score=score, x1=x1, x2=x2))
    return out


def leave_corridor(dry):
    """fly along the corridor until a ROOM is seen (furniture / open doorway), never toward a closed door.
    Returns the cue it arrived at (label) or None."""
    print("\n=== 1. LEAVE THE CORRIDOR: find the OPEN way into a room (a closed door is NOT a way) ===")
    lock, slides, misses, close, turned, slide_run, free = None, 0, 0, 0, 0, 0, 0
    turned_side = "left"
    corr_pushes = 0
    enter = 0                            # straight pushes toward the room's furniture (no closed door ahead)
    side_cue, side_gone = None, 0        # the last room cue seen to the SIDE ("left"/"right"), steps since
    for step in range(1, CORRIDOR_MAX + 1):
        r = look(time.time())
        if r is None:
            print("  (no pictures from door_watch - is it running?)"); return None
        boxes = r[1]
        closed = [h for h in boxes_hits(boxes, CLOSED_WORDS, 0.15)
                  if abs(h["angle"]) <= CLOSED_AHEAD_DEG]
        closed_big = max((h["w"] for h in closed), default=0.0)
        # a room cue that is NOT inside a closed door's box (pictures on a door are not a room)
        cues = [h for h in boxes_hits(boxes, tuple(ROOM_CUES), CUE_MIN_SCORE)
                if not any(c["x1"] <= 0.5 * (h["x1"] + h["x2"]) <= c["x2"] for c in closed)]
        if lock is not None:
            same = [h for h in cues if h["label"] == lock["label"] and abs(h["angle"] - lock["angle"]) <= 20]
            cue = min(same, key=lambda h: abs(h["angle"] - lock["angle"])) if same else None
        else:
            cue = max(cues, key=lambda h: h["score"]) if cues else None
        txt = (f"closed door ahead {closed_big * 100:.0f}% wide" if closed_big else "no closed door ahead") + \
              (f", room: {cue['label']} {cue['score']:.2f} at {cue['angle']:+.0f} deg {cue['w'] * 100:.0f}% wide"
               if cue else ", no room seen")
        print(f"  step {step}: {txt}", end="")
        if lock is None:                                # still in the corridor: remember how close its walls look
            nrw = read_near()
            if nrw is not None:
                CORR_SIDES.append(nrw[0] + nrw[2])
        if cue is not None and abs(cue["angle"]) >= 20:
            side_cue, side_gone = ("left" if cue["angle"] < 0 else "right"), 0
        elif cue is None and side_cue is not None:
            side_gone += 1
        passed = side_cue is not None and side_gone >= PASSED_MISSES
        ended = closed_big >= CLOSED_AHEAD_W or passed
        if dry:
            print("   (dry run)"); time.sleep(1.0); continue
        if cue is not None and (lock is not None or abs(cue["angle"]) <= CUE_GO_DEG
                                or abs(cue["angle"]) >= CUE_SIDE_DEG or ended or turned):
            if lock is None:
                print(f"\n  -> a ROOM is there ({cue['label']}) -> going to it", end="")
            lock, misses = cue, 0
            stop_w = ROOM_CUES.get(cue["label"], 0.45)
            a, right = abs(cue["angle"]), cue["angle"] > 0
            close = close + 1 if (cue["w"] >= stop_w and a <= SLIDE_DEG) else 0
            if close < CLOSE_N and a <= CENTER_DEG and ENTER_PUSHES:
                # Nov 21 (4th flight): it said "facing into the room" with the TV still at -19 deg = it was still in the
                # corridor, the 8 pushes went down the corridor to the end door. Now: only when the furniture is in
                # the MIDDLE (+-8 deg), and during the pushes it keeps the furniture in the middle (forward + turn).
                # facing into the room now -> a little forward, then the scan (do NOT fly all the way to the furniture)
                print(f"\n  -> facing INTO THE ROOM ({cue['label']} ahead) -> following it in "
                      + (f"pushes until the corridor WALLS are gone + {OUT_EXTRA} (or until it is {ENTER_TOO_CLOSE * 100:.0f}% wide)" if ENTER_FIXED and OUT_BY_WALLS else
                         f"{ENTER_FIXED} pushes (or until it is {ENTER_TOO_CLOSE * 100:.0f}% wide)" if ENTER_FIXED else
                         f"until it is {stop_w * 100:.0f}% wide" if ENTER_BY_SIZE else
                         f"(at least {ENTER_PUSHES} pushes, until no closed door is seen)") + f" (max {ENTER_MAX}), then the scan")
                last_a = cue["angle"]
                no_door = 0
                p_start = read_xz()
                cs = sorted(CORR_SIDES)
                corr_ref = cs[len(cs) // 2] if len(cs) >= 3 else None     # median nearL+nearR in the corridor
                open_run, out_at = 0, None
                if OUT_BY_WALLS:
                    print(f"     (corridor walls: nearL+nearR ~{corr_ref} from {len(cs)} steps - OUT when the sides "
                          f"drop below {OUT_WALL_FRAC * 100:.0f}% of that)" if corr_ref else
                          "     (no corridor wall measure - using the fixed pushes)")
                for j in range(max(ENTER_MAX, ENTER_FIXED + 1)):
                    r2 = look(time.time(), timeout=3.0)
                    if r2 is not None and j >= ENTER_PUSHES and not ENTER_BY_SIZE and not ENTER_FIXED:
                        # Nov 26: this 'no closed door' rule stopped it after 21 pushes although ENTER_FIXED=35
                        # (still at the corridor's end). With ENTER_FIXED it is OFF: the 35 pushes always happen.
                        any_door = boxes_hits(r2[1], CLOSED_WORDS, 0.15)
                        no_door = 0 if any_door else no_door + 1
                        if no_door >= 2:
                            print(f"     no closed door in the picture any more -> INSIDE the room ({j} pushes)")
                            break
                    h2 = None
                    if r2 is not None:
                        same2 = [h for h in boxes_hits(r2[1], (cue["label"],), CUE_MIN_SCORE)
                                 if abs(h["angle"] - last_a) <= 20]
                        h2 = max(same2, key=lambda h: h["w"]) if same2 else None
                        cl2 = [h for h in boxes_hits(r2[1], CLOSED_WORDS, 0.15) if abs(h["angle"]) <= CLOSED_AHEAD_DEG]
                        if cl2 and max(h["w"] for h in cl2) >= CLOSED_AHEAD_W and h2 is None:
                            print("     a CLOSED door ahead, no room -> stop pushing (not into the door)")
                            break
                    if OUT_BY_WALLS and corr_ref and out_at is None:
                        nrw = read_near()
                        if nrw is not None:
                            sides = nrw[0] + nrw[2]
                            open_run = open_run + 1 if sides < OUT_WALL_FRAC * corr_ref else 0
                            if j % 3 == 0 or open_run:
                                print(f"     (walls: nearL+nearR={sides}, corridor was ~{corr_ref:.0f} -> "
                                      f"{'OPEN sides ' + str(open_run) + '/' + str(OUT_RUN) if open_run else 'still walls'})")
                            if open_run >= OUT_RUN and j >= OUT_MIN_PUSHES:
                                out_at = j
                                print(f"     -> the walls are GONE on both sides = OUT OF THE CORRIDOR (push {j}). "
                                      f"{OUT_EXTRA} more pushes to be well inside")
                    if out_at is not None and j >= out_at + OUT_EXTRA:
                        print(f"     OUT of the corridor + {OUT_EXTRA} pushes -> INSIDE the living room ({j} pushes)")
                        break
                    if ENTER_FIXED and j >= ENTER_FIXED and out_at is None and not (OUT_BY_WALLS and corr_ref):
                        print(f"     {ENTER_FIXED} pushes into the room -> INSIDE the room")
                        break
                    if ENTER_FIXED and j >= ENTER_FIXED and out_at is None and OUT_BY_WALLS and corr_ref \
                            and j >= max(ENTER_MAX, ENTER_FIXED + 1) - 1:
                        print(f"     {j} pushes and the walls are still close -> stop pushing here (safety)")
                        break
                    if h2 is not None and h2["w"] >= (ENTER_TOO_CLOSE if ENTER_FIXED else stop_w):
                        print(f"     the {cue['label']} is {h2['w'] * 100:.0f}% wide -> INSIDE the room ({j} pushes)")
                        break
                    if h2 is not None and abs(h2["angle"]) > CENTER_DEG:
                        last_a = h2["angle"]
                        print(f"     push {j + 1}: {cue['label']} at {h2['angle']:+.0f} deg", end="")
                        follow_turn(h2["angle"] > 0, abs(h2["angle"]))   # keep it in the middle while going in
                        time.sleep(WAIT_S)
                        continue
                    if h2 is not None:
                        last_a = h2["angle"]
                    # Nov 21: print what it sees on every push (to see WHERE it really goes)
                    pz = read_xz()
                    moved = (f", moved {((pz[0] - p_start[0]) ** 2 + (pz[1] - p_start[1]) ** 2) ** 0.5:.2f} SLAM units"
                             if pz and p_start else "")
                    seen_txt = (f"{cue['label']} at {h2['angle']:+.0f} deg {h2['w'] * 100:.0f}% wide" if h2 is not None
                                else f"{cue['label']} not seen")
                    nd = len(boxes_hits(r2[1], CLOSED_WORDS, 0.15)) if r2 else 0
                    print(f"     push {j + 1}  ({seen_txt}, closed doors in picture: {nd}{moved})")
                    if not safe_push(PUSH_S, boxes=r2[1] if r2 else None):
                        print("     the way into the room is blocked -> the scan starts here")
                        break
                    time.sleep(WAIT_S)
                print("  -> IN THE OPEN PLACE")
                return "open place (" + cue["label"] + ")"
            if close >= CLOSE_N:
                print(f"\n  -> IN THE ROOM: at the {cue['label']} ({cue['w'] * 100:.0f}% wide)")
                global ARRIVED_CLOSE
                ARRIVED_CLOSE = True
                return cue["label"]
            if a > CENTER_DEG:
                follow_turn(right, a)
            else:
                slide_run = 0
                if closed_big < CLOSED_AHEAD_W / 2:
                    enter += 1                      # straight into the room, no closed door ahead
                print(f" -> push" + (f" into the room ({enter}/{ENTER_PUSHES})" if enter else ""))
                dc.forward(PUSH_S)
                if enter >= ENTER_PUSHES:
                    time.sleep(WAIT_S)
                    print(f"  -> IN THE OPEN PLACE: the {cue['label']} is straight ahead and it flew {ENTER_PUSHES} "
                          f"pushes into the room -> START THE SCAN here (not going all the way to the {cue['label']})")
                    return "open place"
        elif lock is not None:
            misses += 1
            print(f" (lost the {lock['label']} {misses}/{MISSES_MAX})")
            if misses >= MISSES_MAX:
                if lock["w"] >= 0.8 * ROOM_CUES.get(lock["label"], 0.45):
                    print(f"  lost it while already big = close -> IN THE ROOM"); return lock["label"]
                lock = None                              # look for any room cue again
            continue
        elif closed_big >= CLOSED_AHEAD_W or (passed and not turned):
            # the corridor ends at a CLOSED door (not a way) or it flew PAST the room it saw: turn to the OPEN side
            # (the side where the room was seen; else the side with fewer SLAM dots = no wall there)
            nr = read_near()
            if turned:
                side = turned_side
            elif passed:
                side = side_cue
                print(f" (the room was on the {side.upper()} and is gone = flew PAST it)", end="")
            else:
                side = "left" if (nr is None or nr[0] <= nr[2]) else "right"
            turned_side = side                           # keep turning the SAME way (no left-right zigzag)
            turned += 1
            free = 0
            print(f" -> {'CLOSED door = not a way' if closed_big >= CLOSED_AHEAD_W else 'turn into the room'}: "
                  f"small push + turn {side} (open side, nearL/R="
                  f"{nr[0] if nr else '-'}/{nr[2] if nr else '-'})")
            dc.forward(STEP_FWD_S); time.sleep(0.15)
            (dc.rotate_left if side == "left" else dc.rotate_right)(STEP_TURN_S)
        else:
            if turned:
                # it already turned away from the closed door: the way in front is the open side
                nr = read_near()
                if turned >= OPEN_MIN_TURN and nr is not None and nr[1] < OPEN_NEAR_MAX:
                    free += 1
                    print(f" -> push into the OPEN side ({free}/{OPEN_PUSHES}, nearC={nr[1]})")
                    dc.forward(PUSH_S)
                    if free >= OPEN_PUSHES:
                        time.sleep(WAIT_S)
                        print("  -> IN THE OPEN PLACE (free way, no closed door ahead)")
                        return "open place"
                else:
                    turned += 1
                    why = (f"turned {turned - 1}/{OPEN_MIN_TURN} steps" if turned - 1 < OPEN_MIN_TURN
                           else f"something close (nearC={nr[1] if nr else '-'})")
                    print(f" -> {why}: small push + turn {turned_side} on")
                    dc.forward(STEP_FWD_S); time.sleep(0.15)
                    dc.rotate_left(STEP_TURN_S) if turned_side == "left" else dc.rotate_right(STEP_TURN_S)
                time.sleep(WAIT_S)
                continue
            corr_pushes += 1
            if corr_pushes > CORRIDOR_PUSHES_MAX:
                print(f"\n  {CORRIDOR_PUSHES_MAX} pushes along the corridor and no way into a room -> STOP, HOVERING")
                return None
            print(" -> push along the corridor")
            slides = wall_slide(slides)
            safe_push(PUSH_S, ignore=CLOSED_WORDS, boxes=boxes)
        time.sleep(WAIT_S)
    print(f"  {CORRIDOR_MAX} steps and no room reached -> STOP, HOVERING - land it.")
    return None


def fly_leg(k, leg, dry):
    print(f"\n=== LEG {k}: go to the {leg['name']} ===")
    h = search(leg, dry)
    if h is None:
        print(f"  {leg['name']} NOT FOUND -> STOP, HOVERING - land it."); return False
    last_ang, last_w, misses, close, slides, slide_run = h["angle"], h["w"], 0, 0, 0, 0
    for step in range(1, leg["max_steps"] + 1):
        r = look(time.time())
        h = find(leg, r[1], last_ang) if r else None
        if h is None:
            misses += 1
            print(f"  {leg['name']} not seen in this picture ({misses}/{MISSES_MAX})")
            if misses >= MISSES_MAX:
                if last_w >= 0.8 * leg["stop_w"]:
                    print(f"  lost it while already big ({last_w * 100:.0f}%) = close -> ARRIVED")
                    return True
                h = search(leg, dry)
                if h is None:
                    print(f"  {leg['name']} lost -> STOP, HOVERING - land it."); return False
                misses = 0
            else:
                continue
        misses = 0
        last_ang, last_w = h["angle"], h["w"]
        a, right = abs(h["angle"]), h["angle"] > 0
        print(f"  {leg['name']}: {h['w'] * 100:3.0f}% wide, {h['angle']:+4.0f} deg  ({h['label']} {h['score']:.2f})", end="")
        close = close + 1 if ((h["w"] >= leg["stop_w"] and a <= SLIDE_DEG)
                              or (leg["name"] == "SOFA" and h["w"] >= SOFA_ARRIVE_ANY_W)) else 0
        if close >= CLOSE_N:
            print(f"\n  -> ARRIVED at the {leg['name']} ({h['w'] * 100:.0f}% wide)"); return True
        if dry:
            print("   (dry run)"); time.sleep(1.0); continue
        if a > CENTER_DEG:
            follow_turn(right, a)
        else:
            slide_run = 0
            print(" -> push")
            if leg["corridor"]:
                slides = wall_slide(slides)
            safe_push(PUSH_S, ignore=leg["labels"], boxes=r[1] if r else None)   # around anything in the way
        time.sleep(WAIT_S)
    print(f"  {leg['max_steps']} steps and not there -> STOP, HOVERING - land it.")
    return False


def read_xz():
    p = read_line(NAV).split(",")
    try:
        return (float(p[1]), float(p[3])) if int(p[0]) == 1 else None
    except (ValueError, IndexError):
        return None


def read_heading():
    p = read_line(NAV).split(",")
    try:
        return float(p[4]) if int(p[0]) == 1 else None
    except (ValueError, IndexError):
        return None


def big_circle(dry):
    """a big circle in the open place: small push + small turn every step (never a turn in place).
    Everything YOLO sees is written to scan_seen.csv (label, score, angle, SLAM heading) - for the SEARCH next week."""
    nr = read_near()
    side = "left" if (nr is not None and nr[0] < nr[2]) else "right"      # turn to the side with fewer dots
    if SCAN_SIDE in ("left", "right"):
        side = SCAN_SIDE
    rot = None if dry else (dc.rotate_left if side == "left" else dc.rotate_right)
    print(f"\n=== 2. SCAN THE OPEN PLACE: BIG CIRCLE to the {side.upper()} ({SCAN_STEPS} steps: push {SCAN_FWD_S} s "
          f"+ turn {SCAN_TURN_S} s each) ===")
    seen, back_run, lost = {}, 0, 0
    if not dry and SCAN_BACK_FIRST and ARRIVED_CLOSE:
        print(f"  first {SCAN_BACK_FIRST} short pushes BACK (it stopped close to the furniture) -> room for the circle")
        for _ in range(SCAN_BACK_FIRST):
            dc.backward(PUSH_S); time.sleep(WAIT_S)
    try:
        log = open(SCAN_LOG, "w")
        log.write("step,heading,label,score,angle_deg,w_frac\n")
    except OSError:
        log = None
    for i in range(1, SCAN_STEPS + 1):
        nr = read_near()
        if nr is None:
            t_end = time.time() + 3
            while read_near() is None and time.time() < t_end:
                time.sleep(0.5)
            nr = read_near()
            if nr is None:
                lost += 1
                print(f"  step {i}: SLAM lost ({lost}) - going on with the camera only")
        if not dry:
            rb = look(time.time(), timeout=2.0)
            blocked, free, why = obstacle_ahead(rb[1] if rb else [])
            if ((nr is not None and nr[1] >= SCAN_CLOSE) or blocked) and back_run < 2:
                back_run += 1
                print(f"  step {i}: OBSTACLE ahead ({why or f'nearC={nr[1]}'}) -> short push BACK with the turn")
                dc.backward(SCAN_BACK_S)
            elif blocked:
                back_run = 0
                print(f"  step {i}: still in the way ({why}) -> slide {free} with the turn (no push into it)")
                (dc.move_left if free == "left" else dc.move_right)(SLIDE_S)
            else:
                back_run = 0
                dc.forward(SCAN_FWD_S)
            time.sleep(0.15)
            rot(SCAN_TURN_S)
        t_stop = time.time()
        time.sleep(SCAN_WAIT_S)
        r = look(t_stop, timeout=3.0)
        if r is not None:
            hd = read_heading()
            w_px, fx, cx = lens()
            for label, score, x1, x2 in r[1]:
                if score < 0.30 or label == "wall":
                    continue
                ang = math.degrees(math.atan((0.5 * (x1 + x2) - cx) / fx))
                n, best = seen.get(label, (0, 0.0))
                seen[label] = (n + 1, max(best, score))
                if log:
                    log.write(f"{i},{'' if hd is None else f'{hd:.1f}'},{label},{score:.3f},{ang:.1f},"
                              f"{(x2 - x1) / w_px:.3f}\n")
        if i % 10 == 0:
            print(f"  step {i}/{SCAN_STEPS}")
    if log:
        log.close()
    print(f"  -> scan done (SLAM lost {lost} times). Seen during the scan:")
    for label, (n, best) in sorted(seen.items(), key=lambda kv: -kv[1][0]):
        print(f"     {label:<14} {n:3d} pictures, best {best:.2f}")
    print(f"  (all sightings saved in {SCAN_LOG})")


def free_scan(dry):
    """Nov 26 (option 2): SCAN BY FOLLOWING THE FREE SPACE. Every step = a push forward + a turn (never in place).
    It turns one way (the side with fewer dots at the start) all the way around, but:
      - blocked ahead (nearC >= FREE_CLOSE or a big YOLO box) -> short push BACK + a BIGGER turn toward the FREE side
      - the turning side crowded -> only a SMALL turn (it flies on, away from the furniture)
    Done when SLAM says the heading turned ~360 deg. Everything YOLO sees goes to scan_seen.csv."""
    nr = read_near()
    side = "left" if (nr is not None and nr[0] < nr[2]) else "right"
    print(f"\n=== SCAN: FOLLOW THE FREE SPACE, turning {side.upper()} (push + turn every step, up to "
          f"{FREE_MAX_STEPS} steps, until ~{FREE_TARGET_DEG:.0f} deg) ===")
    seen, back_run, lost, total = {}, 0, 0, 0.0
    last_h = read_heading()
    try:
        log = open(SCAN_LOG, "w")
        log.write("step,heading,label,score,angle_deg,w_frac\n")
    except OSError:
        log = None
    sgn = -1.0 if side == "left" else 1.0                 # heading: + is right
    for i in range(1, FREE_MAX_STEPS + 1):
        nr = read_near()
        if nr is None:
            lost += 1
        if not dry:
            rb = look(time.time(), timeout=2.0)
            blocked_y, free_y, why = obstacle_ahead(rb[1] if rb else [])
            nl, nc, nrr = nr if nr is not None else (0, 0, 0)
            blocked = blocked_y or nc >= FREE_CLOSE
            free_side = free_y if blocked_y else ("left" if nl <= nrr else "right")
            turn_side = side
            if blocked:
                turn_side = free_side
                if back_run < 2:
                    back_run += 1
                    print(f"  step {i}: blocked ({why or f'nearC={nc}'}) -> short push BACK + BIG turn {turn_side} "
                          f"(the free side)")
                    dc.backward(SCAN_BACK_S)
                else:
                    back_run = 0
                    print(f"  step {i}: still blocked -> slide {turn_side} + BIG turn {turn_side}")
                    (dc.move_left if turn_side == "left" else dc.move_right)(SLIDE_S)
                turn_s = FREE_TURN_BIG_S
            else:
                back_run = 0
                mine, other = (nl, nrr) if side == "left" else (nrr, nl)
                crowded = nr is not None and mine >= FREE_SIDE_CROWD and mine >= 2 * max(other, 1)
                turn_s = FREE_TURN_SMALL_S if crowded else FREE_TURN_S
                if crowded:
                    print(f"  step {i}: the {side} side is crowded (near {mine} vs {other}) -> push + SMALL turn")
                dc.forward(FREE_FWD_S)
            time.sleep(0.15)
            (dc.rotate_left if turn_side == "left" else dc.rotate_right)(turn_s)
        t_stop = time.time()
        time.sleep(SCAN_WAIT_S)
        h = read_heading()
        if h is not None and last_h is not None:
            d = (h - last_h + 180.0) % 360.0 - 180.0
            total += d * sgn                            # degrees turned toward the scan side
        elif h is None:
            total += 5.0                                # lost: count ~5 deg per step
        if h is not None:
            last_h = h
        r = look(t_stop, timeout=3.0)
        if r is not None:
            w_px, fx, cx = lens()
            for label, score, x1, x2 in r[1]:
                if score < 0.30 or label == "wall":
                    continue
                ang = math.degrees(math.atan((0.5 * (x1 + x2) - cx) / fx))
                n, best = seen.get(label, (0, 0.0))
                seen[label] = (n + 1, max(best, score))
                if log:
                    log.write(f"{i},{'' if h is None else f'{h:.1f}'},{label},{score:.3f},{ang:.1f},"
                              f"{(x2 - x1) / w_px:.3f}\n")
        if i % 10 == 0:
            print(f"  step {i}: turned ~{total:.0f} of {FREE_TARGET_DEG:.0f} deg")
        if total >= FREE_TARGET_DEG:
            print(f"  -> turned ~{total:.0f} deg = the whole room seen (step {i})")
            break
    if log:
        log.close()
    print(f"  -> scan done (SLAM lost in {lost} steps). Seen during the scan:")
    for label, (n, best) in sorted(seen.items(), key=lambda kv: -kv[1][0]):
        print(f"     {label:<14} {n:3d} pictures, best {best:.2f}")
    print(f"  (all sightings saved in {SCAN_LOG})")


def arc(side, steps, title, seen, log, step0=0, dry=False):
    """push + turn toward side every step (never in place); something close ahead -> short push BACK with the turn
    (at most 2 in a row), then slide to the free side. Logs everything YOLO sees."""
    rot = None if dry else (dc.rotate_left if side == "left" else dc.rotate_right)
    print(f"  --- {title}: turning {side.upper()} ({steps} steps)")
    back_run = 0
    for k in range(1, steps + 1):
        i = step0 + k
        nr = read_near()
        if not dry:
            rb = look(time.time(), timeout=2.0)
            blocked, free, why = obstacle_ahead(rb[1] if rb else [])
            if ((nr is not None and nr[1] >= SCAN_CLOSE) or blocked) and back_run < 2:
                back_run += 1
                print(f"  step {i}: OBSTACLE ahead ({why or f'nearC={nr[1]}'}) -> short push BACK with the turn")
                dc.backward(SCAN_BACK_S)
            elif blocked:
                back_run = 0
                print(f"  step {i}: still in the way ({why}) -> slide {free} with the turn")
                (dc.move_left if free == "left" else dc.move_right)(SLIDE_S)
            else:
                back_run = 0
                dc.forward(SCAN_FWD_S)
            time.sleep(0.15)
            rot(SCAN_TURN_S)
        t_stop = time.time()
        time.sleep(SCAN_WAIT_S)
        r = look(t_stop, timeout=3.0)
        if r is not None:
            hd = read_heading()
            w_px, fx, cx = lens()
            for label, score, x1, x2 in r[1]:
                if score < 0.30 or label == "wall":
                    continue
                ang = math.degrees(math.atan((0.5 * (x1 + x2) - cx) / fx))
                n, best = seen.get(label, (0, 0.0))
                seen[label] = (n + 1, max(best, score))
                global KITCHEN_HEAD, KITCHEN_BEST
                if label in KITCHEN_LABELS and hd is not None and score > KITCHEN_BEST:
                    KITCHEN_HEAD, KITCHEN_BEST = hd + ang, score
                if log:
                    log.write(f"{i},{'' if hd is None else f'{hd:.1f}'},{label},{score:.3f},{ang:.1f},"
                              f"{(x2 - x1) / w_px:.3f}\n")
        if k % 10 == 0:
            print(f"  {title}: step {k}/{steps}")
    return step0 + steps


def two_way_scan(dry):
    """Nov 26: battery-friendly scan. "halves": HALF a circle LEFT, then HALF a circle RIGHT.
    "left_right": a few steps LEFT first, then a full circle RIGHT."""
    global HIGH
    if SCAN_HIGH_NUDGES:
        print(f"\n=== UP {SCAN_HIGH_NUDGES} nudges before the scan: the SOFA will be UNDER the drone "
              f"(a sofa box is no obstacle up there) ===")
        for _ in range(SCAN_HIGH_NUDGES):
            if not dry:
                dc.up(UP_S)
            time.sleep(CLIMB_EVERY_S)
        time.sleep(1.5)
        HIGH = True
    seen = {}
    try:
        log = open(SCAN_LOG, "w")
        log.write("step,heading,label,score,angle_deg,w_frac\n")
    except OSError:
        log = None
    if not dry and SCAN_BACK_FIRST and ARRIVED_CLOSE:
        print(f"  first {SCAN_BACK_FIRST} short pushes BACK (close to the sofa) -> room for the scan")
        for _ in range(SCAN_BACK_FIRST):
            dc.backward(PUSH_S); time.sleep(WAIT_S)
    if SCAN_MODE == "left_right":
        print(f"\n=== SCAN: {LEFT_FIRST_STEPS} steps to the LEFT, then a BIG CIRCLE to the RIGHT ({SCAN_STEPS} steps) ===")
        n = arc("left", LEFT_FIRST_STEPS, "1) to the LEFT first", seen, log, 0, dry)
        arc("right", SCAN_STEPS, "2) BIG CIRCLE to the RIGHT", seen, log, n, dry)
    else:
        print(f"\n=== SCAN: HALF a circle LEFT ({HALF_STEPS} steps), then HALF a circle RIGHT ({HALF_STEPS} steps) ===")
        n = arc("left", HALF_STEPS, "1) HALF circle LEFT", seen, log, 0, dry)
        arc("right", HALF_STEPS, "2) HALF circle RIGHT", seen, log, n, dry)
    if log:
        log.close()
    print("  -> scan done. Seen during the scan:")
    for label, (n2, best) in sorted(seen.items(), key=lambda kv: -kv[1][0]):
        print(f"     {label:<14} {n2:3d} pictures, best {best:.2f}")
    print(f"  (all sightings saved in {SCAN_LOG})")


def do_scan(dry):
    if SCAN_MODE == "free":
        free_scan(dry)
    elif SCAN_MODE in ("halves", "left_right"):
        two_way_scan(dry)
    else:
        big_circle(dry)


def sofa_guide(leg, dry, pushes=None, title=None):
    """Nov 26 (3rd): fly TOWARD the sofa (it shows the middle of the room) a fixed number of pushes, then stop in
    the open middle. The sofa's WIDTH is not used for 'arrived' (a long sofa looks wide even from far)."""
    n_push = pushes or SOFA_GUIDE_PUSHES
    print(f"\n=== {title or 'LEG 2: toward the SOFA as a GUIDE'}: {n_push} pushes toward it ===")
    h = search(leg, dry)
    if h is None:
        print(f"  {leg['name']} not found -> the scan starts here"); return False
    last = h["angle"]
    SOFA_GUIDE_PUSHES_NOW = n_push
    for j in range(1, n_push + 1):
        r = look(time.time(), timeout=3.0)
        h = find(leg, r[1], last) if r else None
        if h is not None:
            last = h["angle"]
            if h["w"] >= leg.get("guide_stop", SOFA_GUIDE_STOP_W):
                print(f"  the {h['label']} is {h['w'] * 100:.0f}% wide = very close -> stop here"); return True
        nr = read_near()
        if nr is not None and nr[1] >= OBST_NEAR:
            print(f"  something close ahead (nearC={nr[1]}) -> stop here"); return True
        txt = (f"{h['label']} at {h['angle']:+.0f} deg {h['w'] * 100:.0f}% wide" if h else f"{leg['name'].lower()} not seen")
        print(f"  push {j}/{SOFA_GUIDE_PUSHES_NOW} ({txt})", end="")
        if dry:
            print("  (dry run)"); continue
        if h is not None and abs(h["angle"]) > CENTER_DEG:
            follow_turn(h["angle"] > 0, abs(h["angle"]))      # a push + a turn toward it
        else:
            print(" -> push")
            safe_push(PUSH_S, ignore=leg["labels"], boxes=r[1] if r else None)
        time.sleep(WAIT_S)
    print(f"  {n_push} pushes toward the {leg['name'].lower()} done -> there")
    return True


def kitchen_scan(dry):
    """Nov 26 (4th): the kitchen is open to the living room. Turn to where the living-room scan saw a kitchen thing
    (dining table / sink / oven / fridge) - else search on KITCHEN_SIDE - fly toward it, then a smaller circle."""
    side = KITCHEN_SIDE
    if KITCHEN_HEAD is not None:
        print(f"\n  (the living-room scan saw the kitchen: best score {KITCHEN_BEST:.2f})")
        side = sofa_side_from(KITCHEN_HEAD) or KITCHEN_SIDE
    leg = dict(name="KITCHEN", labels=KITCHEN_LABELS, min_score=0.30, stop_w=0.70, turn=side, guide_stop=0.50,
               max_steps=40, corridor=False)
    sofa_guide(leg, dry, pushes=KITCHEN_GUIDE_PUSHES, title=f"KITCHEN: search turning {side}, then fly toward it")
    seen = {}
    try:
        log = open(SCAN_LOG, "a")
    except OSError:
        log = None
    print(f"\n=== SCAN THE KITCHEN: circle to the RIGHT ({KITCHEN_SCAN_STEPS} steps) ===")
    arc("right", KITCHEN_SCAN_STEPS, "KITCHEN circle", seen, log, 1000, dry)
    if log:
        log.close()
    print("  -> kitchen scan done. Seen:")
    for label, (n2, best) in sorted(seen.items(), key=lambda kv: -kv[1][0]):
        print(f"     {label:<14} {n2:3d} pictures, best {best:.2f}")


def look_around(dry):
    """Nov 26: after entering, look LEFT then RIGHT with push + turn steps (no turning in place) and count the
    different furniture types. 2 or more = the living room. Also remembers where the SOFA was (its SLAM heading).
    Returns (confirmed, sofa_side) - sofa_side = 'left' / 'right' (from where it ends) or None."""
    print(f"\n=== 3. LOOK AROUND: is this the LIVING ROOM? (left {LOOK_SIDE_STEPS} steps, then right "
          f"{2 * LOOK_SIDE_STEPS} steps, push + turn every step; {LIVING_TYPES}+ furniture types = living room) ===")
    types, sofa_head = {}, None
    plan = [("left", LOOK_SIDE_STEPS), ("right", 2 * LOOK_SIDE_STEPS)]
    for side, n in plan:
        rot = (dc.rotate_left if side == "left" else dc.rotate_right) if dc else None
        for i in range(1, n + 1):
            r = look(time.time(), timeout=3.0)
            boxes = r[1] if r else []
            new = []
            for h in boxes_hits(boxes, tuple(FURNITURE_TYPES), LOOK_MIN_SCORE):
                t = FURNITURE_TYPES[h["label"]]
                if t not in types:
                    new.append(f"{h['label']} {h['score']:.2f}")
                types[t] = types.get(t, 0) + 1
                if t == "sofa":
                    hd = read_heading()
                    if hd is not None:
                        sofa_head = hd + h["angle"]
            if new:
                print(f"  {side} step {i}: NEW furniture: {', '.join(new)}  -> types so far: {sorted(types)}")
            elif i % 4 == 0:
                print(f"  {side} step {i}: types so far: {sorted(types)}")
            if len(types) >= LIVING_TYPES and sofa_head is not None:
                print(f"  -> {len(types)} furniture types ({', '.join(sorted(types))}) and the SOFA seen "
                      f"= LIVING ROOM confirmed")
                return True, sofa_side_from(sofa_head)
            if dry:
                time.sleep(0.5); continue
            blocked, _, why = obstacle_ahead(boxes)
            if blocked:
                print(f"     ({why} -> small push BACK with the turn, not forward)")
                dc.backward(STEP_FWD_S)
            else:
                dc.forward(STEP_FWD_S)
            time.sleep(0.15)
            rot(STEP_TURN_S); time.sleep(WAIT_S)
    ok = len(types) >= LIVING_TYPES
    print(f"  look-around done: {len(types)} furniture types {sorted(types)} -> "
          + ("LIVING ROOM confirmed" if ok else "NOT sure it is the living room"))
    return ok, (sofa_side_from(sofa_head) if sofa_head is not None else None)


def sofa_side_from(sofa_head):
    hd = read_heading()
    if hd is None:
        return None
    d = (sofa_head - hd + 180.0) % 360.0 - 180.0
    side = "right" if d > 0 else "left"
    print(f"     (it was {abs(d):.0f} deg to the {side} of where the drone faces now)")
    return side


def main():
    global dc
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only look and print, never move the drone")
    ap.add_argument("--from-leg", type=int, default=1, help="1 = leave the corridor, 2 = sofa, 3 = dining table")
    ap.add_argument("--kitchen-only", action="store_true",
                    help="TEST: start in the living room - climb, then only: go to the kitchen + scan it")
    ap.add_argument("--scan-only", action="store_true",
                    help="TEST: start IN the living room - climb, then only the free-space scan")
    ap.add_argument("--enter-only", action="store_true",
                    help="TEST: only the corridor + the 35 pushes into the living room, then HOVER (no look-around, "
                         "no sofa, no circle)")
    a = ap.parse_args()
    print("DRONE 2 - leave the corridor: NOT to the closed door, find the OPEN place (furniture helps)")
    print("  leg 1: leave the corridor - go where a ROOM is seen (any furniture: tv / sofa / chair / table ...),"
          " never to a closed door")
    for k, leg in enumerate(ROUTE if FURNITURE_LEGS else [], 2):
        print(f"  leg {k}: {leg['name']:<26} stop at {leg['stop_w'] * 100:.0f}% wide, search turning "
              f"{leg['turn'] or '- (straight)'}")
    if not a.dry_run:
        import drone_control
        dc = drone_control
        print("Using phone:", dc.connect())
        print("\n  1) TAKE OFF on the phone, MANUAL CONTROL (joysticks showing)")
        print("  2) hover LOW in the corridor (it climbs by itself), facing ALONG it toward the white end door")
        print("  3) SLAM must be tracking, door_watch.py running. Thumb near LAND.")
        input(">>> press ENTER to start ...")
    if look(time.time() - 3) is None:
        print("no pictures from door_watch.py (det_merged.txt) - start it first."); return
    got = None
    if CLIMB_FIRST:
        climb_first(a.dry_run)
    if a.kitchen_only:
        kitchen_scan(a.dry_run)
        print("\n=== KITCHEN TEST DONE. HOVERING - land it. ===")
        return
    if a.scan_only:
        do_scan(a.dry_run)
        print("\n=== SCAN TEST DONE. HOVERING - land it. ===")
        return
    if a.from_leg <= 1:
        got = leave_corridor(a.dry_run)
        if got is None and not a.dry_run:
            return
        if not FURNITURE_LEGS:
            print(f"\n  it did NOT go to the closed door, it found the OPEN place ({got}).")
            if a.enter_only:
                print("\n=== TEST DONE (--enter-only): it is inside the room (walls gone). HOVERING - "
                      "look where it is, then land it. ===")
                return
            sofa_leg = dict(ROUTE[0])
            if LOOK_AROUND and got is not None:
                ok, sofa_side = look_around(a.dry_run)
                if sofa_side:
                    sofa_leg["turn"] = sofa_side             # search the sofa on the side where it was seen
            if GO_TO_SOFA and got is not None and not (SCAN_MODE == "free" and FREE_SKIP_SOFA):
                # Nov 21: the circle starts at the SOFA (the middle of the room), not at the edge of the room
                if SOFA_GUIDE:
                    sofa_guide(sofa_leg, a.dry_run)  # no pushes back afterwards (ARRIVED_CLOSE stays False)
                elif fly_leg(2, sofa_leg, a.dry_run):
                    global ARRIVED_CLOSE
                    ARRIVED_CLOSE = True             # it stopped close to the sofa -> short pushes back before the circle
                else:
                    print("  (sofa not reached - the circle starts here)")
            if SCAN_AFTER:
                do_scan(a.dry_run)
            if KITCHEN_SCAN:
                kitchen_scan(a.dry_run)
            print("\n=== MISSION DONE. HOVERING - land it. ===")
            return
    for k, leg in enumerate(ROUTE, 2):
        if k < a.from_leg:
            continue
        if got is not None and got in leg["labels"]:
            print(f"\n(the {leg['name']} was already reached when leaving the corridor)"); continue
        if not fly_leg(k, leg, a.dry_run):
            return
    print("\n=== ROUTE DONE: at the dining table. HOVERING - land it. ===")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped - drone HOVERING. Take over on the phone.")
