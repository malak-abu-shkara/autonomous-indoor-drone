# drone_control.py  — DJI Neo touch-injection control (calibrated for SM-G991B)
# Flight screen is LANDSCAPE 2400x1080. Each "stick" = press its CENTER and drag
# toward a tip. Works BOTH as an interactive tool AND as a library for the brain.
#
# ---- As a library (for the navigation brain) ----------------------------------
#   import drone_control as dc
#   dc.connect()            # find the phone once at startup
#   dc.forward(0.3)         # push forward for 0.3 s, then the Neo hovers
#   dc.rotate_left(0.5)     # spin left for 0.5 s
#   dc.forward()            # quick nudge (no number = short 0.16 s tap)
#   dc.hover()              # send nothing; the Neo holds position by itself
#
# ---- As a tool (type commands) ------------------------------------------------
#   python drone_control.py
# -------------------------------------------------------------------------------
import subprocess, shlex, time, re, sys, os, json, shutil

# ===== BEHAVIOR =====
HOLD_DEFAULT = 1.2       # seconds when using "... hold" without a number (CLI)
NUDGE_MS = 160           # ms for a quick nudge on a joystick
DRAG_GAIN = 1.0          # 1.0 = drag exactly to the tip

# ===== LEFT STICK (altitude + yaw/turn) =====
LEFT_CENTER = (516, 708)
L_POINTS = {
    "up":        (510, 520),   # ascend
    "down":      (510, 910),   # descend
    "yaw_left":  (325, 708),   # rotate/turn left  (Y = center Y -> pure spin, no sinking)
    "yaw_right": (690, 708),   # rotate/turn right (Y = center Y -> pure spin, no sinking)
}

# ===== RIGHT STICK (forward/back + strafe) =====
RIGHT_CENTER = (1788, 714)
R_POINTS = {
    "forward":   (1788, 515),
    "backward":  (1788, 915),
    "move_left": (1626, 715),
    "move_right":(1992, 715),
}

# The stick points above are for the Samsung Galaxy S21 (2400x1080). Another phone:
# run  python setup\calibrate_sticks.py  once -> config\phone_sticks.json is used instead
# (without it, the points are scaled to the new screen size automatically).
REF_SCREEN = (2400, 1080)          # landscape size the points above were measured on
STICKS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "phone_sticks.json")

# Takeoff/Land: do these MANUALLY on the phone for now (different screen).
BUTTONS = {"takeoff": (540, 1500), "land": (540, 1500)}

ALIASES = {
    "up": ["up", "ascend"],
    "down": ["down", "descend"],
    "left": ["left", "move left", "strafe left"],
    "right": ["right", "move right", "strafe right"],
    "forward": ["forward", "forwards", "ahead"],
    "backward": ["backward", "backwards", "back"],
    "left-rotate": ["left-rotate", "rotate-left", "yaw-left", "rot left"],
    "right-rotate": ["right-rotate", "rotate-right", "yaw-right", "rot right"],
    "takeoff": ["takeoff", "start", "launch"],
    "land": ["land", "stop"],
}
HOLD_WORDS = {"hold", "long", "press", "longpress"}

# ---------- ADB: found without PATH ----------
def _find_adb():
    """adb.exe: env ADB, then the adb next to scrcpy (the same one 1_start_phone_mirror.bat uses, so the two
    never fight over the adb server), then tools\\platform-tools, Android SDK, then PATH."""
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("ADB", "")]
    cands += sorted(glob.glob(os.path.join(here, "..", "tools", "**", "scrcpy.exe"), recursive=True))
    cands += sorted(glob.glob(r"C:\scrcpy\**\scrcpy.exe", recursive=True))
    cands = [cands[0]] + [os.path.join(os.path.dirname(c), "adb.exe") for c in cands[1:]]
    cands += [os.path.join(here, "..", "tools", "platform-tools", "adb.exe"),
              os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.normpath(c)
    return shutil.which("adb") or "adb"

ADB_EXE = _find_adb()

# ---------- shell helpers ----------
def run(cmd, check=True):
    if isinstance(cmd, str): cmd = shlex.split(cmd)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{err.strip()}")
    return out.strip()

def pick_device():
    out = run([ADB_EXE, "devices"], check=False)
    lines = [l for l in out.splitlines() if "\tdevice" in l and not l.startswith("List of devices")]
    if not lines:
        raise RuntimeError("No ADB device. Plug via USB or run: adb connect <ip:port>")
    usb = [l.split("\t")[0] for l in lines if ":" not in l.split("\t")[0]]
    return usb[0] if usb else lines[0].split("\t")[0]

ADB_SERIAL = None
def adb(*args, check=True):
    base = [ADB_EXE]
    if ADB_SERIAL:
        base += ["-s", ADB_SERIAL]
    return run(base + list(args), check=check)

def get_screen_size():
    out = adb("shell", "wm", "size", check=False)
    m = re.search(r"Physical size:\s*(\d+)x(\d+)", out or "")
    return (int(m.group(1)), int(m.group(2))) if m else (1080, 2400)

# ---------- low-level actions ----------
def swipe(cx, cy, ex, ey, ms):
    adb("shell", "input", "swipe", str(int(cx)), str(int(cy)), str(int(ex)), str(int(ey)), str(int(ms)))

def _stick(center, tip, hold_s):
    """Press stick center and drag toward tip. hold_s=None -> quick nudge."""
    cx, cy = center
    ex = int(cx + (tip[0] - cx) * DRAG_GAIN)
    ey = int(cy + (tip[1] - cy) * DRAG_GAIN)
    ms = int(hold_s * 1000) if hold_s else NUDGE_MS
    swipe(cx, cy, ex, ey, ms)

# =========================================================================
# PUBLIC MOVEMENT API  (this is what the navigation brain calls)
# hold = seconds to hold the stick (drone keeps moving that long).
# hold = None -> a short, gentle nudge (~0.16 s) then it hovers.
# =========================================================================
def connect():
    """Find the phone. Call once before sending movements."""
    global ADB_SERIAL
    ADB_SERIAL = pick_device()
    _load_stick_layout()
    return ADB_SERIAL

def _load_stick_layout():
    """Use config/phone_sticks.json if it was made for this screen; otherwise scale the
    S21 points to this phone's screen (same screen = no change)."""
    global LEFT_CENTER, L_POINTS, RIGHT_CENTER, R_POINTS
    w, h = get_screen_size()
    scr = (max(w, h), min(w, h))                 # the flight screen is landscape
    try:
        with open(STICKS_FILE) as f:
            cfg = json.load(f)
        if tuple(cfg.get("screen", ())) == scr:
            LEFT_CENTER = tuple(cfg["LEFT_CENTER"]);  L_POINTS = {k: tuple(v) for k, v in cfg["L_POINTS"].items()}
            RIGHT_CENTER = tuple(cfg["RIGHT_CENTER"]); R_POINTS = {k: tuple(v) for k, v in cfg["R_POINTS"].items()}
            return
        print(f"[sticks] {STICKS_FILE} is for a {cfg.get('screen')} screen, this phone is {scr} - not used")
    except (OSError, ValueError, KeyError):
        pass
    if scr != REF_SCREEN:
        sx, sy = scr[0] / REF_SCREEN[0], scr[1] / REF_SCREEN[1]
        sc = lambda p: (int(round(p[0] * sx)), int(round(p[1] * sy)))
        LEFT_CENTER, RIGHT_CENTER = sc(LEFT_CENTER), sc(RIGHT_CENTER)
        L_POINTS = {k: sc(v) for k, v in L_POINTS.items()}
        R_POINTS = {k: sc(v) for k, v in R_POINTS.items()}
        print(f"[sticks] screen {scr[0]}x{scr[1]} (not {REF_SCREEN[0]}x{REF_SCREEN[1]}): stick points scaled. "
              f"For best results run setup\\calibrate_sticks.py once.")

def up(hold=None):           _stick(LEFT_CENTER,  L_POINTS["up"],        hold)
def down(hold=None):         _stick(LEFT_CENTER,  L_POINTS["down"],      hold)
def rotate_left(hold=None):  _stick(LEFT_CENTER,  L_POINTS["yaw_left"],  hold)
def rotate_right(hold=None): _stick(LEFT_CENTER,  L_POINTS["yaw_right"], hold)
def forward(hold=None):      _stick(RIGHT_CENTER, R_POINTS["forward"],   hold)
def backward(hold=None):     _stick(RIGHT_CENTER, R_POINTS["backward"],  hold)
def move_left(hold=None):    _stick(RIGHT_CENTER, R_POINTS["move_left"], hold)
def move_right(hold=None):   _stick(RIGHT_CENTER, R_POINTS["move_right"],hold)
def hover():
    """Do nothing — with no stick input the Neo holds its position."""
    pass

# Map command names -> functions (used by both the CLI and the brain).
COMMANDS = {
    "up": up, "down": down,
    "left-rotate": rotate_left, "right-rotate": rotate_right,
    "forward": forward, "backward": backward,
    "left": move_left, "right": move_right,
}

# ---------- CLI parser ----------
def parse(raw):
    s = raw.lower().strip()
    if not s: return None, False, None
    if s in ("exit", "quit", "q"): return "EXIT", False, None
    if s == "status": return "STATUS", False, None
    if s == "test": return "TEST", False, None

    dur = None
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(ms|s)?\b", s)
    if m:
        val = float(m.group(1)); unit = (m.group(2) or "s")
        dur = val/1000.0 if unit == "ms" else val

    tokens = re.findall(r"[a-z0-9\-]+", s)
    hold = any(t in HOLD_WORDS for t in tokens)

    # Longest alias first, so "left-rotate" wins over "left".
    pairs = []
    for key, names in ALIASES.items():
        for name in names + [key]:
            pairs.append((name, key))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    for name, key in pairs:
        if re.search(rf"\b{re.escape(name)}\b", s):
            return key, hold, dur
    return None, hold, dur

def do_action(cmd, hold, dur):
    hold_s = (dur or HOLD_DEFAULT) if hold else None
    if cmd in COMMANDS:
        COMMANDS[cmd](hold_s)
    elif cmd in ("takeoff", "land"):
        print("  Do takeoff/land MANUALLY on the phone for now.")
    else:
        print(" Unknown command.")

# ---------- interactive tool ----------
def main():
    print(" Finding ADB device…")
    serial = connect()
    print(f" Using device: {serial}")
    w, h = get_screen_size()
    print(f" Screen: {w}x{h} | LEFT {LEFT_CENTER} | RIGHT {RIGHT_CENTER}")
    print("\nCommands: up, down, left, right, forward, backward, left-rotate, right-rotate")
    print("Add 'hold' + time:  forward hold 1s  |  left-rotate hold 800ms")
    print("takeoff / land = do MANUALLY.  Utils: test | status | exit")
    print("  SAFETY: fly low over the bed, hand ready to take over.\n")
    try:
        while True:
            cmd, hold, dur = parse(input("Enter command: ").strip())
            if cmd is None: print(" Not recognized."); continue
            if cmd == "EXIT": break
            if cmd == "STATUS": print(f"Device={serial}, L={LEFT_CENTER}, R={RIGHT_CENTER}"); continue
            if cmd == "TEST":
                for c in list(COMMANDS): print("  ->", c); COMMANDS[c](None); time.sleep(0.4)
                continue
            do_action(cmd, hold, dur)
    finally:
        print(" Exiting.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)