# check_setup.py - checks that this computer has everything the project needs.
# Run:  0_check_setup.bat   (SETUP_WINDOWS.cmd also runs it at the end)
# Every line is OK / WARN / FAIL, and every FAIL says what to do (see INSTALL.md).
import importlib, os, shutil, subprocess, sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SLAM = os.path.join(ROOT, "ORB_SLAM3")
REL = os.path.join(SLAM, "build_vs2022", "Release")
n_fail = n_warn = 0


def ok(msg):   print(f"  OK    {msg}")
def warn(msg):
    global n_warn; n_warn += 1; print(f"  WARN  {msg}")
def fail(msg):
    global n_fail; n_fail += 1; print(f"  FAIL  {msg}")


def section(t): print(f"\n== {t} ==")


section("Python")
v = sys.version_info
(ok if v >= (3, 9) else fail)(f"Python {v.major}.{v.minor}.{v.micro}  ({sys.executable})"
                              + ("" if v >= (3, 9) else "  -> install Python 3.12, then run SETUP_WINDOWS.cmd"))
venv = os.path.join(ROOT, ".venv")
if os.path.normcase(os.path.abspath(sys.prefix)) == os.path.normcase(venv):
    ok("the project's .venv")
else:
    warn("not running in the project's .venv -> run SETUP_WINDOWS.cmd (the .bat files then use .venv)")
for mod, pipname in [("numpy", "numpy"), ("cv2", "opencv-python"), ("matplotlib", "matplotlib"),
                     ("torch", "torch"), ("ultralytics", "ultralytics")]:
    try:
        m = importlib.import_module(mod)
        ok(f"{pipname} {getattr(m, '__version__', '')}")
    except Exception as e:
        fail(f"{pipname} missing ({e.__class__.__name__})  -> run SETUP_WINDOWS.cmd")

section("SLAM program (ORB_SLAM3\\build_vs2022\\Release)")
exe = os.path.join(REL, "mono_realtime_localization.exe")
if os.path.isfile(exe):
    ok("mono_realtime_localization.exe")
else:
    fail("mono_realtime_localization.exe not found -> run SETUP_WINDOWS.cmd "
         "(or build it: INSTALL.md, part B)")
dlls = ["opencv_world4130.dll", "glew32.dll", "pango_core.dll", "pango_display.dll", "pango_opengl.dll",
        "pango_windowing.dll", "pango_image.dll", "pango_vars.dll", "tinyobj.dll",
        "boost_serialization-vc145-mt-x64-1_91.dll", "libcrypto-3-x64.dll"]
if os.path.isdir(REL):
    present = {f.lower() for f in os.listdir(REL)}
    missing = [d for d in dlls if d.lower() not in present]
    if any(f.startswith("opencv_world") for f in present):
        missing = [d for d in missing if not d.startswith("opencv_world")]
    if missing and os.path.isfile(exe):
        warn("these DLLs are not next to the exe: " + ", ".join(missing)
             + "\n        (fine if you built it yourself with other library versions; if the exe says "
               "'...dll was not found', copy that DLL into Release)")
    elif os.path.isfile(exe):
        ok("all DLLs are next to the exe (no PATH needed)")
if os.path.isdir(REL):
    dbg = []
    for f in os.listdir(REL):
        if f.lower().endswith((".dll", ".exe")):
            try:
                data = open(os.path.join(REL, f), "rb").read().lower()
                if b"vcruntime140d.dll" in data or b"msvcp140d.dll" in data or b"ucrtbased.dll" in data:
                    dbg.append(f)
            except OSError:
                pass
    if dbg:
        fail("built in DEBUG mode (needs Visual Studio's debug runtime, will not start on other PCs): "
             + ", ".join(sorted(dbg)) + "  -> rebuild them with --config Release (INSTALL.md part B)")
    elif os.path.isfile(exe):
        ok("exe and DLLs are Release builds (no Visual Studio needed to run)")
sysdir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
if os.name == "nt":
    vc = [d for d in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll") if not os.path.isfile(os.path.join(sysdir, d))]
    (fail if vc else ok)("Microsoft Visual C++ Redistributable (x64)" + (
        f" missing {vc} -> run SETUP_WINDOWS.cmd (or install https://aka.ms/vs/17/release/vc_redist.x64.exe)" if vc else ""))
voc = os.path.join(SLAM, "Vocabulary", "ORBvoc.txt")
(ok if os.path.isfile(voc) else warn)("Vocabulary\\ORBvoc.txt" + ("" if os.path.isfile(voc) else
                                     " not unpacked yet (SETUP_WINDOWS.cmd or 2_start_slam.bat unpacks it)"))
for f in ("yolov8n.onnx", "coco.names"):
    there = os.path.isfile(os.path.join(SLAM, "models", "yolo", f))
    (ok if there else fail)(f"models\\yolo\\{f}" + ("" if there else " missing"))
for f in ("neo_calibrated.yaml", "ui_mask.png", "video_roi.txt"):
    if os.path.isfile(os.path.join(REL, f)):
        ok(f"Release\\{f}")
    elif os.path.isfile(os.path.join(ROOT, "config", "release_files", f)):
        warn(f"Release\\{f} not there yet (2_start_slam.bat copies it from config\\release_files)")
    else:
        fail(f"{f} missing")

section("Phone (ADB)")
sys.path.insert(0, os.path.join(ROOT, "python"))
try:
    import drone_control as dc
    adb = dc.ADB_EXE
    if adb == "adb" and not shutil.which("adb"):
        fail("adb.exe not found -> run SETUP_WINDOWS.cmd (it puts scrcpy 4.1 + adb in tools)")
    else:
        ok(f"adb: {adb}")
        import glob
        scr = sorted(glob.glob(os.path.join(ROOT, "tools", "**", "scrcpy.exe"), recursive=True))
        if len(scr) > 1:
            warn("more than one scrcpy in tools -> keep only scrcpy-win64-v4.1")
        elif scr and "v4.1" not in scr[0]:
            warn("scrcpy is not version 4.1 -> the mask may not fit; use scrcpy-win64-v4.1 (SETUP_WINDOWS.cmd downloads it)")
        out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=15).stdout
        devs = [l.split("\t")[0] for l in out.splitlines()[1:] if l.endswith("\tdevice")]
        unauth = [l for l in out.splitlines()[1:] if "unauthorized" in l]
        if devs:
            dc.ADB_SERIAL = devs[0]
            w, h = dc.get_screen_size()
            ok(f"phone {devs[0]}  screen {max(w, h)}x{min(w, h)}")
            if (max(w, h), min(w, h)) != dc.REF_SCREEN and not os.path.isfile(dc.STICKS_FILE):
                warn("not the S21 screen size and no config\\phone_sticks.json -> run setup\\calibrate_sticks.py")
        elif unauth:
            fail("phone found but UNAUTHORIZED -> accept 'Allow USB debugging' on the phone (tick 'Always')")
        else:
            warn("no phone connected (USB cable + USB debugging ON) - needed only for flying")
except Exception as e:
    fail(f"drone_control.py could not be loaded: {e}")

section("Camera (OBS Virtual Camera)")
try:
    from pygrabber.dshow_graph import FilterGraph
    names = FilterGraph().get_input_devices()
    for i, n in enumerate(names):
        print(f"        index {i}: {n}")
    idx = [i for i, n in enumerate(names) if "obs" in n.lower()]
    if idx:
        ok(f"OBS Virtual Camera = index {idx[0]}  -> put {idx[0]} in config\\camera_index.txt")
    else:
        warn("OBS Virtual Camera not in the list -> start OBS and press 'Start Virtual Camera'")
except ImportError:
    warn("pygrabber not installed (run SETUP_WINDOWS.cmd) - camera names cannot be listed; "
         "the OBS camera is usually index 1 or 2")
except Exception as e:
    warn(f"cannot list cameras: {e}")

print(f"\nResult: {n_fail} FAIL, {n_warn} WARN")
print("Everything OK -> FLYING.md" if n_fail == 0 else "Fix the FAIL lines (see INSTALL.md) and run this again.")
