# add_rings_to_mask.py
# Adds the joystick circles, the top message bar and the top-right icons
# to ui_mask.png, so SLAM does not see them (no more "stuck" green dots).
# No Visual Studio rebuild is needed: mono_realtime_localization.exe reads
# ui_mask.png when it starts.
#
# Put this file and ui_mask_extra.png in:
#   <project folder>\ORB_SLAM3\build_vs2022\Release
# Run:   python add_rings_to_mask.py
# Undo:  python add_rings_to_mask.py --undo
import cv2, numpy as np, os, shutil, sys

MASK = "ui_mask.png"
EXTRA = "ui_mask_extra.png"
BACKUP = "ui_mask_before_rings.png"

if "--undo" in sys.argv:
    if not os.path.exists(BACKUP):
        sys.exit("No backup found (" + BACKUP + "). Nothing to undo.")
    shutil.copy(BACKUP, MASK)
    print("Done: the old ui_mask.png is back.")
    sys.exit()

m = cv2.imread(MASK, cv2.IMREAD_GRAYSCALE)
e = cv2.imread(EXTRA, cv2.IMREAD_GRAYSCALE)
if m is None: sys.exit("Cannot find " + MASK + " in this folder.")
if e is None: sys.exit("Cannot find " + EXTRA + " in this folder.")
if m.shape != e.shape:
    sys.exit("STOP: sizes are different. ui_mask.png is %dx%d, ui_mask_extra.png is %dx%d.\n"
             "Draw ui_mask_extra.png again at the size of ui_mask.png (see NEW_ROOM.md)." % (m.shape[1], m.shape[0], e.shape[1], e.shape[0]))

if not os.path.exists(BACKUP):
    shutil.copy(MASK, BACKUP)
    print("Backup saved:", BACKUP)

new = np.maximum(m, e)
cv2.imwrite(MASK, new)
print("Old mask: %.1f%% of the picture" % (100.0 * (m > 0).mean()))
print("New mask: %.1f%% of the picture" % (100.0 * (new > 0).mean()))
cv2.imwrite("ui_mask_new_check.png", cv2.merge([new // 2, new // 2, new]))
print("Done. Start mono_realtime_localization.exe again.")
