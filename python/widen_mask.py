# ============================================================
# widen_mask.py  —  make the existing phone-overlay mask a few pixels WIDER,
# so faint edges / shadows around the joystick lines, labels and icons are
# hidden from SLAM too. The video crop (video_roi.txt) and the calibrated
# camera file stay EXACTLY the same — only ui_mask.png changes.
#
#   cd C:\Users\User\ORB_SLAM3\build_vs2022\Release
#   python widen_mask.py            (widens by 4 pixels; old mask saved as ui_mask_before_widen.png)
#   python widen_mask.py --px 6     (more)
#   python widen_mask.py --undo     (put the old mask back)
# ============================================================
import argparse, os, shutil, sys
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--px", type=int, default=4, help="widen the overlay strokes by this many pixels")
ap.add_argument("--undo", action="store_true", help="restore the mask from before widening")
a = ap.parse_args()

if a.undo:
    if not os.path.exists("ui_mask_before_widen.png"):
        sys.exit("no backup found (ui_mask_before_widen.png)")
    shutil.copy("ui_mask_before_widen.png", "ui_mask.png")
    print("restored the previous ui_mask.png")
    sys.exit()

m = cv2.imread("ui_mask.png", cv2.IMREAD_GRAYSCALE)
if m is None:
    sys.exit("ui_mask.png not found: run this in the Release folder")
if not os.path.exists("ui_mask_before_widen.png"):
    shutil.copy("ui_mask.png", "ui_mask_before_widen.png")      # keep the original once
k = 2 * a.px + 1
wide = cv2.dilate((m > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
cv2.imwrite("ui_mask.png", wide)
before, after = np.mean(m > 0) * 100, np.mean(wide > 0) * 100
print(f"ui_mask.png widened by {a.px} px: {before:.1f}% -> {after:.1f}% of the video hidden "
      f"(size unchanged: {wide.shape[1]}x{wide.shape[0]})")
if after > 30:
    print("WARNING: more than 30% hidden - that is a lot. Consider --undo and a smaller --px.")

# preview: last snapshot (if any) with the new mask in red, to check
snap = None
for name in sorted(os.listdir("ui_samples")) if os.path.isdir("ui_samples") else []:
    if name.endswith(".png"):
        snap = os.path.join("ui_samples", name)
if snap and os.path.exists("video_roi.txt"):
    x, y, w, h = map(int, open("video_roi.txt").read().split()[:4])
    f = cv2.imread(snap)
    if f is not None and f.shape[1] >= x + w and f.shape[0] >= y + h:
        crop = f[y:y + h, x:x + w]
        red = crop.copy(); red[wide > 0] = (0, 0, 255)
        f[y:y + h, x:x + w] = cv2.addWeighted(crop, 0.35, red, 0.65, 0)
        cv2.imwrite("ui_mask_wide_check.png", f)
        print("preview: ui_mask_wide_check.png (red = hidden from SLAM)")
