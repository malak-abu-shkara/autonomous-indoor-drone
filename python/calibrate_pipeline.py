# ============================================================
# calibrate_pipeline.py  —  measure the REAL camera parameters of the image
# ORB-SLAM3 receives:  Neo camera -> DJI Fly -> screen mirror -> OBS -> Virtual Cam.
#
# Every step can SCALE, CROP or STRETCH the picture, so the numbers in neo.yaml
# (fx=fy=560, cx=640, cy=360, no distortion) are guesses. Wrong numbers make
# straight walls bend and angles/distances wrong — the opening detector then
# can't find straight walls. Calibrate THROUGH THE SAME PIPELINE you fly with.
#
# YOU NEED: a printed chessboard (default 9x6 INNER corners, e.g. OpenCV's
#           "pattern.png"), taped FLAT to a board.
# SETUP   : DJI Fly open in the SAME screen/mode you fly in (manual control,
#           same zoom), same OBS crop + resolution, gimbal at flight angle.
#           Drone can sit on a table (motors OFF) — just move the board around.
#           CLOSE mono_realtime_localization.exe first (it holds the camera).
#           Run make_ui_mask.py FIRST: this then calibrates the same cropped video.
# RUN     : python calibrate_pipeline.py --camera 2 --yaml neo_cropped.yaml
#           Move the board: near/far, all corners of the image, tilted.
#           Views are captured automatically. Press C to calibrate, Q to quit.
# OUTPUT  : neo_calibrated.yaml  (use it instead of neo.yaml)
# ============================================================
import argparse, re, sys, time
import numpy as np
import cv2


def find_corners(gray, pattern, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
    return c


def view_signature(c, size):
    """Where the board is (centre), how big, how tilted — to keep only DIFFERENT views."""
    pts = c.reshape(-1, 2)
    w, h = size
    centre = pts.mean(0) / [w, h]
    area = cv2.contourArea(cv2.convexHull(pts.astype(np.float32))) / (w * h)
    rect = cv2.minAreaRect(pts.astype(np.float32))
    return np.array([centre[0], centre[1], np.sqrt(area), rect[2] / 90.0])


def calibrate(views, pattern, size, square=0.025):
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    obj = [objp] * len(views)
    # fx and fy are solved SEPARATELY on purpose: if OBS stretches the image they differ.
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, list(views), size, None, None,
                                                     flags=0)
    per_view = []
    for o, v, r, t in zip(obj, views, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((p - v) ** 2, axis=2)))))
    return rms, K, dist.ravel(), per_view


def report(rms, K, dist, size, n):
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    print("\n================ CALIBRATION RESULT ================")
    print(f" views used        : {n}")
    print(f" reprojection error: {rms:.3f} px   (good < 0.5, OK < 1.0)")
    print(f" fx, fy            : {fx:.1f}, {fy:.1f}   (neo.yaml had 560, 560)")
    print(f" cx, cy            : {cx:.1f}, {cy:.1f}   (image centre {w/2:.0f}, {h/2:.0f})")
    print(f" k1 k2 p1 p2 k3    : {' '.join(f'{v:.4f}' for v in dist[:5])}")
    print(f" horizontal FOV    : {np.degrees(2*np.arctan(w/(2*fx))):.1f} deg")
    problems = []
    if abs(fx / fy - 1) > 0.03:
        print(f" note: fx/fy = {fx/fy:.3f} -> OBS squeezes the picture sideways (expected ~0.8 in this setup). "
              "That's OK: these numbers already account for it.")
        if not 0.7 < fx / fy < 0.9:
            problems.append(f"fx/fy = {fx/fy:.3f} is far from the expected ~0.8: was the board flat? Redo with more views.")
    if abs(cx - w / 2) > 0.08 * w or abs(cy - h / 2) > 0.08 * h:
        problems.append("principal point far from centre: the OBS crop is off-centre. That's OK as long as "
                        "you never change the crop after calibrating.")
    if rms > 1.0:
        problems.append("high error: board not flat, motion blur, or too few varied views. Redo with more "
                        "tilted views near the image edges.")
    for p in problems:
        print(" !!", p)
    if not problems:
        print(" looks consistent.")
    print("====================================================\n")
    return problems


def write_yaml(template, out, K, dist, size):
    txt = open(template).read()
    vals = {"Camera1.fx": K[0, 0], "Camera1.fy": K[1, 1], "Camera1.cx": K[0, 2], "Camera1.cy": K[1, 2],
            "Camera1.k1": dist[0], "Camera1.k2": dist[1], "Camera1.p1": dist[2], "Camera1.p2": dist[3],
            "Camera1.k3": dist[4] if len(dist) > 4 else 0.0,
            "Camera.width": size[0], "Camera.height": size[1]}
    for k, v in vals.items():
        rep = f"{k}: {int(v)}" if k.startswith("Camera.w") or k.startswith("Camera.h") else f"{k}: {v:.6f}"
        txt, n = re.subn(rf"^{re.escape(k)}:.*$", rep, txt, flags=re.M)
        if n == 0:
            txt += "\n" + rep
    txt = txt.replace("%YAML:1.0", "%YAML:1.0\n# CALIBRATED through the phone/OBS pipeline by calibrate_pipeline.py "
                      + time.strftime("%Y-%m-%d %H:%M"), 1)
    open(out, "w").write(txt)
    print(f"wrote {out}  -> run the SLAM exe with this file instead of neo.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="same index you give mono_realtime_localization.exe")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--cols", type=int, default=9, help="INNER corners across")
    ap.add_argument("--rows", type=int, default=6, help="INNER corners down")
    ap.add_argument("--yaml", default="neo.yaml", help="settings file to copy the other values from")
    ap.add_argument("--out", default="neo_calibrated.yaml")
    ap.add_argument("--target", type=int, default=25, help="views to collect")
    ap.add_argument("--roi", default="video_roi.txt",
                    help="crop file from make_ui_mask.py (calibrate the SAME crop SLAM uses)")
    a = ap.parse_args()
    pattern = (a.cols, a.rows)

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        sys.exit("cannot open camera — is OBS Virtual Camera started and the SLAM exe closed?")

    roi = None
    import os
    if os.path.exists(a.roi):
        x, y, w, h = map(int, open(a.roi).read().split()[:4])
        roi = (x, y, w, h)
        print(f"using video crop {w}x{h} at x={x}, y={y} from {a.roi}")
    else:
        print("no video_roi.txt: calibrating the FULL frame (run make_ui_mask.py first if SLAM uses a crop)")
    views, sigs, size = [], [], None
    last_t = 0
    print("Move the chessboard around. Auto-capture of DIFFERENT views. C = calibrate, Q = quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if roi:
            x, y, w, h = roi
            frame = frame[y:y + h, x:x + w].copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        if roi is None and size != (a.width, a.height) and not views:
            print(f"NOTE: camera delivers {size[0]}x{size[1]}, not {a.width}x{a.height}. "
                  "Use exactly what the SLAM exe gets.")
        c = find_corners(gray, pattern, fast=True)
        disp = frame.copy()
        if c is not None:
            cv2.drawChessboardCorners(disp, pattern, c, True)
            s = view_signature(c, size)
            new = all(np.linalg.norm(s - p) > 0.12 for p in sigs)
            if new and time.time() - last_t > 0.7:
                c2 = find_corners(gray, pattern)        # full-quality detection for the stored view
                if c2 is not None:
                    views.append(c2); sigs.append(s); last_t = time.time()
                    print(f"  captured view {len(views)}/{a.target}")
        for s in sigs:                                  # show where views were taken
            cv2.circle(disp, (int(s[0] * size[0]), int(s[1] * size[1])), 6, (0, 200, 0), -1)
        cv2.putText(disp, f"views {len(views)}/{a.target}  (C=calibrate, Q=quit)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("calibrate through the pipeline", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        if k == ord('c') or len(views) >= a.target:
            if len(views) < 10:
                print("need at least 10 views (spread over the whole image)"); continue
            rms, K, dist, per = calibrate(views, pattern, size)
            report(rms, K, dist, size, len(views))
            write_yaml(a.yaml, a.out, K, dist, size)
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
