# ============================================================
# make_ui_mask.py  —  find EXACTLY which pixels are DJI Fly overlay
# (joystick lines, labels, icons, HUD text) and where the real video is,
# so SLAM + YOLO can use ALL the rest of the picture.
#
# The DJI Fly joysticks appear ONLY AFTER TAKEOFF, so the snapshots must be
# taken IN FLIGHT, from the real flight screen. Only the overlay is identical
# in snapshots of very DIFFERENT views; the room is different. Pixels that change
# much less than the room (overlay is often semi-transparent) and sit on an edge,
# or outlines found at the same pixel in almost every snapshot = overlay strokes.
# Flat areas are left alone; the room inside the translucent joysticks stays.
#
#   Close mono_realtime_localization.exe first (it holds the camera).
#   Take off, MANUAL CONTROL (joysticks visible), hover ~1 m in an OPEN spot.
#
#   A) python make_ui_mask.py --camera 2 --auto-fly          (RECOMMENDED)
#      The tool TURNS the drone itself (yaw ~45 deg steps + small up/down,
#      via drone_control.py / ADB, like the autopilot) and takes a snapshot
#      after each step once the picture is steady. Ctrl+C stops it.
#   B) python make_ui_mask.py --camera 2 --auto-capture
#      YOU fly (turn to new directions, then let go of the sticks); the tool
#      takes a snapshot automatically when the view is NEW and STEADY.
#   C) SPACE = snapshot by hand, M = make the mask, Q = quit (always available)
#   Or from saved pictures:  python make_ui_mask.py --folder ui_samples
#
# OUTPUT (copy into the Release folder):
#   video_roi.txt        x y w h of the real video (black bars cut away)
#   ui_mask.png          overlay strokes inside that crop (white = overlay)
#   ui_mask_check.png    snapshot with the overlay marked red (please check it)
#   neo_cropped.yaml     neo.yaml with cx, cy, width, height adjusted to the crop
# ============================================================
import argparse, glob, os, re, sys, time
import numpy as np
import cv2


def detect_video_roi(samples, min_change=8.0):
    """Real video = columns/rows whose pixels CHANGE between the (very different)
    snapshots. Phone borders / bars never change, whatever their colour (the real
    phone border was dark GREY, so a 'dark = bar' rule failed)."""
    G = np.stack([cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in samples]).astype(np.float32)
    sd = G.std(0)
    # a column/row is video if a good part of it (25%+) changes; rows full of HUD
    # (banner, battery, timer) are still mostly video (first test cut them off)
    col = np.percentile(sd, 75, axis=0) > min_change
    row = np.percentile(sd, 75, axis=1) > min_change

    def longest_run(b):
        best, cur, start, bs = 0, 0, 0, 0
        for i, v in enumerate(b):
            if v:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best:
                    best, bs = cur, start
            else:
                cur = 0
        return bs, best

    x, w = longest_run(col)
    y, h = longest_run(row)
    m = 3                                   # step inside the edge a little
    x, y, w, h = x + m, y + m, w - 2 * m, h - 2 * m
    w -= w % 2; h -= h % 2
    return int(x), int(y), int(w), int(h)


def overlay_mask(samples, roi, static_ratio=0.35, dilate_px=3):
    """Overlay strokes = pixels that change MUCH LESS than the room between very
    different views (DJI Fly elements are often SEMI-transparent, so they are not
    perfectly constant: a 75%-opaque label still changes by 25% of the room's change)
    AND that lie on an edge of the median picture (flat areas give no features)."""
    x, y, w, h = roi
    S = np.stack([s[y:y + h, x:x + w] for s in samples]).astype(np.float32)   # (N,h,w,3)
    sd = S.std(0).max(2)                                                     # worst colour channel
    typical = float(np.median(sd))                                           # how much the ROOM changes
    static = sd < static_ratio * typical
    med = np.median(S, 0).astype(np.uint8)
    edges = cv2.Canny(cv2.cvtColor(med, cv2.COLOR_BGR2GRAY), 30, 90)
    near_edge = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    # Outlines of TRANSLUCENT elements (darkened buttons, joystick knob): their colour
    # follows the room, but the outline is at the SAME pixel in every snapshot.
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    persist = np.zeros(sd.shape, np.float32)
    for s in S.astype(np.uint8):
        e = cv2.Canny(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), 30, 90)
        persist += (cv2.dilate(e, k3) > 0)
    persist /= len(S)
    fixed_outline = persist >= 0.75
    m = ((static & near_edge) | fixed_outline).astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):                         # isolated specks = coincidence, not overlay
        if stats[i, cv2.CC_STAT_AREA] < 12:
            m[lab == i] = 0
    k = 2 * dilate_px + 1                         # FAST looks at a radius-3 circle around a pixel
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def _edges(frame, roi=None):
    f = frame if roi is None else frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
    g = cv2.cvtColor(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.Canny(g, 40, 100) > 0, g


def view_is_new(frame, kept_edges_list):
    """True if the ROOM part of this view differs from EVERY earlier snapshot.
    The overlay has many edges (labels, rings, text) that never move, so they are
    discounted: edges present in all earlier snapshots are treated as overlay.
    (Without this, the overlay edges alone made every view look 'not new'.)"""
    e, _ = _edges(frame)
    if not kept_edges_list:
        return e.sum() >= 150, e
    if len(kept_edges_list) >= 2:
        common = np.logical_and.reduce(kept_edges_list)        # ~ the overlay
        e_room, need = e & ~common, 0.5
    else:
        e_room, need = e, 0.3                                   # 1 snapshot: overlay not known yet
    if e_room.sum() < 100:
        return False, e
    for k in kept_edges_list:
        if (e_room & ~k).sum() / e_room.sum() < need:
            return False, e
    return True, e


def is_steady(frame, prev_gray):
    """Picture not changing (drone hovering, sticks released): sharp, knob centred."""
    _, g = _edges(frame)
    if prev_gray is None:
        return False, g
    return float(np.mean(np.abs(g.astype(np.int16) - prev_gray.astype(np.int16)))) < 4.0, g


def views_are_different(samples, roi):
    """Fraction of pixel pairs that changed between consecutive snapshots."""
    x, y, w, h = roi
    g = [cv2.cvtColor(s[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.int16) for s in samples]
    return [float(np.mean(np.abs(a - b) > 25)) for a, b in zip(g[:-1], g[1:])]


def write_yaml(template, out, roi, pixel_aspect=1.0):
    x, y, w, h = roi
    txt = open(template).read()
    def get(k, d):
        m = re.search(rf"^{re.escape(k)}:\s*([-\d.eE+]+)", txt, re.M)
        return float(m.group(1)) if m else d
    cx, cy = get("Camera1.cx", 640.0) - x, get("Camera1.cy", 360.0) - y
    fx = get("Camera1.fx", 560.0) * pixel_aspect      # OBS squeezes the picture sideways
    for k, v in {"Camera1.fx": f"{fx:.3f}", "Camera1.cx": f"{cx:.3f}", "Camera1.cy": f"{cy:.3f}",
                 "Camera.width": str(w), "Camera.height": str(h)}.items():
        txt, n = re.subn(rf"^{re.escape(k)}:.*$", f"{k}: {v}", txt, flags=re.M)
        if n == 0:
            txt += f"\n{k}: {v}"
    txt = txt.replace("%YAML:1.0", f"%YAML:1.0\n# CROPPED to the real video ({w}x{h} at x={x}, y={y}) "
                      f"by make_ui_mask.py. cx,cy shifted; fx x{pixel_aspect} (pixel aspect of the OBS picture).", 1)
    open(out, "w").write(txt)


def build(samples, args):
    roi = detect_video_roi(samples)
    x, y, w, h = roi
    full = samples[0].shape[1] * samples[0].shape[0]
    print(f"\nreal video: x={x} y={y} {w}x{h}  ({100*w*h/full:.0f}% of the OBS frame; the rest is black bars)")
    diff = views_are_different(samples, roi)
    weak = [i + 1 for i, d in enumerate(diff) if d < 0.25]
    if weak:
        print(f"  WARNING: snapshots {weak} look too similar to the one before. Turn the drone MORE "
              "between snapshots (different wall / object each time).")
    m = overlay_mask(samples, roi, args.static_ratio, args.dilate)
    frac = np.count_nonzero(m) / m.size
    print(f"overlay strokes: {100*frac:.1f}% of the video is hidden from SLAM/YOLO "
          f"-> {100*(1-frac):.1f}% of the video is kept")
    if frac > 0.20:
        print("  WARNING: more than 20% marked as overlay: probably too few / too similar snapshots.")

    cv2.imwrite(os.path.join(args.out, "ui_mask.png"), m)
    with open(os.path.join(args.out, "video_roi.txt"), "w") as f:
        f.write(f"{x} {y} {w} {h}\n")
    chk = samples[-1].copy()
    crop = chk[y:y + h, x:x + w]
    red = crop.copy(); red[m > 0] = (0, 0, 255)
    chk[y:y + h, x:x + w] = cv2.addWeighted(crop, 0.3, red, 0.7, 0)
    cv2.rectangle(chk, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(args.out, "ui_mask_check.png"), chk)
    if os.path.exists(args.yaml):
        write_yaml(args.yaml, os.path.join(args.out, "neo_cropped.yaml"), roi, getattr(args, "pixel_aspect", 1.0))
        print("wrote neo_cropped.yaml (start the SLAM exe with it)")
    print("wrote video_roi.txt, ui_mask.png, ui_mask_check.png  -> copy them to the Release folder\n")
    return roi, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="the same index the SLAM exe uses")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--folder", help="build from saved snapshots (png/jpg) instead of the camera")
    ap.add_argument("--yaml", default="neo.yaml")
    ap.add_argument("--out", default=".")
    ap.add_argument("--static-ratio", type=float, default=0.35,
                    help="overlay = changes less than this fraction of the room's typical change")
    ap.add_argument("--dilate", type=int, default=3)
    ap.add_argument("--count", type=int, default=8, help="snapshots to take")
    ap.add_argument("--pixel-aspect", type=float, default=0.8,
                    help="width/height of a circle in the OBS picture (0.8 = phone 20:9 stretched to 16:9)")
    ap.add_argument("--auto-fly", action="store_true", help="turn the drone automatically (ADB) and snapshot")
    ap.add_argument("--auto-capture", action="store_true", help="you fly; snapshot when the view is new + steady")
    ap.add_argument("--yaw-hold", type=float, default=0.6, help="seconds of right-yaw per step (~45 deg)")
    a = ap.parse_args()

    if a.folder:
        files = sorted(glob.glob(os.path.join(a.folder, "*.png")) + glob.glob(os.path.join(a.folder, "*.jpg")))
        samples = [cv2.imread(f) for f in files]
        if len(samples) < 6:
            sys.exit(f"need >= 6 snapshots, found {len(samples)}")
        build(samples, a)
        return

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        sys.exit("cannot open the camera: OBS Virtual Camera started? SLAM exe closed? right --camera index?")
    os.makedirs("ui_samples", exist_ok=True)
    samples, kept = [], []

    def fresh_frame(n=6):
        f = None
        for _ in range(n):                    # drop frames the camera buffered earlier
            ok, g = cap.read()
            if ok:
                f = g
        return f

    def take(f, why):
        samples.append(f.copy())
        kept.append(cv2.dilate(_edges(f)[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        cv2.imwrite(f"ui_samples/sample_{len(samples):02d}.png", f)
        print(f"  snapshot {len(samples)}/{a.count} taken ({why})")

    def show(f, text):
        d = f.copy()
        cv2.putText(d, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(d, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("make_ui_mask", d)
        return cv2.waitKey(1) & 0xFF

    print("\nTAKE OFF first, switch to MANUAL CONTROL (joysticks visible), hover ~1 m in an OPEN spot.")
    try:
        if a.auto_fly:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            sys.path.insert(0, os.path.expanduser("~/Desktop"))
            import drone_control as dc
            print("Using phone:", dc.connect())
            input(">>> Drone HOVERING with the joysticks on screen, space all around? Press ENTER to start... ")
            step = 0
            while len(samples) < a.count:
                step += 1
                if step > a.count * 4:
                    print("  views keep looking the same: stopping. Turn the drone by hand (--auto-capture).")
                    break
                dc.rotate_right(a.yaw_hold)                    # turn to a new direction
                (dc.up if step % 2 else dc.down)(0.3)          # small height change: moves horizontal edges
                t0 = time.time(); prev = None; steady_n = 0
                while time.time() - t0 < 8.0:                  # wait until the picture is steady
                    f = fresh_frame(2)
                    if f is None:
                        continue
                    st, prev = is_steady(f, prev)
                    steady_n = steady_n + 1 if st else 0
                    if show(f, f"AUTO-FLY step {step}: waiting for a steady picture...") in (ord('q'), 27):
                        raise KeyboardInterrupt
                    if steady_n >= 3 and time.time() - t0 > 1.5:
                        break
                f = fresh_frame()
                new, _ = view_is_new(f, kept)
                if new:
                    take(f, "auto-fly")
                else:
                    print(f"  step {step}: view too similar to an earlier snapshot, turning further")
        else:
            prev = None; steady_n = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    continue
                k = show(f, f"snapshots {len(samples)}/{a.count}  " +
                         ("AUTO: turn to a NEW direction, let go of the sticks" if a.auto_capture
                          else "SPACE=take  M=make mask  Q=quit"))
                if a.auto_capture:
                    st, prev = is_steady(f, prev)
                    steady_n = steady_n + 1 if st else 0
                    if steady_n >= 4:
                        new, _ = view_is_new(f, kept)
                        if new:
                            take(f, "auto-capture: new + steady view")
                            steady_n = 0
                if k == ord(' '):
                    take(f, "SPACE")
                if (k in (ord('m'), ord('M')) or len(samples) >= a.count) and len(samples) >= 6:
                    break
                if k in (ord('q'), 27):
                    break
    except KeyboardInterrupt:
        print("\nstopped.")
    cap.release(); cv2.destroyAllWindows()
    if len(samples) >= 6:
        build(samples, a)
        print("You can LAND now.")
    else:
        print(f"only {len(samples)} snapshots (need >= 6): nothing built. Snapshots are kept in ui_samples/.")


if __name__ == "__main__":
    main()
