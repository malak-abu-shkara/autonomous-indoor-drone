# ============================================================
# door_watch2.py = door_watch.py + YOLOv8 IN FLIGHT + MERGE (ATP Test 2 and Test 3 measured during the flight)
#   The drone still uses ONLY the YOLOE door result (door_status.txt is written FIRST, exactly as before).
#   Then, on the SAME picture: YOLOv8 runs, the two are MERGED (rules in det_test.py), and everything is saved:
#     door_watch_frames\<date_time>\det_boxes_flight.csv  every box of YOLOv8 and YOLOE (for the y/n check)
#     Release\det_log.csv     per picture: frame_time, done_time (= merged result written), ms of each model
#     Release\det_merged.txt  the merged boxes of the newest picture
#   RUN instead of door_watch.py:   python door_watch2.py      (det_test.py must be on the Desktop too)
#
# door_watch.py  -  YOLOE "open doorway" finder, LIVE, next to the SLAM program.
#
# The SLAM program (new version) saves the current camera picture every 0.5 s
# (door_frame_0/1.jpg + door_frame.txt, cropped, joysticks painted out). This script
# runs YOLOE with WORDS on each new picture and writes door_status.txt:
#
#   frame_seq,frame_time,done_time,found,score,x_frac,angle_deg,w_frac,heading_at_frame,map_id,tracking,label
#     found      1 = an OPEN door is in the picture (rule below), 0 = not
#     x_frac     where its centre is: 0 = left edge, 0.5 = middle, 1 = right edge
#     angle_deg  how far it is from straight ahead (+ = to the RIGHT), from the camera lens (fx, cx)
#   door_watch_log.csv keeps EVERY picture's result + the drone's position and look direction
#     (step 14: find_doorway.py uses the door sightings of the whole circle from it)
#     heading_at_frame  the drone's SLAM heading when the picture was taken
#                       -> door direction = heading_at_frame + angle_deg (stays right while the drone turns)
#
# The words + rule are the ones tested on 332 drone frames: the door found from the moment it
# entered the picture until it left, 0 false alarms (window, closet, bed, desk, person).
#
# RUN (a 3rd PowerShell window, after starting the SLAM program, before find_doorway.py):
#     cd C:\Users\User\Desktop
#     python door_watch.py
# It keeps running; Ctrl+C stops it. It also saves door_watch_last.jpg (last picture with
# boxes) and door_watch_log.csv in the Release folder - send these when something looks wrong.
# Needs: pip install -U ultralytics   (same YOLOE model as door_yolo_test.py)
# ============================================================
import os, sys, time, math
import cv2

RELEASE = r"C:\Users\User\ORB_SLAM3\build_vs2022\Release"
META = os.path.join(RELEASE, "door_frame.txt")
STATUS = os.path.join(RELEASE, "door_status.txt")
LAST_JPG = os.path.join(RELEASE, "door_watch_last.jpg")
LOG = os.path.join(RELEASE, "door_watch_log.csv")

MODEL = "yoloe-11s-seg.pt"
OPEN_WORDS = ["hallway", "corridor", "open doorway"]
DECOYS = ["closed door", "door", "wardrobe", "cabinet", "mirror", "window",
          "bed", "desk", "chair", "wall"]
CLASSES = OPEN_WORDS + DECOYS
CONF = 0.10
IMG_SIZE = 480                # step 49: tested on 424 real pictures (next door open + closed): 480 finds the
                              #   door MORE often than 640 (closed 56 vs 34, open 75 vs 57) and is ~40% faster
OPEN_MIN_CONF = 0.25          # same rule as the tests
OPEN_MAX_WIDTH = 0.60         # wider boxes = floor / whole wall
FRAME_MIN_CONF = 0.15         # step 34: weaker boxes allowed for the door-frame SIZE only
TRACK_MIN_CONF = 0.10         # step 48: weaker open-word boxes written to door_cands.txt, so find_doorway can
                              #   keep FOLLOWING the door it already found (real flight, far door closed: the
                              #   doorway was still boxed, but only at 0.11-0.21 -> "lost")
CANDS = os.path.join(RELEASE, "door_cands.txt")
OBJECTS = os.path.join(RELEASE, "door_objects.txt")   # step 66f: all boxes (furniture too)
OBJ_MIN_CONF = 0.15
FOLLOW_DOOR_WORDS = ["door", "closed door"]   # step 51: written as candidates too (ONLY for following, never
                              #   for finding): with the next room's door CLOSED, YOLO calls what is seen through
                              #   the doorway "door"/"closed door" (the far door down the hallway), not "open doorway"
# ---- keep SLAM first (step 14b): door_watch must never slow the SLAM program down ----
EVERY_S = 1.0                 # look at one picture per second (the door stays in view ~20 s in a circle)
CPU_THREADS = 2               # YOLOE uses at most this many CPU cores; the rest stay free for SLAM
LOW_PRIORITY = True           # Windows: SLAM always gets the CPU first
# ---- step 47: SAVE EVERY PICTURE (to test new words + measure detection precision) ----
SAVE_FRAMES = True            # False = off (saves disk space)
SAVE_BOXES_ALL = True         # Nov 21: EVERY picture WITH all its YOLOE boxes (door, closed door, wardrobe...) in
#                               "boxes" -> flip through them to see what YOLO saw of door 2 from inside room 2
FRAMES_DIR = os.path.join(RELEASE, "door_watch_frames", time.strftime("%Y%m%d_%H%M%S"))
# ---- door_watch2: YOLOv8 in flight + merge ----
# the SAME YOLOv8 file the SLAM program uses (yolov8n.onnx). If it is not found: yolov8n.pt (downloaded).
V8_MODEL = os.path.join(RELEASE, "yolov8n.onnx")
V8_CONF = 0.40
V8_IMG = 640                  # an .onnx file is made for ONE size - 640 is the normal YOLOv8 export size
DET_LOG = os.path.join(RELEASE, "det_log.csv")
DET_MERGED = os.path.join(RELEASE, "det_merged.txt")
SKIP_WORDS = ("wall",)        # not an object: not checked in Test 2
LOG_HEADER = ("frame_seq,frame_time,done_time,found,score,x_frac,angle_deg,w_frac,heading,map_id,label,ms,"
              "tracking,x,y,z,fwd_x,fwd_y,fwd_z")


def be_gentle():
    """Low priority + few threads: when the CPU is busy, Windows runs SLAM first."""
    try:
        import torch
        torch.set_num_threads(CPU_THREADS)
    except Exception:
        pass
    cv2.setNumThreads(1)
    if LOW_PRIORITY and sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
            print("running at LOW priority (SLAM comes first), one picture per", EVERY_S, "s")
        except Exception:
            pass


def load():
    from ultralytics import YOLOE
    m = YOLOE(MODEL)
    try:
        m.set_classes(CLASSES, m.get_text_pe(CLASSES))
    except (AttributeError, TypeError):
        m.set_classes(CLASSES)
    return m


COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]


def load_v8():
    global V8_MODEL
    from ultralytics import YOLO
    if not os.path.exists(V8_MODEL):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.onnx")
        V8_MODEL = alt if os.path.exists(alt) else "yolov8n.pt"
        print("   (yolov8n.onnx not in Release - using", V8_MODEL, ")")
    return YOLO(V8_MODEL, task="detect")


def v8_name(names, k):
    """class name; an .onnx made outside Ultralytics may have only numbers -> COCO name"""
    n = names.get(k, str(k)) if isinstance(names, dict) else str(k)
    return COCO[k] if (n == str(k) or n.startswith("class")) and k < len(COCO) else n


def read_meta():
    try:
        p = open(META).readline().strip().split(",")
        if len(p) < 18:
            return None
        return dict(seq=int(p[0]), t=float(p[1]), frame=int(p[2]), tracking=int(p[3]), map_id=int(p[5]),
                    pos=(float(p[6]), float(p[7]), float(p[8])), heading=float(p[9]),
                    fwd=(float(p[10]), float(p[11]), float(p[12])), file=p[13], w=int(p[14]), h=int(p[15]),
                    fx=float(p[16]), cx=float(p[17]))
    except (OSError, ValueError, IndexError):
        return None


def atomic_write(path, text):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError:
        pass                                   # the reader had it open: next time


def main():
    be_gentle()
    print("loading YOLOE ...")
    m = load()
    print("loading YOLOv8 ...", V8_MODEL)
    m8 = load_v8()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from det_test import merge_frame, FIELDS            # the SAME merge rules as the offline test
    import csv as _csv
    folder = os.path.basename(FRAMES_DIR)
    new_det = not os.path.exists(DET_LOG)
    det_log = open(DET_LOG, "a", buffering=1)
    if new_det:
        det_log.write("frame_seq,frame_time,door_time,done_time,ms_yoloe,ms_yolov8,ms_merge,n_yoloe,n_yolov8,n_merged\n")
    os.makedirs(FRAMES_DIR, exist_ok=True)
    box_f = open(os.path.join(FRAMES_DIR, "det_boxes_flight.csv"), "w", newline="")
    box_w = _csv.DictWriter(box_f, FIELDS); box_w.writeheader()
    print("watching", META, "  (Ctrl+C = stop)")
    if SAVE_FRAMES:
        print("saving every picture to", FRAMES_DIR)
    # step 14: the log also keeps WHERE the drone was and WHERE it looked for every picture, so
    # find_doorway.py can use the door sightings of the WHOLE circle (not only the last picture).
    try:
        old = open(LOG).readline().strip()
        if old and old != LOG_HEADER:                  # log of the old version: keep it aside
            os.replace(LOG, LOG.replace(".csv", "_old.csv"))
    except OSError:
        pass
    new_log = not os.path.exists(LOG)
    log = open(LOG, "a", buffering=1)
    if new_log:
        log.write(LOG_HEADER + "\n")
    last_seq, said, last_t = None, False, 0.0
    while True:
        meta = read_meta()
        if meta is not None and meta["seq"] != last_seq and meta["t"] - last_t < EVERY_S - 0.05:
            time.sleep(0.05); continue                  # too soon: skip this picture
        if meta is None or meta["seq"] == last_seq:
            if meta is None and not said:
                print("  waiting for door_frame.txt - is the NEW SLAM program running?"); said = True
            time.sleep(0.05); continue
        img = cv2.imread(os.path.join(RELEASE, meta["file"]))
        if img is None:
            time.sleep(0.05); continue
        last_seq, last_t = meta["seq"], meta["t"]
        if SAVE_FRAMES:                                 # the CLEAN picture, before any boxes are drawn
            try:
                os.makedirs(os.path.join(FRAMES_DIR, "raw"), exist_ok=True)
                cv2.imwrite(os.path.join(FRAMES_DIR, "raw", f"{meta['seq']:05d}.jpg"), img)
            except (OSError, cv2.error):
                pass
        t0 = time.time()
        r = m.predict(img, conf=CONF, imgsz=IMG_SIZE, verbose=False)[0]
        h, w = img.shape[:2]
        boxes = []
        for b in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            boxes.append((CLASSES[int(b.cls[0])], float(b.conf[0]), x1, y1, x2, y2))
        opens = [b for b in boxes if b[0] in OPEN_WORDS and b[1] >= OPEN_MIN_CONF
                 and (b[4] - b[2]) <= OPEN_MAX_WIDTH * w]
        best = max(opens, key=lambda b: b[1]) if opens else None
        ms = (time.time() - t0) * 1000
        if best:
            u = 0.5 * (best[2] + best[4])
            fx = meta["fx"] if meta["fx"] > 0 else w             # lens: pixel -> angle
            cx = meta["cx"] if meta["cx"] > 0 else w / 2
            angle = math.degrees(math.atan((u - cx) / fx))
            found, score, xf, wf, label = 1, best[1], u / w, (best[4] - best[2]) / w, best[0]
        else:
            found, score, xf, angle, wf, label = 0, 0.0, -1.0, 0.0, 0.0, "-"
        # step 34: the WHOLE door frame = the biggest open box (score >= FRAME_MIN_CONF) around the
        # chosen box's centre. Used by the approach: it grows when the drone gets close.
        frame_box = None
        if best:
            u = 0.5 * (best[2] + best[4])
            around = [b for b in boxes if b[0] in OPEN_WORDS and b[1] >= FRAME_MIN_CONF
                      and (b[4] - b[2]) <= OPEN_MAX_WIDTH * w and b[2] <= u <= b[4]] + [best]
            frame_box = max(around, key=lambda b: (b[4] - b[2]) * (b[5] - b[3]))
        fwf = (frame_box[4] - frame_box[2]) / w if frame_box else 0.0
        fhf = (frame_box[5] - frame_box[3]) / h if frame_box else 0.0
        line = (f"{meta['seq']},{meta['t']:.3f},{time.time():.3f},{found},{score:.3f},{xf:.3f},"
                f"{angle:.1f},{wf:.3f},{meta['heading']:.2f},{meta['map_id']},{meta['tracking']},{label},{fwf:.3f},{fhf:.3f}\n")
        # step 48: every open-word box (also weak ones) -> door_cands.txt   seq;label,score,angle,w,h|...
        cands = []
        fx_ = meta["fx"] if meta["fx"] > 0 else w
        cx_ = meta["cx"] if meta["cx"] > 0 else w / 2
        for b in boxes:
            if (b[0] in OPEN_WORDS or b[0] in FOLLOW_DOOR_WORDS) and b[1] >= TRACK_MIN_CONF \
                    and (b[4] - b[2]) <= OPEN_MAX_WIDTH * w:
                ub = 0.5 * (b[2] + b[4])
                cands.append(f"{b[0]},{b[1]:.3f},{math.degrees(math.atan((ub - cx_) / fx_)):.1f},"
                             f"{(b[4] - b[2]) / w:.3f},{(b[5] - b[3]) / h:.3f}")
        atomic_write(CANDS, f"{meta['seq']};" + "|".join(cands) + "\n")
        # step 66f: ALL boxes (also bed, wardrobe, desk, chair ...) -> door_objects.txt   seq;label,score,angle,w,h|...
        # The brain uses them when no doorway shape is seen: furniture seen through the door = the next room.
        objs = []
        for b in boxes:
            if b[1] >= OBJ_MIN_CONF:
                ub = 0.5 * (b[2] + b[4])
                objs.append(f"{b[0]},{b[1]:.3f},{math.degrees(math.atan((ub - cx_) / fx_)):.1f},"
                            f"{(b[4] - b[2]) / w:.3f},{(b[5] - b[3]) / h:.3f}")
        atomic_write(OBJECTS, f"{meta['seq']};" + "|".join(objs) + "\n")
        atomic_write(STATUS, line)
        door_time = time.time()                         # the drone's result is out (same as door_watch.py)
        # ---- door_watch2: YOLOv8 on the same picture + MERGE (after the drone already has its result) ----
        t8 = time.time()
        r8 = m8.predict(img, conf=V8_CONF, imgsz=V8_IMG, verbose=False)[0]
        ms8 = (time.time() - t8) * 1000
        tm = time.time()
        rows_e, rows_8 = [], []
        for k, (name, c, x1, y1, x2, y2) in enumerate(boxes):
            if c >= OBJ_MIN_CONF and name not in SKIP_WORDS:
                rows_e.append(dict(detector="YOLOE", folder=folder, frame=meta["seq"], box=k, label=name,
                                   score=f"{c:.3f}", x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                                   ms=f"{ms:.0f}", correct=""))
        for k, b in enumerate(r8.boxes):
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            rows_8.append(dict(detector="YOLOv8", folder=folder, frame=meta["seq"], box=k,
                               label=v8_name(r8.names, int(b.cls[0])), score=f"{float(b.conf[0]):.3f}",
                               x1=x1, y1=y1, x2=x2, y2=y2, ms=f"{ms8:.0f}", correct=""))
        merged = merge_frame(rows_8, rows_e)
        atomic_write(DET_MERGED, f"{meta['seq']};" + "|".join(
            f"{r['label']},{r['score']},{r['detector']},{r['x1']},{r['y1']},{r['x2']},{r['y2']}" for r in merged) + "\n")
        done_all = time.time()
        msm = (done_all - tm) * 1000
        det_log.write(f"{meta['seq']},{meta['t']:.3f},{door_time:.3f},{done_all:.3f},{ms:.0f},{ms8:.0f},{msm:.1f},"
                      f"{len(rows_e)},{len(rows_8)},{len(merged)}\n")
        for rr in rows_e + rows_8:
            box_w.writerow(rr)
        for kind, rr in (("YOLOE", rows_e), ("YOLOv8", rows_8)):
            if not rr:                                  # keep the picture's time even without boxes
                box_w.writerow(dict(detector=kind, folder=folder, frame=meta["seq"], box=-1, label="-", score="0",
                                    x1=0, y1=0, x2=0, y2=0, ms=f"{ms if kind == 'YOLOE' else ms8:.0f}", correct="none"))
        box_f.flush()
        log.write(f"{meta['seq']},{meta['t']:.3f},{door_time:.3f},{found},{score:.3f},{xf:.3f},"
                  f"{angle:.1f},{wf:.3f},{meta['heading']:.2f},{meta['map_id']},{label},{ms:.0f},"
                  f"{meta['tracking']},{meta['pos'][0]:.6f},{meta['pos'][1]:.6f},{meta['pos'][2]:.6f},"
                  f"{meta['fwd'][0]:.6f},{meta['fwd'][1]:.6f},{meta['fwd'][2]:.6f}\n")
        # picture with the boxes, for checking
        for name, c, x1, y1, x2, y2 in boxes:
            col = (0, 200, 255) if name in OPEN_WORDS else (150, 150, 150)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(img, f"{name} {c:.2f}", (int(x1), max(20, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if best:
            cv2.rectangle(img, (int(best[2]), int(best[3])), (int(best[4]), int(best[5])), (0, 255, 0), 5)
        if frame_box:   # blue = whole door frame (for the approach)
            cv2.rectangle(img, (int(frame_box[2]), int(frame_box[3])), (int(frame_box[4]), int(frame_box[5])),
                          (255, 0, 0), 3)
        try:
            cv2.imwrite(LAST_JPG, img)
        except cv2.error:
            pass
        if SAVE_BOXES_ALL:                              # Nov 21: every picture with its boxes + SLAM heading
            try:
                os.makedirs(os.path.join(FRAMES_DIR, "boxes"), exist_ok=True)
                cv2.putText(img, f"#{meta['seq']}  heading {meta['heading']:+.0f}  map {meta['map_id']}",
                            (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(FRAMES_DIR, "boxes", f"{meta['seq']:05d}.jpg"), img)
            except (OSError, cv2.error):
                pass
        if SAVE_FRAMES and found:                       # the picture WITH boxes, only when it found a door
            try:
                os.makedirs(os.path.join(FRAMES_DIR, "found"), exist_ok=True)
                cv2.imwrite(os.path.join(FRAMES_DIR, "found", f"{meta['seq']:05d}.jpg"), img)
            except (OSError, cv2.error):
                pass
        print(f"  #{meta['seq']:5d}  {'OPEN DOOR' if found else '-        '}"
              + (f"  {label} {score:.2f}  at {xf*100:3.0f}%  angle {angle:+5.1f} deg" if found else "")
              + f"   (YOLOE {ms:.0f} ms, YOLOv8 {ms8:.0f} ms, all {(done_all - meta['t']) * 1000:.0f} ms;"
              f" boxes E {len(rows_e)} / v8 {len(rows_8)} / merged {len(merged)})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ndoor_watch stopped.")
