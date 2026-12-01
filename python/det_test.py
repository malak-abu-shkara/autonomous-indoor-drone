# ============================================================
# det_test.py  -  ATP Test 2: detection precision (>= 85%) of YOLOv8 AND YOLOE, on ALL object types.
#                 Not only the door: every box each detector draws is checked by a person.
#
#   YOLOv8   = yolov8n.onnx      (the SAME ONNX the SLAM program runs - NOT yolov8s.pt)
#   YOLOE    = yoloe-11s-seg.pt  (open vocabulary, built on YOLO11 - the one door_watch.py uses in flight)
#
# STEP A - detect (no flying, on pictures saved by door_watch in real flights):
#     cd C:\Users\User\Desktop
#     python det_test.py run 20261112_101246 1 765 10
#           (folder)  (first) (last) (every 10th picture -> about 40-80 pictures per flight)
#   -> det_check\<folder>_v8\*.jpg, det_check\<folder>_e\*.jpg  (numbered boxes)  +  det_check\det_boxes.csv
#   Run it for 5 flights or more so that there are at least 200 boxes per detector.
#
# OR STEP A in FLIGHT: fly with door_watch2.py (YOLOv8 + YOLOE live), then
#     python det_test.py flight 20261112_143000      (the door_watch_frames folder of that flight)
#
# STEP B - a person checks the boxes (one window per box; the box is drawn THICK):
#     python det_test.py review          every box
#     python det_test.py review 200      a random sample of 200 merged + 200 YOLOE + 200 YOLOv8 boxes, one by one
#     python det_test.py fast 200        FASTEST: the same sample, one window per PICTURE, all its boxes at once:
#                                        press the NUMBER of a wrong box (turns red), ENTER = picture done
#     python det_test.py pics 60         RANDOM PICTURES: 60 random pictures of the flight, every box in them
#                                        (same keys as fast). Not every frame - only these 60.
#        y = correct (the object is really that)     n = wrong     s = skip (cannot tell)     q = save + quit
#   You can stop with q and go on later - answers are saved in det_boxes.csv.
#
# STEP C - the result:
#     python det_test.py result
#   -> precision per detector, per class, and MERGED (YOLOv8 + YOLOE together); time per picture per detector
#   MERGED uses the answers you already gave (no extra checking): see merge_frame() below.
# ============================================================
import csv, math, os, sys, time

RELEASE = r"C:\Users\User\ORB_SLAM3\build_vs2022\Release"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "det_check")
CSV = os.path.join(OUT, "det_boxes.csv")
# the SAME YOLOv8 the SLAM program uses (yolov8n.onnx). Looked for in Release, then in models\yolo,
# then next to this script; if none is found it falls back to the downloaded yolov8n.pt.
V8_ONNX_PATHS = [os.path.join(RELEASE, "yolov8n.onnx"),
                 r"C:\Users\User\ORB_SLAM3\models\yolo\yolov8n.onnx",
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.onnx")]
MODEL_E = "yoloe-11s-seg.pt"
HOUSE_WORDS = ["door", "open doorway", "hallway", "bed", "chair", "table", "desk", "sofa", "wardrobe",
               "cabinet", "shelf", "window", "mirror", "lamp", "radiator", "curtain", "plant", "person",
               "television", "laptop", "backpack", "bottle", "pillow", "toy"]
CONF_V8, IMG_V8 = 0.40, 640     # YOLOv8: normal COCO limit (ONNX is fixed at 640)
CONF_E, IMG_E = 0.15, 480        # YOLOE: the SAME as door_watch in flight (its scores are low: 0.15 - 0.6)
GOAL = 85.0
FIELDS = ["detector", "folder", "frame", "box", "label", "score", "x1", "y1", "x2", "y2", "ms", "correct"]

# the 80 COCO class names, in order - used if the .onnx reports only numbers for its classes
COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]


def v8_name(names, k):
    """class name for a YOLOv8 box; an .onnx made outside Ultralytics may have only numbers -> COCO name"""
    n = names.get(k, str(k)) if isinstance(names, dict) else str(k)
    return COCO[k] if (n == str(k) or n.startswith("class")) and k < len(COCO) else n


def load(kind):
    if kind == "v8":
        from ultralytics import YOLO
        path = next((p for p in V8_ONNX_PATHS if os.path.exists(p)), None)
        if path is None:
            print("   (yolov8n.onnx not found - using the downloaded yolov8n.pt instead)")
            path = "yolov8n.pt"
        else:
            print("   YOLOv8 model:", path)
        return YOLO(path, task="detect"), CONF_V8, IMG_V8
    from ultralytics import YOLOE
    m = YOLOE(MODEL_E)
    try:
        m.set_classes(HOUSE_WORDS, m.get_text_pe(HOUSE_WORDS))
    except (AttributeError, TypeError):
        m.set_classes(HOUSE_WORDS)
    return m, CONF_E, IMG_E


def read_rows():
    if not os.path.exists(CSV):
        return []
    return list(csv.DictReader(open(CSV, newline="")))


def write_rows(rows):
    os.makedirs(OUT, exist_ok=True)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def run(folder, a, b, every):
    import cv2
    raw = os.path.join(RELEASE, "door_watch_frames", folder, "raw")
    frames = [n for n in range(a, b + 1, every) if os.path.exists(os.path.join(raw, f"{n:05d}.jpg"))]
    print(f"{len(frames)} pictures from {raw}")
    rows = [r for r in read_rows() if r["folder"] != folder]          # run again = replace this folder
    for kind in ("v8", "e"):
        m, conf, IMG = load(kind)
        out = os.path.join(OUT, f"{folder}_{kind}")
        os.makedirs(out, exist_ok=True)
        first = cv2.imread(os.path.join(raw, f"{frames[0]:05d}.jpg"))
        m.predict(first, conf=conf, imgsz=IMG, verbose=False)                 # warm-up
        test = m.predict(first, conf=0.05, imgsz=IMG, verbose=False)[0]       # check: does it see anything?
        tn = test.names
        print(f"  {kind}: check on picture #{frames[0]}: {len(test.boxes)} boxes at score >= 0.05, best "
              + ", ".join(f"{(v8_name(tn, int(b.cls[0])) if kind == 'v8' else tn[int(b.cls[0])])} "
                          f"{float(b.conf[0]):.2f}" for b in list(test.boxes)[:5]))
        nbox = 0
        for n in frames:
            img = cv2.imread(os.path.join(raw, f"{n:05d}.jpg"))
            t0 = time.perf_counter()
            r = m.predict(img, conf=conf, imgsz=IMG, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
            names = r.names
            for k, bx in enumerate(r.boxes):
                x1, y1, x2, y2 = [int(v) for v in bx.xyxy[0].tolist()]
                cls = int(bx.cls[0])
                lab = v8_name(names, cls) if kind == "v8" else names[cls]
                sc = float(bx.conf[0])
                rows.append(dict(detector="YOLOv8" if kind == "v8" else "YOLOE", folder=folder, frame=n, box=k,
                                 label=lab, score=f"{sc:.3f}", x1=x1, y1=y1, x2=x2, y2=y2, ms=f"{ms:.0f}", correct=""))
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
                cv2.putText(img, f"{k}:{lab} {sc:.2f}", (x1 + 3, max(18, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 220, 255), 2)
                nbox += 1
            if len(r.boxes) == 0:     # keep the time of pictures without boxes too
                rows.append(dict(detector="YOLOv8" if kind == "v8" else "YOLOE", folder=folder, frame=n, box=-1,
                                 label="-", score="0", x1=0, y1=0, x2=0, y2=0, ms=f"{ms:.0f}", correct="none"))
            cv2.imwrite(os.path.join(out, f"{n:05d}.jpg"), img)
        print(f"  {'YOLOv8' if kind == 'v8' else 'YOLOE'}: {nbox} boxes in {len(frames)} pictures -> {out}")
        del m
    write_rows(rows)
    print("saved", CSV, "\nnext: python det_test.py review")


def flight(folder):
    """boxes saved DURING the flight by door_watch2.py -> det_boxes.csv (then review + result as usual)"""
    src = os.path.join(RELEASE, "door_watch_frames", folder, "det_boxes_flight.csv")
    if not os.path.exists(src):
        print("not found:", src, "- was door_watch2.py running in that flight?"); return
    new = list(csv.DictReader(open(src, newline="")))
    rows = [r for r in read_rows() if r["folder"] != folder] + new
    write_rows(rows)
    n8 = sum(1 for r in new if r["detector"] == "YOLOv8" and r["box"] != "-1")
    ne = sum(1 for r in new if r["detector"] == "YOLOE" and r["box"] != "-1")
    print(f"flight {folder}: {n8} YOLOv8 boxes + {ne} YOLOE boxes added -> {CSV}\nnext: python det_test.py review")


def pick_sample(rows, n):
    """A RANDOM SAMPLE instead of every box: n boxes of the MERGED result + n of YOLOE + n of YOLOv8
    (a box can count for two groups). Always the same sample (fixed seed), so you can stop and go on."""
    import random
    key = lambda r: (r["detector"], r["folder"], r["frame"], r["box"])
    real = [r for r in rows if r["box"] != "-1"]
    merged = {key(r) for r in merged_rows(rows)}
    order = sorted(real, key=key)
    random.Random(7).shuffle(order)
    want = set()
    for group in ("MERGED", "YOLOE", "YOLOv8"):
        cnt = 0
        for r in order:
            if cnt >= n:
                break
            if (group == "MERGED" and key(r) in merged) or r["detector"] == group:
                want.add(key(r)); cnt += 1
    return [r for r in order if key(r) in want]


def review(sample=0):
    import cv2
    rows = read_rows()
    pool = pick_sample(rows, sample) if sample else rows
    todo = [r for r in pool if r["correct"] == ""]
    if sample:
        print(f"RANDOM SAMPLE: {sample} merged + {sample} YOLOE + {sample} YOLOv8 boxes (or fewer if there are not so many)")
    print(f"{len(todo)} boxes to check (y = correct, n = wrong, s = skip, q = save + quit)")
    done = 0
    for r in todo:
        p = os.path.join(RELEASE, "door_watch_frames", r["folder"], "raw", f"{int(r['frame']):05d}.jpg")
        img = cv2.imread(p)
        if img is None:
            r["correct"] = "s"; continue
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 5)
        cv2.putText(img, f"{r['detector']}: is this a '{r['label']}'?  ({r['score']})   y / n / s / q",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("det_test review", img)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("y"), ord("n"), ord("s"), ord("q")):
                break
        if k == ord("q"):
            break
        r["correct"] = chr(k)
        done += 1
    cv2.destroyAllWindows()
    write_rows(rows)
    left = sum(1 for r in rows if r["correct"] == "")
    print(f"checked {done} boxes now, {left} left. saved {CSV}")
    if left == 0:
        result()


def pick_pictures(rows, n):
    """n RANDOM PICTURES (fixed seed = always the same ones) -> every box in them"""
    import random
    pics = sorted({(r["folder"], r["frame"]) for r in rows if r["box"] != "-1"})
    random.Random(11).shuffle(pics)
    keep = set(pics[:n])
    return [r for r in rows if r["box"] != "-1" and (r["folder"], r["frame"]) in keep]


def review_fast(sample=200, pictures=0):
    """FAST check: ONE window per PICTURE with all its sampled boxes numbered 1..9 (all GREEN = correct).
    Press the NUMBER of a wrong box -> it turns RED (press again = green). ENTER or SPACE = picture done.
    s = skip the picture, q = save + quit. Most pictures need only ONE key (ENTER)."""
    import cv2
    rows = read_rows()
    chosen = pick_pictures(rows, pictures) if pictures else pick_sample(rows, sample)
    pool = [r for r in chosen if r["correct"] == ""]
    if pictures:
        print(f"{pictures} RANDOM PICTURES (of {len({(r['folder'], r['frame']) for r in rows})}) - every box in them")
    pics = {}
    for r in pool:
        pics.setdefault((r["folder"], r["frame"]), []).append(r)
    print(f"{len(pool)} boxes in {len(pics)} pictures.  NUMBER = that box is WRONG (red), ENTER = picture done, "
          f"s = skip picture, q = save + quit")
    done = 0
    for (folder, frame), boxes in pics.items():
        p = os.path.join(RELEASE, "door_watch_frames", folder, "raw", f"{int(frame):05d}.jpg")
        base = cv2.imread(p)
        if base is None:
            for r in boxes: r["correct"] = "s"
            continue
        groups = [boxes[i:i + 9] for i in range(0, len(boxes), 9)]   # at most 9 numbers per window
        quit_now = False
        for g in groups:
            wrong = set()
            while True:
                img = base.copy()
                for i, r in enumerate(g, 1):
                    col = (0, 0, 255) if i in wrong else (0, 220, 0)
                    x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
                    tag = f"{i}: {r['label']} ({'v8' if r['detector'] == 'YOLOv8' else 'E'})"
                    cv2.rectangle(img, (x1, max(0, y1)), (x1 + 11 * len(tag), max(0, y1) + 24), col, -1)
                    cv2.putText(img, tag, (x1 + 3, max(0, y1) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(img, "number = WRONG box (red)   ENTER = done   s = skip   q = quit", (10, img.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("det_test FAST review", img)
                k = cv2.waitKey(0) & 0xFF
                if ord("1") <= k <= ord(str(len(g))):
                    wrong ^= {k - ord("0")}
                elif k in (13, 10, 32):
                    for i, r in enumerate(g, 1):
                        r["correct"] = "n" if i in wrong else "y"
                    done += len(g); break
                elif k == ord("s"):
                    for r in g: r["correct"] = "s"
                    break
                elif k == ord("q"):
                    quit_now = True; break
            if quit_now:
                break
        if quit_now:
            break
    cv2.destroyAllWindows()
    write_rows(rows)
    left = sum(1 for r in (pick_pictures(rows, pictures) if pictures else pick_sample(rows, sample))
               if r["correct"] == "")
    print(f"checked {done} boxes now, {left} left in the sample. saved {CSV}")
    if left == 0:
        result()


def result():
    rows = read_rows()
    print("\n=== ATP Test 2: detection precision ===")
    tot_tp = tot_fp = 0
    for det in ("YOLOv8", "YOLOE"):
        rr = [r for r in rows if r["detector"] == det and r["correct"] in ("y", "n")]
        times = {}
        for r in rows:
            if r["detector"] == det:
                times[(r["folder"], r["frame"])] = float(r["ms"])
        tp = sum(r["correct"] == "y" for r in rr)
        fp = sum(r["correct"] == "n" for r in rr)
        tot_tp += tp; tot_fp += fp
        prec = 100.0 * tp / max(tp + fp, 1)
        tm = sum(times.values()) / max(len(times), 1)
        print(f"\n{det}: {tp + fp} boxes checked, TP {tp}, FP {fp} -> precision {prec:.1f}%  "
              f"{'PASS' if prec >= GOAL and tp + fp >= 200 else 'FAIL' if tp + fp >= 200 else '(need >= 200 boxes)'}"
              f"   | time per picture {tm:.0f} ms")
        by = {}
        for r in rr:
            by.setdefault(r["label"], [0, 0])[0 if r["correct"] == "y" else 1] += 1
        for lab, (a, b) in sorted(by.items(), key=lambda x: -(x[1][0] + x[1][1])):
            print(f"    {lab:14s} {a + b:4d} boxes   precision {100.0 * a / (a + b):5.1f}%")
    prec = 100.0 * tot_tp / max(tot_tp + tot_fp, 1)
    print(f"\nBOTH (all boxes of the two, not merged): {tot_tp + tot_fp} boxes, precision {prec:.1f}%")
    m = [r for r in merged_rows(rows) if r["correct"] in ("y", "n")]
    mtp = sum(r["correct"] == "y" for r in m); mfp = len(m) - mtp
    mprec = 100.0 * mtp / max(len(m), 1)
    print(f"\nMERGED (YOLOv8 + YOLOE, rules in merge_frame): {len(m)} boxes, TP {mtp}, FP {mfp} -> precision "
          f"{mprec:.1f}%  {'PASS' if mprec >= GOAL else 'FAIL'}   (goal >= {GOAL:.0f}%)")
    print(f"   removed {tot_fp - mfp} of {tot_fp} wrong boxes; an object found by BOTH counts once")


# ---------------- MERGE: YOLOv8 + YOLOE together (no extra checking needed) ----------------
# Both detectors look at the SAME picture. A merged box is one of the original boxes, so it keeps the
# answer (y / n) the person already gave it. Rules:
#   1. the same object found by BOTH (same name, boxes overlap IoU >= 0.5)  -> keep (confirmed twice)
#   2. a name only ONE detector knows (YOLOE: door, wardrobe, window ...; YOLOv8: toilet, sink ...)
#      -> keep if its own score is good
#   3. a name BOTH know, but only ONE found it -> keep only with a HIGH score (the other one should have seen it)
#   4. the same place, DIFFERENT names -> keep the box with the higher score (if it passes its limit)
COCO_TO_WORD = {"bed": "bed", "chair": "chair", "couch": "sofa", "dining table": "table", "tv": "television",
                "laptop": "laptop", "backpack": "backpack", "bottle": "bottle", "potted plant": "plant",
                "person": "person", "teddy bear": "toy"}
SHARED = set(COCO_TO_WORD.values())
V8_ALONE, E_ALONE = 0.50, 0.25        # rule 2: one detector alone, a name the other does not know
V8_ONLY_ONE, E_ONLY_ONE = 0.65, 0.45  # rule 3: a shared name, but the other detector did not find it
IOU_SAME = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_frame(v8, ye):
    """v8, ye: lists of rows (one picture). Returns the merged list of rows (each is an original row)."""
    def box(r): return [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
    def name(r): return COCO_TO_WORD.get(r["label"], r["label"]) if r["detector"] == "YOLOv8" else r["label"]
    out, used_e = [], set()
    for a in v8:
        best, bi = None, 0.0
        for j, b in enumerate(ye):
            o = iou(box(a), box(b))
            if o > bi:
                best, bi = j, o
        sa = float(a["score"])
        if best is not None and bi >= IOU_SAME:
            b = ye[best]; sb = float(b["score"])
            used_e.add(best)
            if name(a) == name(b):
                out.append(a if sa >= sb else b)                         # rule 1: found by both
            else:                                                       # rule 4: different names
                cand = [r for r, sc, lim in ((a, sa, V8_ALONE), (b, sb, E_ALONE)) if sc >= lim]
                if cand:
                    out.append(max(cand, key=lambda r: float(r["score"])))
            continue
        if name(a) in SHARED:
            if sa >= V8_ONLY_ONE: out.append(a)                          # rule 3
        elif sa >= V8_ALONE:
            out.append(a)                                               # rule 2
    for j, b in enumerate(ye):
        if j in used_e:
            continue
        sb = float(b["score"])
        if name(b) in SHARED:
            if sb >= E_ONLY_ONE: out.append(b)                           # rule 3
        elif sb >= E_ALONE:
            out.append(b)                                               # rule 2
    return out


def merged_rows(rows):
    pics = {}
    for r in rows:
        if r["box"] != "-1":
            pics.setdefault((r["folder"], r["frame"]), {"YOLOv8": [], "YOLOE": []})[r["detector"]].append(r)
    out = []
    for k, d in pics.items():
        out += merge_frame(d["YOLOv8"], d["YOLOE"])
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 10)
    elif len(sys.argv) >= 3 and sys.argv[1] == "flight":
        flight(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "pics":
        review_fast(pictures=int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    elif len(sys.argv) >= 2 and sys.argv[1] == "fast":
        review_fast(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    elif len(sys.argv) >= 2 and sys.argv[1] == "review":
        review(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif len(sys.argv) >= 2 and sys.argv[1] == "result":
        result()
    else:
        print("use:  python det_test.py run <folder> <first> <last> [every]\n      python det_test.py flight <folder>\n      python det_test.py review [200]\n      python det_test.py fast [200]\n      python det_test.py pics [60]\n      python det_test.py result")
