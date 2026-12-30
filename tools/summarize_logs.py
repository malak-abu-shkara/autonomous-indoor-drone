# summarize_logs.py - a summary of the line_corners_log_*.csv flight logs.
#   python tools\summarize_logs.py <folder with logs>   (e.g. ORB_SLAM3\build_vs2022\Release)
import csv, glob, os, sys

folder = sys.argv[1] if len(sys.argv) > 1 else "."
print(f"{'file':45} {'tracking':>9} {'lost':>5} {'min':>5} {'avg':>5} {'crossings tracked':>18}")
for f in sorted(glob.glob(os.path.join(folder, "line_corners_log_*.csv"))):
    rows = list(csv.DictReader(open(f)))
    start = next((i for i, r in enumerate(rows) if r["tracking"] == "1"), None)
    if start is None:
        print(f"{os.path.basename(f):45} never started"); continue
    after = rows[start:]
    trk = [r for r in after if r["tracking"] == "1"]
    lost = sum(1 for a, b in zip(after, after[1:]) if a["tracking"] == "1" and b["tracking"] == "0")
    pts = [int(r["tracked_points"]) for r in trk]
    lc = sum(int(r["line_corners_tracked"]) + int(r.get("outside_tracked") or 0) for r in trk)
    print(f"{os.path.basename(f):45} {100 * len(trk) / len(after):8.1f}% {lost:5d} {min(pts):5d} "
          f"{sum(pts) / len(pts):5.0f} {lc:18d}")
