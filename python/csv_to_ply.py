# ============================================================
# csv_to_ply.py
# Converts the ORB-SLAM3 CSV output into PLY clouds for CloudCompare.
# (No camera axes - just trajectory and objects.)
#
#   realtime_trajectory.csv   -> realtime_trajectory.ply   (camera path, white dots)
#   DetectedObjects_SLAM.csv  -> realtime_objects.ply       (objects, colored dots)
#
# The map points (realtime_map_points.ply) are written by the C++ program.
#
# Pure Python (csv) - no pip install needed.
# The C++ program runs this automatically at the end, or run it yourself:
#   python csv_to_ply.py
# It reads/writes the files in the current folder (the Release folder).
# ============================================================
import csv


# ---------- trajectory -> realtime_trajectory.ply (white dots) ----------
def make_trajectory():
    pts = []
    try:
        with open("realtime_trajectory.csv") as f:
            for row in csv.DictReader(f):
                try:
                    x = float(row["x"]); y = float(row["y"]); z = float(row["z"])
                except (ValueError, KeyError):
                    continue
                pts.append((x, y, z))
    except FileNotFoundError:
        print("realtime_trajectory.csv not found"); return

    with open("realtime_trajectory.ply", "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x} {y} {z}\n")
    print(f"Saved realtime_trajectory.ply ({len(pts)} points)")


# ---------- objects -> realtime_objects.ply (colored dots) ----------
def color_for(name):
    h = 0
    for ch in name:
        h = h * 131 + ord(ch)
    return (128 + (h & 127), 128 + ((h >> 8) & 127), 128 + ((h >> 16) & 127))


def make_objects():
    pts = []
    try:
        with open("DetectedObjects_SLAM.csv") as f:
            for row in csv.DictReader(f):
                try:
                    x = float(row["object_x"]); y = float(row["object_y"]); z = float(row["object_z"])
                except (ValueError, KeyError):
                    continue
                c = color_for(row.get("object", "object"))
                pts.append((x, y, z, c[0], c[1], c[2]))
    except FileNotFoundError:
        print("DetectedObjects_SLAM.csv not found"); return

    if not pts:
        print("no located objects - skipping realtime_objects.ply"); return

    with open("realtime_objects.ply", "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p in pts:
            f.write(f"{p[0]} {p[1]} {p[2]} {p[3]} {p[4]} {p[5]}\n")
    print(f"Saved realtime_objects.ply ({len(pts)} points)")


if __name__ == "__main__":
    make_trajectory()
    make_objects()