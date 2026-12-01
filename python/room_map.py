# ============================================================
# room_map.py  —  turn an ORB-SLAM3 map snapshot into a LEVEL, (approximately)
# METRIC top-down map of the room.
#
# Input : map_snapshot.txt written by mono_realtime_localization.exe
#         (keyframe poses + map points + WHICH keyframes saw each point).
# Output: a FloorFrame  (x = right, y = forward, h = up, in metres)
#         and an occupancy Grid (wall / free / unknown cells).
#
# Why the "which keyframes saw it" part matters: a ray from a keyframe camera
# to a point it observed proves the space along that ray is EMPTY. That is the
# only way to tell an OPEN doorway (rays pass through it to points beyond)
# from a plain wall or a closed door (no points, but also no rays through).
#
# Snapshot format (one record per line, comma separated):
#   # MAPSNAP 1
#   M,seq,unix_time,map_id,n_kf,n_pts
#   K,kf_id,cx,cy,cz,r00,r01,r02,r10,r11,r12,r20,r21,r22     (Rwc row-major)
#   P,pt_id,x,y,z,n_obs,kfA;kfB;kfC...                       (observing keyframes)
# ============================================================
import math
from dataclasses import dataclass, field
import numpy as np


# ------------------------------------------------------------------ loading
@dataclass
class Snapshot:
    seq: int
    stamp: float
    map_id: int
    kf_ids: np.ndarray      # (K,)
    kf_C: np.ndarray        # (K,3) camera centres, SLAM world
    kf_R: np.ndarray        # (K,3,3) Rwc (columns = camera right, down, forward)
    pt_ids: np.ndarray      # (N,)
    pt_X: np.ndarray        # (N,3)
    pt_nobs: np.ndarray     # (N,)
    ray_kf: np.ndarray      # (M,) index into kf arrays
    ray_pt: np.ndarray      # (M,) index into pt arrays


def load_snapshot(path):
    meta = (0, 0.0, -1)
    kf_ids, kf_C, kf_R = [], [], []
    pt_ids, pt_X, pt_nobs, obs = [], [], [], []
    with open(path) as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            p = line.rstrip("\r\n").split(",")
            tag = p[0]
            try:
                if tag == "K" and len(p) >= 14:
                    kf_ids.append(int(p[1]))
                    kf_C.append([float(v) for v in p[2:5]])
                    kf_R.append([float(v) for v in p[5:14]])
                elif tag == "P" and len(p) >= 6:
                    pt_ids.append(int(p[1]))
                    pt_X.append([float(v) for v in p[2:5]])
                    pt_nobs.append(int(p[5]))
                    obs.append(p[6] if len(p) > 6 else "")
                elif tag == "M" and len(p) >= 4:
                    meta = (int(p[1]), float(p[2]), int(p[3]))
            except ValueError:
                continue            # skip a damaged line rather than fail

    if len(kf_ids) < 3 or len(pt_ids) < 50:
        raise ValueError(f"snapshot too small: {len(kf_ids)} keyframes, {len(pt_ids)} points")

    index = {k: i for i, k in enumerate(kf_ids)}
    rk, rp = [], []
    for j, s in enumerate(obs):
        if not s:
            continue
        for tok in s.split(";"):
            if tok:
                i = index.get(int(tok))
                if i is not None:
                    rk.append(i); rp.append(j)

    return Snapshot(meta[0], meta[1], meta[2],
                    np.array(kf_ids), np.array(kf_C, float),
                    np.array(kf_R, float).reshape(-1, 3, 3),
                    np.array(pt_ids), np.array(pt_X, float), np.array(pt_nobs),
                    np.array(rk, int), np.array(rp, int))


# ------------------------------------------------------------------ floor frame
@dataclass
class FloorFrame:
    origin: np.ndarray      # SLAM-world point that becomes (0,0,0)
    e1: np.ndarray          # unit, horizontal, "right"
    e2: np.ndarray          # unit, horizontal, "forward" (first keyframe's heading)
    up: np.ndarray          # unit, vertical
    scale: float            # metres per SLAM unit
    scale_source: str
    cam_h: float            # median flight height in this frame (m, relative to origin plane)
    floor_h: float | None   # floor height in this frame (m) or None if not found
    info: dict = field(default_factory=dict)

    def _B(self):
        return np.stack([self.e1, self.e2, self.up], 1)       # columns

    def to_floor(self, X):
        """SLAM world (...,3) -> floor frame metres (x, y, h)."""
        return (np.asarray(X) - self.origin) @ self._B() * self.scale

    def to_world(self, F):
        """floor frame metres (...,3) -> SLAM world."""
        return self.origin + (np.asarray(F) / self.scale) @ self._B().T

    def dir_to_world(self, v):
        w = np.asarray(v) @ self._B().T
        return w / np.linalg.norm(w)


def estimate_up(kf_R):
    """Vertical direction in SLAM world coordinates.

    The Neo's camera may be pitched (and the first frame is not level), but its
    RIGHT axis stays horizontal (gimbal/EIS keeps roll ~0). So 'up' is the
    direction perpendicular to all the right-axes — the smallest eigenvector of
    sum(r r^T). Needs some yaw variety; falls back to -mean(down axis)."""
    right, down = kf_R[:, :, 0], kf_R[:, :, 1]
    M = right.T @ right / len(right)
    w, V = np.linalg.eigh(M)                       # ascending eigenvalues
    spread = float(w[1] / max(w[2], 1e-12))       # ~0 when all headings equal
    if len(right) >= 5 and spread > 0.03:
        u, method = V[:, 0].copy(), "perpendicular-to-camera-right-axes"
    else:
        u, method = -down.mean(0), "mean-camera-down (too little yaw variety)"
    u /= np.linalg.norm(u)
    if u @ (-down.mean(0)) < 0:
        u = -u
    return u, method, spread


def _detect_floor(dh, d0):
    """Find the floor as the LOWEST dense layer of points below the camera.
    dh = point height minus camera height (SLAM units, up positive).
    Returns (floor offset below camera (negative) or None, support fraction)."""
    below = dh[dh < -0.12 * d0]
    if len(below) < 30:
        return None, 0.0
    bw = 0.025 * d0
    lo = max(below.min(), -3.0 * d0)
    bins = np.arange(lo, -0.12 * d0 + bw, bw)
    if len(bins) < 4:
        return None, 0.0
    hist, _ = np.histogram(below, bins)
    sm = np.convolve(hist, [1, 2, 1], "same") / 4.0
    mx = sm.max()
    for i in range(len(sm)):                         # lowest layer first
        if sm[i] >= max(12, 0.3 * mx) and sm[i] >= sm[max(i - 1, 0)] and sm[i] >= sm[min(i + 1, len(sm) - 1)]:
            c = 0.5 * (bins[i] + bins[i + 1])
            sel = below[np.abs(below - c) < 1.5 * bw]
            return float(np.median(sel)), float(len(sel) / len(below))
    return None, 0.0


def build_frame(snap, height_m=None, scale=None, assumed_height=1.2, room_radius_guess=2.0, climb=None):
    """Level the map, pick a horizontal basis, and estimate metric scale.

    Scale priority:  --scale  >  floor + --height (HUD altitude)  >
                     floor + assumed height  >  'typical room' guess."""
    u, up_method, yaw_spread = estimate_up(snap.kf_R)
    o = np.median(snap.kf_C, 0)
    f0 = snap.kf_R[0][:, 2]
    e2 = f0 - (f0 @ u) * u
    if np.linalg.norm(e2) < 1e-6:                  # camera looking straight down: use right axis
        r0 = snap.kf_R[0][:, 0]
        e2 = np.cross(u, r0)
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, u)

    B = np.stack([e1, e2, u], 1)
    kf_raw = (snap.kf_C - o) @ B
    pt_raw = (snap.pt_X - o) @ B
    cam_raw = float(np.median(kf_raw[:, 2]))
    r = np.hypot(pt_raw[:, 0], pt_raw[:, 1])
    d0 = float(np.median(r[r > 0])) if np.any(r > 0) else 1.0

    floor_rel, floor_support = _detect_floor(pt_raw[:, 2] - cam_raw, d0)
    if floor_rel is not None and not (0.08 * d0 < -floor_rel < 2.0 * d0):
        floor_rel = None                           # implausible camera height -> distrust

    # CLIMB RULER (best): the drone's own climb, measured by DJI (height before/after, typed
    # by the pilot) and by SLAM (camera position before/after) = metres per SLAM unit.
    # The floor ruler below took table/desk tops for the floor in real flights (a 0.77 m
    # door measured 2.2 m), because the forward camera hardly sees the floor.
    climb_units = None
    if climb is not None and scale is None:
        try:
            dv = abs(float((np.asarray(climb["p1"], float) - np.asarray(climb["p0"], float)) @ u))
            if dv > 1e-9 and climb["climb_m"] > 0.05:
                climb_units = dv
        except (KeyError, TypeError, ValueError):
            climb_units = None
    floor_found_rel = floor_rel                    # what the floor detector found (kept for the report)

    if scale is not None:
        s, src = float(scale), "given --scale"
    elif climb_units is not None:
        s = float(climb["climb_m"]) / climb_units
        src = f"CLIMB RULER (DJI climb {climb['climb_m']:.2f} m)"
        if height_m:
            floor_rel = -height_m / s              # the real floor: flight height below the camera
    elif floor_rel is not None and height_m:
        s, src = height_m / -floor_rel, f"floor plane + HUD height {height_m:.2f} m"
    elif floor_rel is not None:
        s, src = assumed_height / -floor_rel, f"floor plane + ASSUMED height {assumed_height:.2f} m (pass --height)"
    else:
        s, src = room_radius_guess / d0, "NO FLOOR FOUND: guessed from room size (widths unreliable)"

    floor_h = None if floor_rel is None else (cam_raw + floor_rel) * s
    pitch = np.degrees(np.arcsin(np.clip(snap.kf_R[:, :, 2] @ u, -1, 1)))
    floor_detector_m = None if floor_found_rel is None else -floor_found_rel * s
    info = dict(up_method=up_method, yaw_spread=yaw_spread, floor_support=floor_support,
                floor_detector_below_cam_m=floor_detector_m,
                camera_pitch_deg=float(np.median(pitch)),
                flight_height_above_floor=None if floor_h is None else cam_raw * s - floor_h)
    return FloorFrame(o, e1, e2, u, s, src, cam_raw * s, floor_h, info)


def heading_coverage(snap, frame, bins=36):
    """Fraction of 10-degree heading bins the keyframes looked toward."""
    fwd = snap.kf_R[:, :, 2]
    a = np.degrees(np.arctan2(fwd @ frame.e1, fwd @ frame.e2)) % 360.0
    hist = np.bincount((a // (360.0 / bins)).astype(int) % bins, minlength=bins)
    return float(np.mean(hist > 0)), a


# ------------------------------------------------------------------ occupancy grid
@dataclass
class Grid:
    res: float
    x0: float
    y0: float
    nx: int
    ny: int
    hits: np.ndarray     # (ny,nx) points landing in the cell
    misses: np.ndarray   # (ny,nx) rays passing through the cell

    def occupied(self):
        return (self.hits >= 2) & (self.misses <= 3 * self.hits)

    def free(self):
        return (self.misses >= 2) & ~self.occupied()

    def extent(self):
        return [self.x0, self.x0 + self.nx * self.res, self.y0, self.y0 + self.ny * self.res]


def build_grid(kf_xy, pt_xy, ray_kf, ray_pt, use_pt, res=0.05, max_radius=12.0, chunk=20000):
    """2-D occupancy from in-band points (hits) and keyframe->point rays (misses)."""
    centre = np.median(kf_xy, 0)
    P = pt_xy[use_pt]
    rr = np.hypot(*(P - centre).T)
    lim = min(max_radius, float(np.percentile(rr, 99)) * 1.2 + 0.5) if len(rr) else 5.0
    x0, y0 = centre - lim
    n = int(math.ceil(2 * lim / res)) + 1
    hits = np.zeros(n * n, np.int32)
    misses = np.zeros(n * n, np.int32)

    def cell(xy):
        ix = np.floor((xy[:, 0] - x0) / res).astype(int)
        iy = np.floor((xy[:, 1] - y0) / res).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        return iy * n + ix, ok

    c, ok = cell(P)
    np.add.at(hits, c[ok], 1)

    sel = use_pt[ray_pt]
    A_all, B_all = kf_xy[ray_kf[sel]], pt_xy[ray_pt[sel]]
    for k in range(0, len(A_all), chunk):
        A, B = A_all[k:k + chunk], B_all[k:k + chunk]
        L = np.hypot(*(B - A).T)
        m = L > 2 * res
        A, B, L = A[m], B[m], L[m]
        ns = np.ceil(L / (0.5 * res)).astype(int)
        tmax = (L - res) / L                             # stop one cell short of the point
        rid = np.repeat(np.arange(len(A)), ns)
        start = np.repeat(np.cumsum(ns) - ns, ns)
        t = (np.arange(ns.sum()) - start) / np.repeat(ns, ns) * tmax[rid]
        S = A[rid] + t[:, None] * (B[rid] - A[rid])
        c, ok = cell(S)
        np.add.at(misses, c[ok], 1)

    return Grid(res, float(x0), float(y0), n, n, hits.reshape(n, n), misses.reshape(n, n))
