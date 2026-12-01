# ============================================================
# opening_detector.py  —  STEP 2: find REAL OPEN doorways in the SLAM room map.
# (Run by find_doorway.py. Can also be run alone on a saved map:)
#   python opening_detector.py map_snapshot_final.txt --height 1.0
#
# --height = the altitude shown in DJI Fly during the scan (fixes the scale).
#
# MAP HEALTH FIRST (a bad map gives fake doorways):
#   MAP CORRUPTED  > 15% of points sit on the camera (SLAM tracked something static)
#   SCALE DRIFT    the map shrank/grew: the flight path collapses (broken maps x25+, good below x4)
#
# MAIN METHOD — "exit rays" (no walls needed; real rooms are cluttered):
#   1. In every direction from the room centre, the room ends at the nearest
#      surfaces at wall height.
#   2. A camera->point ray that ends well BEYOND that end has 'left the room'.
#      Many such rays crossing the room's edge at the same place = an opening.
#   3. Door or window?  A door is open down to the floor: rays pass through it
#      LOW, and what is seen beyond is not mostly high up. A window has a
#      sill/wall below: rays pass only high, mostly high things are seen.
#   4. It must lead to real space (median >= 2 m beyond: not furniture/alcove),
#      be 0.55-3 m wide, and sit IN the wall beside it (not the next room's
#      far wall seen through the door).
#
# Status per opening:
#   CONFIRMED_OPEN        a doorway: deep space behind, open to the floor
#   WEAK_EVIDENCE         something, but not convincing -> look again (VERIFY)
#   NARROW                too narrow to fly through
#   WINDOW_LIKE           rays pass only high / mostly high things beyond
#   NO_SEE_THROUGH        not an opening
# Known limit: a large mirror can look like a doorway (it shows a 'room behind').
#
# Outputs: <out>.json (for find_doorway.py), <out>.png (top-down picture)
# Tested: real room (door found, window + mirror rejected) and 90 simulated
# scans incl. noise, closed doors, windows, cabinets: 0 false doorways.
# ============================================================
import argparse, json, math, os, sys, time
import numpy as np
import room_map as rm

CFG = dict(
    band_below=0.45,        # slice = [flight height - this, ...]
    band_above=0.35,        #         [..., flight height + this]  (capped below door top)
    door_top=1.95,          # doorways are at least this tall (m above floor)
    line_tol=0.08,          # point-to-wall distance for a wall inlier (m)
    line_min_inliers=25,
    line_min_len=0.8,       # shortest wall line considered (m)
    max_lines=16,
    ransac_tries=2500,
    pair_radius=1.5,        # RANSAC samples point pairs closer than this (m)
    kf_side_frac=0.95,      # this fraction of keyframes must be on the room side
    min_gap=0.45,           # gaps narrower than this along a wall are ignored (m)
    max_gap=5.0,
    jamb_radius=0.30,       # look this far past each gap end for jamb points
    jamb_min_pts=3,
    corner_reach=1.2,       # extend a wall line to a perpendicular wall this far away
    depth_min=0.6,          # a see-through point must be this far beyond the wall (m)
    min_pts=12,             # distinct see-through points needed
    min_kf=3,               # distinct keyframes needed
    min_view_spread_deg=8.0,  # viewing-angle variety of those keyframes
    min_open_width=0.55,    # minimum see-through width to call it passable (m)
    low_cross_max=0.75,     # a crossing below this height (above floor) counts as "low"
    low_cross_min=3,        # low crossings needed for floor continuity ...
    low_cross_frac=0.05,    # ... and at least this fraction of the see-through points
    sill_ratio_max=0.35,    # points under the gap vs. beside it above this -> wall under it (window)
    bin=0.10,               # wall is evaluated in bins of this length (m)
    leak_max=0.25,          # at most this fraction of a wall's point-bins may be see-through
    plane_block_min=8,      # surface points inside the gap that indicate it is closed
    plane_block_ratio=0.3,
    require_floor_check=True,
    seed=7,
)

STATUS_ORDER = ["CONFIRMED_OPEN", "OPEN_UNVERIFIED_FLOOR", "WEAK_EVIDENCE", "NARROW",
                "WINDOW_LIKE", "BLOCKED", "NO_SEE_THROUGH"]


# ------------------------------------------------------------------ wall lines
class Line:
    def __init__(self, p0, d, idx, s):
        self.p0, self.d, self.idx = p0, d, idx
        self.n = np.array([-d[1], d[0]])
        self.s = np.sort(s)
        self.corners = []           # positions (along d) of corner jambs


def _fit(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    return c, Vt[0] / np.linalg.norm(Vt[0])


def ransac_lines(Q, cfg, rng):
    remaining = np.arange(len(Q))
    lines = []
    tol = cfg["line_tol"]
    for _ in range(cfg["max_lines"] * 2):
        if len(lines) >= cfg["max_lines"] or len(remaining) < cfg["line_min_inliers"]:
            break
        P = Q[remaining]
        best, best_cnt = None, 0
        I = rng.integers(len(P), size=cfg["ransac_tries"])
        J = rng.integers(len(P), size=cfg["ransac_tries"])
        for i, j in zip(I, J):
            v = P[j] - P[i]
            L = math.hypot(v[0], v[1])
            if L < 0.15 or L > cfg["pair_radius"]:
                continue
            nrm = np.array([-v[1], v[0]]) / L
            inl = np.abs((P - P[i]) @ nrm) < tol
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best, best_cnt = inl, cnt
        if best is None or best_cnt < cfg["line_min_inliers"]:
            break
        for _ in range(2):                                  # refit on inliers
            c, d = _fit(P[best])
            nrm = np.array([-d[1], d[0]])
            best = np.abs((P - c) @ nrm) < tol
        idx = remaining[best]
        s = (Q[idx] - c) @ d
        remaining = remaining[~best]
        if s.max() - s.min() < cfg["line_min_len"]:
            continue
        # merge with an existing almost-identical line (same wall, noise layer)
        merged = False
        for Lr in lines:
            if abs(Lr.d @ d) > math.cos(math.radians(5)) and abs((c - Lr.p0) @ Lr.n) < 2.5 * tol:
                Lr.idx = np.concatenate([Lr.idx, idx])
                Lr.p0, Lr.d = _fit(Q[Lr.idx]); Lr.n = np.array([-Lr.d[1], Lr.d[0]])
                Lr.s = np.sort((Q[Lr.idx] - Lr.p0) @ Lr.d)
                merged = True
                break
        if not merged:
            lines.append(Line(c, d, idx, s))
    return lines


def _intersect(a, b):
    """Parameter along a.d where line a meets line b (or None if ~parallel)."""
    den = a.d[0] * b.d[1] - a.d[1] * b.d[0]
    if abs(den) < 1e-6:
        return None
    w = b.p0 - a.p0
    return (w[0] * b.d[1] - w[1] * b.d[0]) / den


# ------------------------------------------------------------------ main detection
def detect(snap, height_m=None, scale=None, cfg=None, climb=None):
    cfg = {**CFG, **(cfg or {})}
    rng = np.random.default_rng(cfg["seed"])
    if climb is not None:
        try:
            p0, p1 = np.asarray(climb["p0"], float), np.asarray(climb["p1"], float)
            near = np.min(np.linalg.norm(snap.kf_C - p1, axis=1))
            # The ruler must belong to THIS map: same map id, and the drone hovered at p1
            # right after the climb, so this map has keyframes there. (Map ids restart at 0
            # every time the SLAM program starts: the id alone is not enough.)
            if int(climb.get("map_id", -99)) != int(snap.map_id) or near > 0.5 * np.linalg.norm(p1 - p0):
                print("  (climb ruler ignored: it belongs to another map/flight)")
                climb = None
        except (KeyError, TypeError, ValueError):
            climb = None
    # CHOOSE THE RULER AUTOMATICALLY (step 11).
    # Normal: the FLOOR ruler (floor plane + the height you typed).
    # But the floor detector sometimes takes a TABLE / BED top as the floor: then every size is
    # 3-5x too big (real small room: walls '12 m' away, the door looked like a '15 m wall').
    # The climb ruler tells where the real floor is. If it says the 'floor' found is more than
    # RULER_SWITCH_M above the real floor, the floor ruler is wrong -> use the climb ruler.
    # (The floor detector can pick something too HIGH, never below the floor. When the climb
    #  ruler disagrees the other way, the climb ruler is the wrong one -> floor ruler kept.)
    # Tested on 10 saved flights: switched only in the 2 small-room flights, all others unchanged.
    # In the last one (door ~35 deg right) the door became CONFIRMED_OPEN at 34 deg (was: the desk).
    RULER_SWITCH_M = 0.25
    fr = rm.build_frame(snap, height_m=height_m, scale=scale, climb=None)
    fr_floor = fr
    if climb is not None and scale is None and height_m:
        fr_c = rm.build_frame(snap, height_m=height_m, climb=climb)
        fd_c = fr_c.info.get("floor_detector_below_cam_m")
        if fr_c.scale_source.startswith("CLIMB RULER") and fd_c is not None:
            if fd_c < height_m - RULER_SWITCH_M:
                fr = fr_c
            else:
                print(f"  (floor ruler kept: the climb ruler agrees with it or is the wrong one)")
    K = fr.to_floor(snap.kf_C)          # (k,3) metres
    Pf = fr.to_floor(snap.pt_X)         # (n,3)
    kxy, kh = K[:, :2], K[:, 2]
    pxy, ph = Pf[:, :2], Pf[:, 2]
    floor = fr.floor_h
    cam = fr.cam_h
    warnings = []
    fd_m = fr.info.get("floor_detector_below_cam_m")
    if fr.scale_source.startswith("CLIMB RULER") and height_m and fd_m is not None and fd_m < height_m - 0.25:
        warnings.append(f"(info) the floor detector picked a surface {height_m - fd_m:.2f} m above the real floor "
                        "(a table/bed top): the CLIMB ruler is used instead")

    # ---- flight-height slice
    lo, hi = cam - cfg["band_below"], cam + cfg["band_above"]
    if floor is not None:
        lo = max(lo, floor + 0.30)
        hi = min(hi, floor + cfg["door_top"] - 0.05)
        if cam - floor > cfg["door_top"] - 0.2:
            warnings.append("flying higher than a door top: fly lower (~1.0-1.4 m) for the scan")
    if hi < lo + 0.2:
        hi = lo + 0.2
    band = (ph >= lo) & (ph <= hi)
    open_lo = (floor + 0.05) if floor is not None else -1e9
    open_hi = (floor + cfg["door_top"]) if floor is not None else cam + 0.6
    centre = np.median(kxy, 0)

    # ---- map health: points "stuck to the camera" = phone UI overlay tracked as features.
    # No real surface can be within 15 cm of the drone's camera in flight.
    dmin = np.full(len(Pf), np.inf)
    for k0 in range(0, len(K), 50):
        d = np.linalg.norm(Pf[:, None, :] - K[None, k0:k0 + 50, :], axis=2)
        dmin = np.minimum(dmin, d.min(1))
    # measured with the FLOOR ruler as before (same check as in all earlier flights): with the
    # climb ruler the sizes are smaller and good small-room maps looked 'corrupted' (18%).
    glued = float(np.mean(dmin * (fr_floor.scale / fr.scale) < 0.15))

    # ---- map health 2: SCALE DRIFT. Circling in one room, the typical distance from
    # the camera to what it sees stays roughly the same. If SLAM's scale drifts, that
    # distance (in SLAM units) shrinks or grows over the flight. Compare quarters.
    drift = 1.0
    try:
        order = np.argsort(snap.kf_ids)
        dep = np.full(len(snap.kf_ids), np.nan)
        for i in order:
            sel = snap.ray_pt[snap.ray_kf == i]
            if len(sel) >= 10:
                pc = (snap.pt_X[sel] - snap.kf_C[i]) @ snap.kf_R[i]
                z = pc[:, 2][pc[:, 2] > 0]
                if len(z) >= 10:
                    dep[i] = np.median(z)
        q = [np.nanmedian(dep[part]) for part in np.array_split(order, 4)]
        q = [v for v in q if np.isfinite(v) and v > 0]
        if len(q) >= 3:
            drift = float(max(q) / min(q))
    except Exception:
        pass
    # The view-distance measure above is fooled by WHERE the camera looks (through an open
    # door = far, at a nearby obstacle = close). The reliable sign of a shrinking map is
    # the FLIGHT PATH collapsing: compare the size of each quarter of the keyframe path.
    # Real maps: broken x25..x300, good x1.0..x1.6, a good flight with a slow end x3.6.
    o_ = np.argsort(snap.kf_ids); Cq = snap.kf_C[o_]
    qs = [float(np.sqrt(np.sum(np.var(Cq[p], axis=0)))) for p in np.array_split(np.arange(len(Cq)), 4) if len(p) >= 3]
    path_shrink = max(qs) / max(min(qs), 1e-12) if len(qs) >= 3 else 1.0
    # Real maps: good x1.6-3.6 (path) / x2.0-4.6 (view distances); broken x25+ / x19+.
    # A real broken map (SLAM stuck from the start) had path x2.6 but view x19: use BOTH.
    distorted = path_shrink > 8.0 or drift > 10.0
    if distorted:
        warnings.append(f"SCALE DRIFT: the map shrank/grew during the flight (flight path x{path_shrink:.0f}, "
                        f"view distances x{drift:.0f}). Walls get smeared; results below are NOT reliable.")
    # Overlay locks put 41-44% of points on the camera; a real close approach to an obstacle
    # gives a few % (7% in a real flight). 15% separates them; locks are also caught by the
    # flight-path check below.
    if glued > 0.15:
        warnings.append(f"MAP CORRUPTED: {glued*100:.0f}% of points sit on the camera itself = SLAM is tracking "
                        "the phone's joysticks/HUD. Learn the UI mask (press U), then re-scan. Results below are NOT valid.")

    cov, _ = rm.heading_coverage(snap, fr)
    incomplete = cov < 0.8
    if incomplete:
        warnings.append(f"SCAN INCOMPLETE: only {cov*100:.0f}% of directions covered (good scans 92-100%). "
                        "A doorway from a partial scan is NOT trusted.")
    if floor is None:
        warnings.append("no floor plane found: scale guessed, window rejection disabled")

    # ---- rays (all points, both heights)
    C2, Ch = kxy[snap.ray_kf], kh[snap.ray_kf]
    P2, Phr = pxy[snap.ray_pt], ph[snap.ray_pt]

    # ---- wall lines on the slice
    band_idx = np.flatnonzero(band)
    lines = ransac_lines(pxy[band_idx], cfg, rng)
    for L in lines:
        L.idx = band_idx[L.idx]                     # back to global point indices

    walls = []
    diag = dict(points_at_flight_height=int(band.sum()), lines_found=len(lines),
                rejected_path_on_both_sides=0, rejected_rays_pass_through=0, side_fracs=[])
    for L in lines:
        sd = (kxy - L.p0) @ L.n
        if np.median(sd) > 0:
            L.n = -L.n; sd = -sd                       # n points OUT of the room
        L.room_side_frac = float(np.mean(sd < -0.05))
        diag["side_fracs"].append(round(L.room_side_frac, 2))
        if L.room_side_frac >= cfg["kf_side_frac"]:
            walls.append(L)
        else:
            diag["rejected_path_on_both_sides"] += 1

    # corners: extend each wall to a roughly perpendicular wall that ends near it
    for L in walls:
        for O in walls:
            if O is L or abs(L.d @ O.d) > math.cos(math.radians(45)):
                continue
            si = _intersect(L, O)
            if si is None:
                continue
            so = O.d @ (L.p0 + si * L.d - O.p0)
            if np.min(np.abs(O.s - so)) > cfg["corner_reach"]:
                continue                              # other wall doesn't reach the corner
            if L.s[0] - cfg["corner_reach"] < si < L.s[0] or L.s[-1] < si < L.s[-1] + cfg["corner_reach"]:
                L.corners.append(si)

    results = []
    for wi, L in enumerate(walls):
        dc = (C2 - L.p0) @ L.n
        dp = (P2 - L.p0) @ L.n
        cross = (dc < 0) & (dp > 0)
        t = np.where(cross, -dc / np.where(cross, dp - dc, 1.0), 0.0)
        X = C2 + t[:, None] * (P2 - C2)
        s_x = (X - L.p0) @ L.d
        h_x = Ch + t * (Phr - Ch)
        in_open_h = cross & (h_x >= open_lo) & (h_x <= open_hi)
        in_band_h = cross & (h_x >= lo) & (h_x <= hi)
        deep = dp >= cfg["depth_min"]

        # ---- evaluate the wall in small BINS along its length:
        #   pts  = wall points in the bin (flight-height slice)
        #   thr  = rays passing THROUGH the bin to something well beyond the wall
        # solid bin = has points AND rays don't pass through it. Stray outlier
        # points therefore can't "close" a doorway, and rays grazing a jamb can't
        # make a real wall look see-through.
        BIN = cfg["bin"]
        lo_s = min([L.s[0]] + L.corners) - BIN
        hi_s = max([L.s[-1]] + L.corners) + BIN
        nb = int(math.ceil((hi_s - lo_s) / BIN))
        b_pts = np.bincount(np.clip(((L.s - lo_s) / BIN).astype(int), 0, nb - 1), minlength=nb)
        thr_m = in_band_h & deep & (s_x > lo_s) & (s_x < hi_s)
        b_thr = np.bincount(((s_x[thr_m] - lo_s) / BIN).astype(int).clip(0, nb - 1), minlength=nb)
        solid = (b_pts >= 2) & (b_thr <= b_pts)
        for c in L.corners:
            solid[int((c - lo_s) / BIN)] = True
        cand = b_pts >= 2
        leak_ratio = float(np.mean(b_thr[cand] > np.maximum(3, b_pts[cand]))) if cand.any() else 1.0
        L.leak_ratio = leak_ratio
        L.solid_s = lo_s + (np.flatnonzero(solid) + 0.5) * BIN
        if leak_ratio > cfg["leak_max"]:
            diag["rejected_rays_pass_through"] += 1
            continue                                  # rays pass through it: not a solid wall

        sidx = np.flatnonzero(solid)
        for i0, i1 in zip(sidx[:-1], sidx[1:]):
            if i1 - i0 < 2:
                continue
            a, b = lo_s + (i0 + 1) * BIN, lo_s + i1 * BIN        # the non-solid run between them
            w = b - a
            if w < cfg["min_gap"] or w > cfg["max_gap"]:
                continue
            near_corner = lambda v: any(abs(v - c) < BIN * 1.5 for c in L.corners)
            ja = near_corner(a) or np.sum((L.s >= a - cfg["jamb_radius"]) & (L.s <= a + BIN)) >= cfg["jamb_min_pts"]
            jb = near_corner(b) or np.sum((L.s >= b - BIN) & (L.s <= b + cfg["jamb_radius"])) >= cfg["jamb_min_pts"]
            if not (ja and jb):
                continue

            in_gap = (s_x > a + 0.03) & (s_x < b - 0.03)
            m_open = in_gap & in_open_h & deep
            m_band = in_gap & in_band_h & deep
            # what is seen through the gap must TYPICALLY be far beyond the wall,
            # not just a few noisy points (e.g. a wall 0.4 m behind two cabinets)
            any_thr = in_gap & in_band_h & (dp > 0.1)
            depth_med = float(np.median(dp[any_thr])) if any_thr.sum() >= 5 else 0.0
            pts = np.unique(snap.ray_pt[m_band])
            kfs = np.unique(snap.ray_kf[m_band])
            n_pts, n_kf = len(pts), len(kfs)

            gc = L.p0 + 0.5 * (a + b) * L.d
            spread = 0.0
            if n_kf >= 2:
                v = kxy[kfs] - gc
                ang = np.degrees(np.arctan2(v @ L.d, -(v @ L.n)))   # all on room side: in (-90,90)
                spread = float(ang.max() - ang.min())

            sx = s_x[m_open]
            if len(sx) >= 3:
                p5, p95 = np.percentile(sx, [5, 95])
                open_w = float(p95 - p5)
                sc = 0.5 * (p5 + p95)
            else:
                open_w, sc = 0.0, 0.5 * (a + b)

            low = 0
            if floor is not None:
                plausible = Phr > floor - 0.2              # a point under the floor is noise
                low = len(np.unique(snap.ray_pt[m_open & plausible & (h_x < floor + cfg["low_cross_max"])]))

            # SILL test: a window has wall UNDER it, a door doesn't. Compare the point
            # density below the slice inside the gap with the wall right beside it.
            sill_ratio = None
            if floor is not None:
                lowband = (ph > floor + 0.15) & (ph < lo)
                onw = np.abs((pxy - L.p0) @ L.n) < cfg["line_tol"]
                sp = (pxy - L.p0) @ L.d
                g0, g1 = sc - 0.5 * max(open_w, 0.3), sc + 0.5 * max(open_w, 0.3)
                in_g = np.sum(lowband & onw & (sp > g0) & (sp < g1)) / (g1 - g0)
                fl = np.sum(lowband & onw & (((sp > a - 0.6) & (sp < a)) | ((sp > b) & (sp < b + 0.6)))) / 1.2
                if fl * 1.2 >= 6:                        # enough texture beside it to judge
                    sill_ratio = float(in_g / fl)

            dpt = (pxy - L.p0) @ L.n
            spt = (pxy - L.p0) @ L.d
            plane = int(np.sum((np.abs(dpt) < cfg["line_tol"]) & (spt > a + 0.05) & (spt < b - 0.05)
                               & (ph > open_lo) & (ph < open_hi)))

            if n_pts < 3:
                status = "NO_SEE_THROUGH"
            elif depth_med < cfg["depth_min"]:
                status = "NO_SEE_THROUGH"                  # only something shallow behind it
            elif n_pts < cfg["min_pts"] or n_kf < cfg["min_kf"] or spread < cfg["min_view_spread_deg"]:
                status = "WEAK_EVIDENCE"
            elif open_w < cfg["min_open_width"]:
                status = "NARROW"
            elif plane >= cfg["plane_block_min"] and plane >= cfg["plane_block_ratio"] * n_pts:
                status = "BLOCKED"
            elif floor is None:
                status = "OPEN_UNVERIFIED_FLOOR"
            elif cfg["require_floor_check"] and (low < max(cfg["low_cross_min"], cfg["low_cross_frac"] * n_pts)
                                                 or (sill_ratio is not None and sill_ratio > cfg["sill_ratio_max"])):
                status = "WINDOW_LIKE"
            else:
                status = "CONFIRMED_OPEN"

            cxy = L.p0 + sc * L.d
            hc = 0.5 * (lo + hi)
            rel = cxy - centre
            score = n_pts * min(1.0, spread / 20.0) * min(1.0, open_w / 0.8)
            results.append(dict(
                status=status, score=round(float(score), 1),
                center_floor=[round(float(cxy[0]), 3), round(float(cxy[1]), 3), round(float(hc), 3)],
                outward_normal_floor=[round(float(L.n[0]), 4), round(float(L.n[1]), 4), 0.0],
                center_slam=[float(v) for v in fr.to_world([cxy[0], cxy[1], hc])],
                outward_normal_slam=[float(v) for v in fr.dir_to_world([L.n[0], L.n[1], 0.0])],
                gap_width_m=round(float(w), 2), open_width_m=round(open_w, 2),
                bearing_from_scan_center_deg=round(float(np.degrees(np.arctan2(rel[0], rel[1]))) % 360, 1),
                distance_from_scan_center_m=round(float(np.hypot(*rel)), 2),
                see_through_points=n_pts, see_through_keyframes=n_kf,
                view_spread_deg=round(spread, 1), depth_beyond_median_m=round(depth_med, 2), low_crossings=low, surface_points_in_gap=plane,
                sill_ratio=None if sill_ratio is None else round(sill_ratio, 2),
                wall_index=wi, wall_leak_ratio=round(leak_ratio, 3),
                _gap=[(L.p0 + a * L.d).tolist(), (L.p0 + b * L.d).tolist()],
                _rays=np.flatnonzero(m_open)[:200].tolist(),
            ))

    # drop gaps that lie BEHIND another wall (e.g. the next room's walls seen through
    # the doorway): the straight line from the scan centre to them hits solid wall.
    def behind_wall(r):
        g = np.array(r["center_floor"][:2])
        for L in walls:
            if L is walls[r["wall_index"]] or not hasattr(L, "solid_s"):
                continue
            d0, d1 = (centre - L.p0) @ L.n, (g - L.p0) @ L.n
            if d0 < 0 < d1 - 0.1:
                t = -d0 / (d1 - d0)
                sx = (centre + t * (g - centre) - L.p0) @ L.d
                if L.s[0] - 0.1 < sx < L.s[-1] + 0.1:     # passes through that wall's span
                    return True
        return False
    results = [r for r in results if not behind_wall(r)]

    # de-duplicate (the same opening seen on two fitted lines)
    results.sort(key=lambda r: (STATUS_ORDER.index(r["status"]), -r["score"]))
    kept = []
    for r in results:
        c = np.array(r["center_floor"][:2])
        if any(np.hypot(*(c - np.array(k["center_floor"][:2]))) < 0.6 for k in kept):
            continue
        kept.append(r)
    for i, r in enumerate(kept):
        r["id"] = i

    summary = dict(
        snapshot_seq=snap.seq, map_id=snap.map_id,
        keyframes=len(snap.kf_ids), points=len(snap.pt_ids), rays=len(snap.ray_kf),
        scale_m_per_unit=fr.scale, scale_source=fr.scale_source,
        flight_height_above_floor_m=fr.info["flight_height_above_floor"],
        camera_pitch_deg=round(fr.info["camera_pitch_deg"], 1),
        up_method=fr.info["up_method"], heading_coverage=round(cov, 2),
        slice_m=[round(lo, 2), round(hi, 2)], walls=len(walls), warnings=warnings,
        points_on_camera_frac=round(glued, 3), scale_drift=round(drift, 2),
        path_shrink=round(path_shrink, 2), map_distorted=bool(distorted), scan_incomplete=bool(incomplete),
        diagnostics=diag,
        frame=dict(origin=fr.origin.tolist(), e1=fr.e1.tolist(), e2=fr.e2.tolist(),
                   up=fr.up.tolist(), scale=fr.scale, floor_h=fr.floor_h, cam_h=fr.cam_h),
    )
    ctx = dict(frame=fr, kxy=kxy, pxy=pxy, ph=ph, band=band, walls=walls, C2=C2, P2=P2,
               centre=centre, snap=snap)
    # MAIN METHOD = wall-free 'exit rays' (real rooms are cluttered; the wall-line method
    # missed the real door and confirmed a window on the first good real map).
    summary["wall_line_openings"] = [f"{o['status']} @ {o['bearing_from_scan_center_deg']} deg" for o in kept]
    exits = detect_exits(snap, fr, K, Pf)
    for i, o in enumerate(exits):
        o["id"] = i
    return summary, exits, ctx


# ------------------------------------------------------------------ wall-free method ("exit rays")
EXIT_CFG = dict(
    sector_deg=5,          # room boundary measured in sectors of this size (from the scan centre)
    spike_m=1.0,           # a direction whose nearest surface is this much beyond its neighbours = seen through
    path_behind_m=0.5,     # the drone's own path this close to the space behind = still this room
    deep_spike_m=2.0,      # wide gap filling only for directions this much deeper than BOTH sides
    beyond_room_m=4.0,     # only a loose sanity limit: a door in a far corner of a small room is
                           #   legitimately farther than the typical wall (1.5 m dropped a real door)
    beside_wall_m=0.8,     # ... nor this much behind the walls right beside it (its frame)
    beyond_min=1.0,        # an 'exit ray' ends at least this far beyond the room boundary (m)
    min_rays_bin=20, min_kf_bin=5,   # a direction counts if this many exit rays / keyframes cross there
    min_rays=60, min_kf=8,           # a whole opening needs at least this much evidence
    min_width=0.55, max_width=3.0,   # traversable, not a whole missing wall
    split_window_m=1.2,    # a gap wider than max_width is ALSO searched for its best door-sized piece
                           #   of this width (real flights: a 0.77 m door merged with the plain, almost
                           #   point-free wall beside it into one 6.6-9.6 m 'gap' and was never checked)
    deep_min=2.0,          # 'continues into another space': median at least this far beyond (m)
    # SHALLOW DOOR: a door into a short corridor has a wall only ~1-1.5 m behind it (real flat:
    # door always WEAK because of deep_min). Allowed as a door candidate when MUCH floor continues
    # through it - but never confirmed from the scan alone: the drone must face it and see it again.
    shallow_deep_min=1.0,      # at least this much space behind it (m)
    shallow_floor_seen=0.30,   # at least this share of what is seen beyond is floor
    narrow_door_min=0.35,      # NARROW DOOR: the measured 'open width' is only the part seen straight
                               #   through, often 60-75% of the real door (real 0.77 m door measured 0.40-0.55).
                               #   A 'narrow' opening this wide WITH the same strong floor evidence as a
                               #   shallow door becomes a door candidate (accepted only after a 2nd look).
    shallow_floor_behind=100,  # at least this many floor points just behind it (real door: 1117;
                               #   window corner 59, furniture gaps 0-49)
    # door vs window = the HEIGHT where rays pass through the opening (above the floor):
    # a door is open down to the floor, a window has a sill/wall below it.
    low_cross_door=0.10,   # door: at least this share of rays pass LOW (< 0.75 m)
                           #   (real door 0.89, simulated doors 0.15-0.19)
    low_cross_window=0.05, # window: fewer than this pass low (real window 0.01, simulated 0.003-0.009)
    near_floor_min=20, near_floor_frac=0.02,   # door: floor seen within 1.5 m BEHIND the opening
                           #   (real doors 256-611, real windows 0-15, simulated windows 0)
    min_spread_door=5.0,   # a CONFIRMED door must be seen through from directions at least this far apart
                           #   (deg). Real doors 8-52 deg; a slit beside an open door leaf (real flight,
                           #   confirmed instead of the doorway next to it) only 2.8 deg, from 22 views.
    floor_seen_door=0.15,  # a CONFIRMED door must show some FLOOR beyond it (share of what is seen there).
                           #   Real doors 0.23-0.90; a bedroom corner with a window+radiator (seen as a
                           #   'door' twice, glass + dark shutter reflects like a mirror) only 0.03-0.05
    high_seen_window=0.6,  # ... or more than this share of what is seen beyond is HIGH (> 1.2 m)
                           #   (doors: real 0.21, simulated 0.22-0.48; windows: real 0.89, simulated 0.69-0.73)
)


_DEBUG = False


def nrm_out(cen, c, wide_fill, loc):
    if wide_fill and "nl" in loc:
        return loc["nl"]
    v = cen - c
    return v / max(np.linalg.norm(v), 1e-9)


def detect_exits(snap, fr, K, P, cfg=None, wide_fill=False, path_xy=None):
    """Find openings WITHOUT fitting walls (real rooms are cluttered: walls hide behind
    furniture). For each direction from the scan centre, the room ends where the nearest
    surfaces at wall height are. Rays from the camera to points well BEYOND that end
    'exit' the room. Many exit rays crossing the boundary in the same place = an opening.
    Door vs window: through a door you see the next room's FLOOR; through a window you
    see only high things (the sill blocks the floor)."""
    cfg = {**EXIT_CFG, **(cfg or {})}
    floor = fr.floor_h
    path_xy = K[:, :2] if path_xy is None else path_xy  # where the drone has flown (whole flight)
    c = np.median(K[:, :2], 0)
    Rk = float(np.percentile(np.hypot(*(K[:, :2] - c).T), 95))
    H = P[:, 2]
    if floor is not None:
        wallpts = (H > floor + 0.3) & (H < floor + 1.9)
    else:
        wallpts = np.abs(H - fr.cam_h) < 0.6
    rel = P[:, :2] - c; r = np.hypot(*rel.T); th = np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) % 360
    SD = cfg["sector_deg"]; NB = int(360 // SD)
    rb = np.full(NB, np.nan)
    for i in range(NB):
        m = wallpts & (r > Rk + 0.2) & (th >= i * SD) & (th < (i + 1) * SD)
        if m.sum() >= 8:
            rb[i] = np.percentile(r[m], 20)          # nearest solid stuff in this direction
    for _ in range(3):                                 # fill small holes from neighbours
        for i in range(NB):
            if np.isnan(rb[i]):
                nb = [v for v in (rb[(i - 1) % NB], rb[(i + 1) % NB]) if not np.isnan(v)]
                if nb:
                    rb[i] = min(nb)
    # Across an opening the nearest surface is the NEXT room's far wall, which would hide
    # the opening itself. The room's end continues from the walls beside it:
    # (1) narrow-looking openings (far away): smaller of this sector and the median of +-20 deg
    W = max(1, int(round(20 / SD)))
    raw = rb.copy()
    med = np.array([np.nanmedian(np.r_[[raw[(i + k) % NB] for k in range(-W, W + 1)]]) for i in range(NB)])
    rb = np.where(np.isfinite(med) & (raw > med + cfg["spike_m"]), med, raw)
    # (2) wide-looking openings (seen close up, the +-20 deg window is mostly doorway too):
    #     a direction ending MUCH farther (>= deep_spike_m, i.e. into another space) than
    #     clearly closer walls on BOTH sides within 60 deg -> connect those walls. The large
    #     margin keeps room corners (only a bit farther than the walls beside them) out.
    maxk = int(60 // SD)
    for i in (range(NB) if wide_fill else []):        # only for the close-up viewpoint judge
        if not np.isfinite(raw[i]) or rb[i] < raw[i]:
            continue
        L = R = None
        for k in range(1, maxk + 1):
            v = raw[(i - k) % NB]
            if np.isfinite(v) and v < raw[i] - cfg["deep_spike_m"]:
                L = (k, v); break
        for k in range(1, maxk + 1):
            v = raw[(i + k) % NB]
            if np.isfinite(v) and v < raw[i] - cfg["deep_spike_m"]:
                R = (k, v); break
        if L and R:
            rb[i] = L[1] + (R[1] - L[1]) * L[0] / (L[0] + R[0])
    sec = lambda deg: (np.asarray(deg) // SD).astype(int) % NB

    C2, Ch = K[snap.ray_kf, :2], K[snap.ray_kf, 2]
    P2, Ph = P[snap.ray_pt, :2], P[snap.ray_pt, 2]
    relp = P2 - c; rp = np.hypot(*relp.T); thp = np.degrees(np.arctan2(relp[:, 0], relp[:, 1])) % 360
    rb_end = rb[sec(thp)]
    beyond = rp - rb_end
    ex_idx = np.flatnonzero(np.isfinite(rb_end) & (beyond > cfg["beyond_min"]))
    t = np.linspace(0, 1, 80)
    cth = np.full(len(ex_idx), np.nan); ch = np.full(len(ex_idx), np.nan); cxy = np.full((len(ex_idx), 2), np.nan)
    for k0 in range(0, len(ex_idx), 8000):             # where does each exit ray cross the boundary?
        j = ex_idx[k0:k0 + 8000]
        X = C2[j][:, None, :] + (P2[j] - C2[j])[:, None, :] * t[None, :, None]
        rr = np.hypot(X[..., 0] - c[0], X[..., 1] - c[1])
        tt = np.degrees(np.arctan2(X[..., 0] - c[0], X[..., 1] - c[1])) % 360
        bnd = rb[sec(tt)]
        out = rr >= np.nan_to_num(bnd, nan=1e9)
        first = np.argmax(out, axis=1); ok = out[np.arange(len(j)), first] & (first > 0)
        a = np.arange(len(j))
        cth[k0:k0 + 8000] = np.where(ok, tt[a, first], np.nan)
        ch[k0:k0 + 8000] = np.where(ok, Ch[j] + t[first] * (Ph[j] - Ch[j]), np.nan)
        cxy[k0:k0 + 8000] = np.where(ok[:, None], X[a, first], np.nan)
    good = np.isfinite(cth)
    ex_idx, cth, ch, cxy = ex_idx[good], cth[good], ch[good], cxy[good]

    # group exit rays by the direction where they leave the room
    nb5 = int(360 // SD); b = sec(cth)
    rays_b = np.bincount(b, minlength=nb5)
    kf_b = np.array([len(np.unique(snap.ray_kf[ex_idx[b == i]])) for i in range(nb5)])
    active = (rays_b >= cfg["min_rays_bin"]) & (kf_b >= cfg["min_kf_bin"])
    groups = []
    if active.any() and not active.all():
        start = int(np.argmin(active))                 # begin at an inactive sector (handles wrap-around)
        cur = []
        for k in range(1, nb5 + 1):
            i = (start + k) % nb5
            if active[i]:
                cur.append(i)
            elif cur:
                groups.append(cur); cur = []
        if cur:
            groups.append(cur)

    # TOO-WIDE GAPS: a door next to a plain wall (few map points) looks like one huge gap.
    # Keep the gap, and ALSO try its best door-sized piece: the window of sectors where the
    # most rays pass LOW (through a door the rays pass low, down to the floor).
    room_rad = float(np.nanmedian(rb))                 # typical distance to this room's walls
    split_parts = set()
    if not wide_fill:
        lowmask = (ch - floor < 0.75) if floor is not None else np.ones(len(b), bool)
        extra = []
        for g in groups:
            rad_g = float(np.nanmedian(rb[g])) if np.isfinite(rb[g]).any() else float("nan")
            if not np.isfinite(rad_g) or rad_g <= 0:
                continue
            if math.radians(len(g) * SD) * rad_g <= cfg["max_width"]:
                continue
            # only gaps that belong to THIS room (the same test as below for every opening):
            # a wide gap far behind the walls is the next room seen through a door - not split
            mg = np.isin(b, g)
            rad_p = float(np.median(np.hypot(*(cxy[mg] - c).T)))
            ra_ = (cth[mg] - g[0] * SD) % 360
            lo_p, hi_p = np.percentile(ra_, [5, 95])
            if math.radians(hi_p - lo_p) * rad_p <= cfg["max_width"]:
                continue                               # measured width is fine: judged as it is
            sl_ = [rb[(g[0] - q) % NB] for q in (1, 2)]; sr_ = [rb[(g[-1] + q) % NB] for q in (1, 2)]
            sd_ = [np.nanmedian(x) for x in (sl_, sr_) if np.isfinite(x).any()]
            side_p = min(sd_) if sd_ else room_rad
            if rad_p > room_rad + cfg["beyond_room_m"] or rad_p > side_p + cfg["beside_wall_m"]:
                continue
            nwin = max(1, int(round(math.degrees(cfg["split_window_m"] / rad_g) / SD)))
            if nwin >= len(g):
                continue
            cnt = np.array([np.sum((b == i) & lowmask) for i in g])
            sums = np.convolve(cnt, np.ones(nwin, int), "valid")
            k = int(np.argmax(sums))
            if sums[k] < cfg["min_rays"]:
                continue
            part = g[k:k + nwin]
            split_parts.add(tuple(part))
            extra.append(part)
        groups = groups + extra

    room_rad = float(np.nanmedian(rb))                 # typical distance to this room's walls
    results = []
    for g in groups:
        is_part = tuple(g) in split_parts
        m = np.isin(b, g)
        j = ex_idx[m]
        n_rays, kfs = int(m.sum()), np.unique(snap.ray_kf[j])
        ang = cth[m]
        a0 = g[0] * SD
        rel_ang = (ang - a0) % 360                     # unwrap within the group
        lo_a, hi_a = np.percentile(rel_ang, [5, 95])
        rad = float(np.median(np.hypot(*(cxy[m] - c).T)))
        width = float(np.radians(hi_a - lo_a) * rad)
        deep = float(np.median(beyond[j]))
        endh = Ph[j] - (floor if floor is not None else 0.0)
        floor_end = float(np.mean(endh < 0.25)) if floor is not None else None
        high_end = float(np.mean(endh > 1.2)) if floor is not None else None
        low_cross = float(np.mean(ch[m] - floor < 0.75)) if floor is not None else None
        near_floor = int(np.sum((endh < 0.25) & (beyond[j] < 1.5))) if floor is not None else None
        cen = np.median(cxy[m], 0)
        if wide_fill:
            # CLOSE-UP VIEWPOINT: the doorway is the LINE between the walls on its two sides.
            # Up close, door frame and the space behind fall in the same directions, so the
            # per-direction room end is a mix (2.88 m vs walls 1.97 m in a test). Use the rays
            # that cross that wall line into the space behind it, measured AT the line.
            li = next(((g[0] - k) % NB for k in range(1, NB // 4) if np.isfinite(raw[(g[0] - k) % NB])
                       and raw[(g[0] - k) % NB] < rb[g[0]] + 0.3), None)
            ri = next(((g[-1] + k) % NB for k in range(1, NB // 4) if np.isfinite(raw[(g[-1] + k) % NB])
                       and raw[(g[-1] + k) % NB] < rb[g[-1]] + 0.3), None)
            if li is None or ri is None:
                continue
            ang = lambda i: math.radians((i + 0.5) * SD)
            pL = c + raw[li] * np.array([math.sin(ang(li)), math.cos(ang(li))])
            pR = c + raw[ri] * np.array([math.sin(ang(ri)), math.cos(ang(ri))])
            dvec = pR - pL; Lw = float(np.linalg.norm(dvec))
            if Lw < 0.3:
                continue
            u = dvec / Lw; nl = np.array([u[1], -u[0]])
            if (c - pL) @ nl > 0:
                nl = -nl                                   # normal points AWAY from the viewpoint
            A, Bp = C2, P2
            da, db = (A - pL) @ nl, (Bp - pL) @ nl
            cross_ok = (da < 0) & (db > 0.3)                # starts on our side, ends behind the line
            tt_ = np.where(cross_ok, -da / np.where(cross_ok, db - da, 1.0), 0.0)
            Xc = A + tt_[:, None] * (Bp - A)
            sl = (Xc - pL) @ u
            inl = cross_ok & (sl > 0.05 * Lw) & (sl < 0.95 * Lw)
            j = np.flatnonzero(inl)
            if len(j) < cfg["min_rays"]:
                continue
            n_rays, kfs = len(j), np.unique(snap.ray_kf[j])
            lo_s, hi_s = np.percentile(sl[j], [5, 95]); width = float(hi_s - lo_s)
            deep = float(np.median(db[j]))
            hcross = Ch[j] + tt_[j] * (Ph[j] - Ch[j])
            endh = Ph[j] - (floor if floor is not None else 0.0)
            floor_end = float(np.mean(endh < 0.25)) if floor is not None else None
            high_end = float(np.mean(endh > 1.2)) if floor is not None else None
            low_cross = float(np.mean(hcross - floor < 0.75)) if floor is not None else None
            near_floor = int(np.sum((endh < 0.25) & (db[j] < 1.5))) if floor is not None else None
            cen = pL + u * (0.5 * (lo_s + hi_s))
            m = np.zeros(len(b), bool)                     # (not used further in this mode)
            rad = side_rb = 0.0
        # An opening sits IN the wall beside it (its frame): compare with the room's end just
        # outside the group on both sides. Far behind them = the next room's far wall seen
        # through a doorway, not an opening of THIS room (flying at it would hit the wall).
        left = [rb[(g[0] - k) % NB] for k in (1, 2)]; right = [rb[(g[-1] + k) % NB] for k in (1, 2)]
        sides = [np.nanmedian(s) for s in (left, right) if np.isfinite(s).any()]
        side_rb = min(sides) if sides else room_rad      # the NEARER side = the real wall frame
        if not wide_fill and not is_part and (rad > room_rad + cfg["beyond_room_m"] or rad > side_rb + cfg["beside_wall_m"]):
            continue
        v = K[kfs, :2] - cen
        nrm = nl if wide_fill else (cen - c) / max(np.linalg.norm(cen - c), 1e-9)
        va = np.degrees(np.arctan2(v @ np.array([nrm[1], -nrm[0]]), -(v @ nrm)))
        spread = float(np.percentile(va, 95) - np.percentile(va, 5)) if len(va) > 2 else 0.0

        shallow = False
        narrow_door = False
        if n_rays < cfg["min_rays"] or len(kfs) < cfg["min_kf"]:
            status = "WEAK_EVIDENCE"
        elif floor is not None and (low_cross < cfg["low_cross_window"] or high_end > cfg["high_seen_window"]):
            status = "WINDOW_LIKE"                      # rays only pass high, or mostly HIGH things beyond
                                                        # (checked first: a slim window is still a window)
        elif width < cfg["min_width"]:
            status = "NARROW"
            if (floor is not None and width >= cfg["narrow_door_min"] and deep >= cfg["shallow_deep_min"]
                    and spread >= cfg["min_spread_door"] and floor_end >= cfg["shallow_floor_seen"]
                    and near_floor >= cfg["shallow_floor_behind"] and low_cross >= cfg["low_cross_door"]):
                narrow_door = True                      # door-like in every way except the measured width
        elif width > cfg["max_width"]:
            status = "NO_SEE_THROUGH"                   # a whole side of the room: not an opening
        elif deep < cfg["deep_min"]:
            status = "WEAK_EVIDENCE"                    # only a little space behind (furniture, alcove)
            if (floor is not None and deep >= cfg["shallow_deep_min"]
                    and floor_end >= cfg["shallow_floor_seen"] and near_floor >= cfg["shallow_floor_behind"]
                    and low_cross >= cfg["low_cross_door"]):
                shallow = True                          # ... or a door into a short corridor: look again
        elif floor is None:
            status = "OPEN_UNVERIFIED_FLOOR"
        elif low_cross < cfg["low_cross_door"]:
            status = "WEAK_EVIDENCE"                    # in between: look again
        elif near_floor < max(cfg["near_floor_min"], cfg["near_floor_frac"] * n_rays):
            status = "WEAK_EVIDENCE"                    # no floor seen JUST behind it: through a door the
                                                        # floor continues; a window's wall/sill hides it
        elif spread < cfg["min_spread_door"]:
            status = "WEAK_EVIDENCE"                    # seen through from (almost) one direction only:
                                                        # a slit / edge of a door leaf more likely: look again
        elif floor_end is not None and floor_end < cfg["floor_seen_door"]:
            status = "WEAK_EVIDENCE"                    # almost no floor seen beyond it: a window/mirror/
                                                        # furniture corner more likely than a door: look again
        else:
            status = "CONFIRMED_OPEN"                   # open down to the floor + deep space behind
        if status in ("CONFIRMED_OPEN", "WEAK_EVIDENCE", "NARROW", "OPEN_UNVERIFIED_FLOOR"):
            # Behind a real doorway is space the drone has NOT flown through. If its own path
            # runs 0.5-2 m behind the 'opening', that space is the rest of THIS room (seen
            # across furniture from one side of it), not another space.
            behind = cen[None, :] + np.outer(np.arange(0.5, 2.01, 0.25), nrm_out(cen, c, wide_fill, locals()))
            dmin = np.min(np.hypot(behind[:, None, 0] - path_xy[None, :, 0], behind[:, None, 1] - path_xy[None, :, 1]))
            if dmin < cfg["path_behind_m"]:
                status = "NO_SEE_THROUGH"
                shallow = False
                narrow_door = False
        if _DEBUG:
            print(f"   [exit] bearing {np.degrees(np.arctan2(*(cen - c))) % 360:5.1f} width {width:.2f} deep {deep:.2f} "
                  f"low-pass {low_cross} rays {n_rays} kf {len(kfs)} -> {status}")
        part_status = None
        if is_part:
            # A piece cut out of a wide gap is never trusted from the scan alone: it becomes a
            # candidate to LOOK AT (the drone faces it and detects again). Its own verdict is kept.
            part_status = status
            if status == "CONFIRMED_OPEN":
                status = "WEAK_EVIDENCE"
        hc = fr.cam_h
        rel_c = cen - c
        results.append(dict(part_status=part_status, shallow_door=bool(shallow), narrow_door=bool(narrow_door),
            status=status, method="exit-rays (best part of a wide gap)" if is_part else "exit-rays",
            score=round(len(kfs) * min(deep, 5.0), 1),
            center_floor=[round(float(cen[0]), 3), round(float(cen[1]), 3), round(float(hc), 3)],
            outward_normal_floor=[round(float(nrm[0]), 4), round(float(nrm[1]), 4), 0.0],
            center_slam=[float(v) for v in fr.to_world([cen[0], cen[1], hc])],
            outward_normal_slam=[float(v) for v in fr.dir_to_world([nrm[0], nrm[1], 0.0])],
            gap_width_m=round(width, 2), open_width_m=round(width, 2),
            bearing_from_scan_center_deg=round(float(np.degrees(np.arctan2(rel_c[0], rel_c[1]))) % 360, 1),
            distance_from_scan_center_m=round(float(np.hypot(*rel_c)), 2),
            see_through_points=int(len(np.unique(snap.ray_pt[j]))), see_through_keyframes=int(len(kfs)),
            view_spread_deg=round(spread, 1), depth_beyond_median_m=round(deep, 2),
            low_crossings=None if low_cross is None else int(round(low_cross * n_rays)),
            floor_just_behind=near_floor,
            floor_seen_share=None if floor_end is None else round(floor_end, 2),
            high_seen_share=None if high_end is None else round(high_end, 2),
            surface_points_in_gap=0, sill_ratio=None, wall_index=-1, wall_leak_ratio=0.0,
            _gap=[(c + (rb[g[0]]) * np.array([math.sin(math.radians(a0 + lo_a)), math.cos(math.radians(a0 + lo_a))])).tolist(),
                  (c + (rb[g[-1]]) * np.array([math.sin(math.radians(a0 + hi_a)), math.cos(math.radians(a0 + hi_a))])).tolist()],
            _rays=[],
        ))
    # the most convincing first: confirmed, then 'how deep is the space behind it'
    results.sort(key=lambda r: (STATUS_ORDER.index(r["status"]), -r["depth_beyond_median_m"]))
    return results


# ------------------------------------------------------------------ judge from ONE viewpoint
def detect_local(snap, ctx, kf_min_id, kf_max_id=None):
    """The same doorway judge, but using only the keyframes NEWER than kf_min_id (the views
    from the drone's current viewpoint after it moved there). The room's end is then
    measured from where the drone actually is: after flying up to a door, measuring from
    the centre of ALL positions put the door inside the ignored flight zone."""
    fr = ctx["frame"]
    sel = snap.kf_ids > kf_min_id
    if kf_max_id is not None:
        sel &= snap.kf_ids <= kf_max_id
    if sel.sum() < 8:
        return []
    keep = np.flatnonzero(sel); remap = -np.ones(len(sel), int); remap[keep] = np.arange(len(keep))
    m = sel[snap.ray_kf]
    sub = rm.Snapshot(snap.seq, snap.stamp, snap.map_id, snap.kf_ids[keep], snap.kf_C[keep], snap.kf_R[keep],
                      snap.pt_ids, snap.pt_X, snap.pt_nobs, remap[snap.ray_kf[m]], snap.ray_pt[m])
    res = detect_exits(sub, fr, fr.to_floor(sub.kf_C), fr.to_floor(sub.pt_X), wide_fill=True,
                       path_xy=fr.to_floor(snap.kf_C)[:, :2])
    for r in res:
        r["method"] = "exit-rays (current viewpoint)"
    return res


# ------------------------------------------------------------------ frontiers for active exploration
def unexplored_directions(ctx, sector_deg=10, min_pts=8):
    """Directions where the map has (almost) NO surfaces at wall height beyond the flight
    path: the room's edge there is unknown (seen too little, or a plain wall). These are
    weak frontiers: worth a closer look, never proof of an opening by themselves."""
    fr, kxy, pxy, ph = ctx["frame"], ctx["kxy"], ctx["pxy"], ctx["ph"]
    c = np.median(kxy, 0)
    Rk = float(np.percentile(np.hypot(*(kxy - c).T), 95))
    if fr.floor_h is not None:
        wall = (ph > fr.floor_h + 0.3) & (ph < fr.floor_h + 1.9)
    else:
        wall = np.abs(ph - fr.cam_h) < 0.6
    rel = pxy - c; r = np.hypot(*rel.T); th = np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) % 360
    NB = int(360 // sector_deg)
    cnt = np.array([np.sum(wall & (r > Rk + 0.2) & (th >= i * sector_deg) & (th < (i + 1) * sector_deg)) for i in range(NB)])
    empty = cnt < min_pts
    out = []
    if empty.any() and not empty.all():
        start = int(np.argmin(empty)); cur = []
        for k in range(1, NB + 1):
            i = (start + k) % NB
            if empty[i]:
                cur.append(i)
            elif cur:
                out.append(cur); cur = []
        if cur:
            out.append(cur)
    res = []
    for g in out:
        mid = (g[0] * sector_deg + len(g) * sector_deg / 2.0) % 360
        d = np.array([math.sin(math.radians(mid)), math.cos(math.radians(mid))])
        tgt = c + (Rk + 1.0) * d
        res.append(dict(bearing=mid, width_deg=len(g) * sector_deg, target_floor=tgt, normal_floor=d))
    return res


# ------------------------------------------------------------------ outputs
COLORS = {"CONFIRMED_OPEN": "#16a34a", "OPEN_UNVERIFIED_FLOOR": "#65a30d", "WEAK_EVIDENCE": "#eab308",
          "NARROW": "#f97316", "WINDOW_LIKE": "#a855f7", "BLOCKED": "#dc2626", "NO_SEE_THROUGH": "#6b7280"}


def save_png(path, summary, openings, ctx, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snap, band = ctx["snap"], ctx["band"]
    grid = rm.build_grid(ctx["kxy"], ctx["pxy"], snap.ray_kf, snap.ray_pt, band)
    img = np.full(grid.hits.shape, 0.75)
    img[grid.free()] = 1.0
    img[grid.occupied()] = 0.1
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, origin="lower", extent=grid.extent(), cmap="gray", vmin=0, vmax=1)
    ax.scatter(*ctx["pxy"][band].T, s=1, c="#2563eb", alpha=0.35, label="points at flight height")
    for L in ctx["walls"]:
        e = L.p0 + np.outer([L.s[0], L.s[-1]], L.d)
        ax.plot(*e.T, c="#1e3a8a", lw=1)
    ax.plot(*ctx["kxy"].T, c="#0891b2", lw=1.2, label="keyframes")
    ax.plot(*ctx["centre"], "k+", ms=12)
    for o in openings:
        col = COLORS[o["status"]]
        if o["status"] in ("CONFIRMED_OPEN", "OPEN_UNVERIFIED_FLOOR"):
            for ri in o["_rays"][::3]:
                ax.plot([ctx["C2"][ri, 0], ctx["P2"][ri, 0]], [ctx["C2"][ri, 1], ctx["P2"][ri, 1]],
                        c=col, lw=0.4, alpha=0.4)
        g = np.array(o["_gap"])
        ax.plot(*g.T, c=col, lw=5, solid_capstyle="butt")
        cx, cy = o["center_floor"][:2]
        ax.annotate(f'#{o["id"]} {o["status"]}\nopen {o["open_width_m"]} m, pts {o["see_through_points"]}',
                    (cx, cy), fontsize=8, color=col, xytext=(6, 6), textcoords="offset points",
                    bbox=dict(fc="white", ec=col, alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, right)"); ax.set_ylabel("y (m, forward at scan start)")
    ax.set_title(title or f"openings  (scale: {summary['scale_source']})", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def write_json(path, summary, openings):
    clean = [{k: v for k, v in o.items() if not k.startswith("_")} for o in openings]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(summary=summary, openings=clean), f, indent=2)
    os.replace(tmp, path)                       # atomic: a reader never sees half a file


def report(summary, openings):
    print(f"snapshot #{summary['snapshot_seq']} map {summary['map_id']}: "
          f"{summary['keyframes']} KF, {summary['points']} pts, {summary['rays']} rays, "
          f"{summary['walls']} walls, coverage {summary['heading_coverage']*100:.0f}%")
    print(f"  scale: {summary['scale_source']}   slice {summary['slice_m']} m   "
          f"camera pitch {summary['camera_pitch_deg']} deg")
    for w in summary["warnings"]:
        print("  WARNING:", w)
    d = summary.get("diagnostics")
    if d is not None and summary["walls"] == 0:
        print(f"  WHY NO WALLS: {d['points_at_flight_height']} points at flight height, "
              f"{d['lines_found']} straight lines found, "
              f"{d['rejected_path_on_both_sides']} rejected (flight path on both sides: "
              f"room-side fractions {d['side_fracs']}), "
              f"{d['rejected_rays_pass_through']} rejected (camera saw through them)")
    if not openings:
        print("  no openings found")
    for o in openings:
        print(f"  #{o['id']:<2} {o['status']:<22} bearing {o['bearing_from_scan_center_deg']:6.1f} deg "
              f"dist {o['distance_from_scan_center_m']:.2f} m  open {o['open_width_m']:.2f} m "
              f"(gap {o['gap_width_m']:.2f})  pts {o['see_through_points']:3d} kf {o['see_through_keyframes']:2d} "
              f"spread {o['view_spread_deg']:5.1f}  deep {o.get('depth_beyond_median_m', 0)} m  "
              f"low {o['low_crossings']}  high-seen {o.get('high_seen_share')}")


def main():
    ap = argparse.ArgumentParser(description="Find real open doorways in an ORB-SLAM3 map snapshot.")
    ap.add_argument("snapshot", nargs="?", default="map_snapshot.txt")
    ap.add_argument("--height", type=float, help="flight height from the DJI Fly HUD during the scan (m)")
    ap.add_argument("--scale", type=float, help="metres per SLAM unit (overrides --height)")
    ap.add_argument("--climb-ruler", help="climb_ruler.json written by the circle (DJI climb = real scale)")
    ap.add_argument("--out", default="openings", help="output prefix (.json/.png)")
    ap.add_argument("--no-floor-check", action="store_true", help="don't require floor continuity")
    ap.add_argument("--watch", action="store_true", help="re-run whenever the snapshot changes")
    a = ap.parse_args()
    cfg = {"require_floor_check": not a.no_floor_check}
    climb = None
    if a.climb_ruler:
        with open(a.climb_ruler) as f:
            climb = json.load(f)
        if a.height is None:
            a.height = climb.get("h_after")

    last = None
    while True:
        try:
            mt = os.path.getmtime(a.snapshot)
            if mt != last:
                last = mt
                snap = rm.load_snapshot(a.snapshot)
                summary, openings, ctx = detect(snap, a.height, a.scale, cfg, climb)
                report(summary, openings)
                write_json(a.out + ".json", summary, openings)
                save_png(a.out + ".png", summary, openings, ctx)
                print(f"  -> {a.out}.json / {a.out}.png\n")
        except (FileNotFoundError, ValueError, PermissionError) as e:
            print("waiting for a usable snapshot:", e)
        if not a.watch:
            break
        time.sleep(2.0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
