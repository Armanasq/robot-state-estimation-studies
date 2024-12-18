"""One advanced video PER METHOD (own internals, own map, error-coloured path).
python3 viz_adv_methods.py <orb|kiss|vo|icp_s2m|icp_s2s|genz_icp|genz_lio|rko_lio>   ->  out_adv/video_<method>.mp4
needs: out_adv/ (adv/orb_dump, run_kiss_dump.py, adv_internals.py).  Reuses the renderer/helpers of viz_adv_video.py.
"""
import sys, pickle, subprocess, time
_KEY = sys.argv[1] if len(sys.argv) > 1 else "orb"   # adv_data rewrites sys.argv at import, so read the key first
import numpy as np, cv2, matplotlib
import open3d as o3d
from PIL import Image, ImageDraw
import viz_adv_video as V
import adv_data as A

d, n, tt, gt_p = V.d, V.n, V.tt, V.gt_p; F, FB, W, H = V.F, V.FB, V.W, V.H
INT = pickle.load(open(A.ADV / "internals.pkl", "rb"))
s2s = A.expand_poses(np.load(A.OUT / "lidar_scan2scan.npy"))[:n]
SPEC = {
    "orb": dict(traj="ORB-SLAM3 stereo", title="ORB-SLAM3 (stereo, V1.0) — feature-based visual SLAM", color="#ff9f1c", kind="cam",
                blurb="ORB features (FAST + rotated BRIEF, 8 pyramid levels) → stereo depth gives map points → pose by motion-only bundle adjustment → local mapping + keyframes + loop closing (see log events in the result card)"),
    "kiss": dict(traj="KISS-ICP", title="KISS-ICP 1.3.0 — LiDAR odometry", color="#2ec4b6", kind="lidar",
                 blurb="deskew + 1 m voxel hash local map → robust point-to-point ICP, correspondence radius = 3σ with σ adapted online from the model deviation → map update"),
    "vo": dict(traj="Stereo VO (mine)", title="Stereo visual odometry (own baseline)", color="#4ea8de", kind="cam",
               blurb="Shi-Tomasi corners + pyramidal LK tracking → stereo-triangulated 3D (< 60 m) → PnP-RANSAC (1.5 px) + LM refinement; frame-to-frame, no map, no bundle adjustment"),
    "icp_s2m": dict(traj="LiDAR ICP s2submap (mine)", title="LiDAR point-to-plane ICP, scan-to-submap (own baseline)", color="#e5383b", kind="lidar",
                    blurb="0.5 m voxels + normals → point-to-plane ICP (max 50 it, 1 m gate) of each scan against the last 10 scans stacked in the world, constant-velocity initial guess"),
    "icp_s2s": dict(traj="LiDAR ICP s2scan (mine)", title="LiDAR point-to-plane ICP, scan-to-scan (own baseline)", color="#b388eb", kind="lidar",
                    blurb="same ICP as the submap variant but each scan is aligned only to the PREVIOUS scan: no map memory, errors accumulate frame to frame (see path length vs GT in the result card)"),
    "genz_icp": dict(traj="GenZ-ICP 0.3.2", title="GenZ-ICP 0.3.2 — LiDAR odometry (pip package)", color="#a7c957", kind="lidar",
                     blurb="voxel-hash local map (0.3 m) + adaptive correspondence threshold; registration points are classified planar (green) / non-planar (orange) by local planarity before ICP. Packaged defaults, KITTI scan correction, no deskew"),
    "genz_lio": dict(traj="GenZ-LIO 0.1.1", title="GenZ-LIO 0.1.1 — LiDAR-inertial odometry (pip package)", color="#ff70a6", kind="lidar",
                     blurb="IMU-propagated iterated error-state Kalman filter + octree plane/point map with scale-adaptive voxelization. Here fed 10 Hz OXTS IMU (ONE sample per scan) — far below its design rate; no pose for the first 20 scans (initialisation)"),
    "rko_lio": dict(traj="RKO-LIO 0.4.3", title="RKO-LIO 0.4.3 — LiDAR-inertial odometry (pip package)", color="#ffd60a", kind="lidar",
                    blurb="IMU-based deskewing, scan downsampled twice then ICP against a voxel local map (voxel 1.0 m, correspondence gate 0.5 m). Here fed 10 Hz OXTS IMU (one sample per scan); LiDAR frame = base frame"),
}
LIOK = ("genz_icp", "genz_lio", "rko_lio")
key = _KEY; S = SPEC[key]; col = S["color"]; rgb01 = np.array(V.hexrgb(col)) / 255
# poses in the frame-0 velodyne frame
poses = {"orb": d["traj"]["ORB-SLAM3 stereo"], "kiss": d["traj"]["KISS-ICP"], "vo": d["traj"]["Stereo VO (mine)"], "icp_s2m": d["traj"]["LiDAR ICP s2submap (mine)"], "icp_s2s": s2s}.get(key)
gt = d["gt_vel"]; f0 = 0; LI = None; LMS = np.nan; LROW = None
if key in LIOK:   # pip LIO/ICP packages: poses only for the scans they produced; anchored at GT of their first frame; gaps interpolated, early frames = GT (flagged, error NaN)
    import json
    L = A.ADV / "lio"; Pr = np.load(L / f"{key}.npy"); lid = np.load(L / f"{key}_ids.npy"); Z = np.load(L / f"{key}_internals.npz"); f0 = int(lid[0]); G = gt[f0]
    Pw = np.einsum("ij,njk->nik", G, Pr); poses = gt[:n].copy(); jf = np.full(n, -1)
    for f in range(f0, n):
        j = int(np.searchsorted(lid, f, side="right") - 1); jf[f] = j; poses[f] = Pw[j]
        if lid[j] != f and j + 1 < len(lid): a_ = (f - lid[j]) / (lid[j + 1] - lid[j]); poses[f, :3, 3] = (1 - a_) * Pw[j, :3, 3] + a_ * Pw[j + 1, :3, 3]
    lift = lambda x: (x.astype(float) @ G[:3, :3].T + G[:3, 3]).astype(np.float32)
    cache = {nm: [lift(Z[f"{nm}{j}"]) for j in range(len(lid))] for nm in ("map", "a", "b", "scan")}; none = np.zeros((0, 3), np.float32)
    LI = {nm: [cache[nm][j] if j >= 0 else none for j in jf] for nm in cache}
    SC = {nm[3:]: np.array([Z[nm][j] if j >= 0 else np.nan for j in jf]) for nm in Z.files if nm.startswith("sc_")}
    LROW = [r for r in json.load(open(L / "lio_metrics.json")) if r["name"] == S["traj"]][0]; LMS = LROW["ms"]   # ms from the first (quiet) run stored in lio_metrics.json; later reruns overlapped other jobs
    HAVE = np.zeros(n, bool); HAVE[lid] = True
P = poses[:n]; pp = P[:, :3, 3]
err = np.linalg.norm(pp - gt_p, axis=1)
yaw = lambda Q: np.unwrap(np.arctan2(Q[:, 1, 0], Q[:, 0, 0])); yerr = np.degrees(yaw(P) - yaw(gt))
dt = np.diff(d["t"][:n]); speed = np.linalg.norm(np.diff(pp, axis=0), axis=1) / dt; gspeed = d["speed"][A.NAMES[0]]
mt = A.metrics(P, gt, S["traj"]); path_ratio = np.linalg.norm(np.diff(pp, axis=0), axis=1).sum() / np.linalg.norm(np.diff(gt_p, axis=0), axis=1).sum()
if key in LIOK: err[:f0] = np.nan; yerr[:f0] = np.nan; speed[:f0] = np.nan; mt = LROW; path_ratio = LROW["path_ratio"]   # metrics: lio_metrics.json (own valid frames, re-anchored at first frame)
ERRMAX = 1.0
turbo = matplotlib.colormaps["turbo"]

# ------------------------------------------------------------ own map (placed with the method's own poses; camera methods: GT poses = context)
rng = np.random.default_rng(1)
def local_scan(i, nmax=30000 if not V.LONG else 12000):
    p = np.fromfile(V.vel_files[A.SCAN_OF_FRAME[i]], np.float32).reshape(-1, 4)[:, :3]; r = np.linalg.norm(p, axis=1); p = p[(r > 3) & (r < 60)]
    return p[rng.permutation(len(p))[:nmax]].astype(np.float64)
loc = [local_scan(i) for i in range(n)]
mapP = P if S["kind"] == "lidar" else gt
def place(i, Q=None): Q = (mapP if Q is None else Q)[i]; return loc[i] @ Q[:3, :3].T + Q[:3, 3]
acc = V.acc if key == "kiss" else V.AccMap(place)
orb_mp_n = np.array([(f["kp"][:, 3] == 1).sum() for f in d["orb"]])
vo_P, vo_F = INT["vo"]; ic_P, ic_F = INT["icp_s2m" if key != "icp_s2s" else "icp_s2s"]; ic_F = A.per_frame(ic_F)   # ICP frames are scan-indexed -> frame-indexed
def world_from_cam(Pcam_vel, Xc):  # pts in camera-0 frame of frame k -> frame-0 velodyne world, given velodyne-frame pose of frame k
    return ((Pcam_vel @ A.Tvc)[:3, :3] @ Xc.T).T + (Pcam_vel @ A.Tvc)[:3, 3]

# ------------------------------------------------------------ 3D
def pcloud(pts, c, size, name, per_point=None):
    if len(pts) == 0: return
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(pts, float))); pc.colors = o3d.utility.Vector3dVector(per_point) if per_point is not None else o3d.utility.Vector3dVector(np.tile(c, (len(pts), 1)))
    V.rd.scene.add_geometry(name, pc, V.M_pt(size))

def render(i, cam, show_all=False):
    s = V.rd.scene; s.clear_geometry(); vp = gt_p[i]; reach = 45 if show_all else 50; ctx = 0.55 if S["kind"] == "cam" else 1.0
    M = acc.get(i); M = M[(np.linalg.norm(M[:, :2] - (V.ORB_C if show_all else vp[:2]), axis=1) < reach) & (M[:, 2] < 6)]
    pcloud(M, None, 2.0, "map", V.zcolor(M[:, 2]) * ctx)
    cx, cy = tuple(V.ORB_C) if show_all else (round(vp[0] / 5) * 5, round(vp[1] / 5) * 5); g = np.arange(-60, 61, 5)
    pts = [[cx + a, cy + b, V.GROUND_Z] for a in (-60, 60) for b in g] + [[cx + b, cy + a, V.GROUND_Z] for a in (-60, 60) for b in g]
    s.add_geometry("grid", V.lineset(pts, [[2 * k, 2 * k + 1] for k in range(len(g))] + [[len(g) * 2 + 2 * k, len(g) * 2 + 2 * k + 1] for k in range(len(g))], [0.16, 0.17, 0.2]), V.M_ln(1.0))
    near = lambda X: X[np.linalg.norm(X[:, :2] - vp[:2], axis=1) < reach + 20]
    if key == "orb":
        ids, X = V.orb_known(i); ok = (np.linalg.norm(X[:, :2] - vp[:2], axis=1) < reach + 15) & (X[:, 2] > -3) & (X[:, 2] < 8)
        pcloud(X[ok], rgb01, 4.5, "orb_all"); cur = np.isin(ids, V.orb_cur_ids[i]) & ok; pcloud(X[cur], [1, .95, .35], 7.0, "orb_cur")
        pcloud(place(i, gt), [.75, .95, 1.0], 2.2, "scan")
        for q in np.where(V.kf_frame <= i)[0]:
            w, l = V.frustum(V.Tw_cam(d["kf_vel"][q]), 0.55); s.add_geometry(f"kf{q}", V.lineset(w, l, rgb01), V.M_ln(1.5))
    elif key == "kiss":
        pcloud(near(d["kiss"]["maps"][i]), rgb01 * 0.6, 3.0, "kmap"); pcloud(d["kiss"]["raw"][i], [.75, .95, 1.0], 2.2, "scan"); pcloud(d["kiss"]["src"][i], [1, 1, 1], 5.0, "reg")
    elif key == "vo":
        f = vo_F[i]; Pc = P[i - 1] if i > 0 else P[0]
        if len(f["X_prev"]):
            Xw = world_from_cam(Pc, f["X_prev"]); inl = f["inlier"]; pcloud(Xw[inl], [.45, .8, 1.0], 6.0, "vo_in"); pcloud(Xw[~inl], [1, .25, .25], 6.0, "vo_out")
        pcloud(place(i, gt), [.75, .95, 1.0], 2.2, "scan")
    elif key in LIOK:
        pcloud(near(LI["map"][i]), rgb01 * 0.6, 3.0, "kmap"); pcloud(LI["scan"][i], [.75, .95, 1.0], 2.2, "scan"); pcloud(LI["a"][i], [.4, 1, .5], 5.0, "reg_pl"); pcloud(LI["b"][i], [1, .65, .2], 5.0, "reg_np")
    else:
        f = ic_F[i]
        if f["ntgt"]: pcloud(f["tgt_world"], [.55, .55, .6], 3.0, "tgt")
        for nm, T_, c in (("init", f["init"], [1, .25, .25]), ("final", f["final"], [.3, 1, .45])):
            if f["ntgt"]: Q = f["tgt_pose"] @ T_; pcloud(f["src_local"].astype(float) @ Q[:3, :3].T + Q[:3, 3], c, 3.6 if nm == "final" else 3.0, "src_" + nm)
    # paths: GT white, method coloured by position error, whisker to GT
    j = n if show_all else i + 1; s0 = f0
    s.add_geometry("gt", V.lineset(gt_p[:j], [[a, a + 1] for a in range(j - 1)], [1, 1, 1]), V.M_ln(7.0)) if j > 1 else None
    if j - s0 > 1:
        ls = V.lineset(pp[s0:j], [[a, a + 1] for a in range(j - s0 - 1)], [1, 1, 1]); ls.colors = o3d.utility.Vector3dVector(turbo(np.clip(err[s0 + 1:j] / ERRMAX, 0, 1))[:, :3]); s.add_geometry("est", ls, V.M_ln(8.0))
    k = min(i, n - 1)
    if np.linalg.norm(pp[k] - gt_p[k]) > 1e-6: s.add_geometry("whisker", V.lineset([pp[k], gt_p[k]], [[0, 1]], [1, 0.3, 0.3]), V.M_ln(4.0))   # zero-length line (pose == GT before init) crashes Open3D
    for nm, pos, c, r in (("m_gt", gt_p[k], [1, 1, 1], 0.1), ("m_est", pp[k], rgb01, 0.17)):
        sp = o3d.geometry.TriangleMesh.create_sphere(r); sp.translate(pos); s.add_geometry(nm, sp, V.M_sph(c))
    for nm, Q, sc, c in (("fr_gt", gt[k], 1.3, [1, 1, 1]), ("fr_est", P[k], 1.1, rgb01)):
        w, l = V.frustum(V.Tw_cam(Q), sc); s.add_geometry(nm, V.lineset(w, l, c), V.M_ln(3.0))
    eye, ctr = cam; V.rd.setup_camera(52.0, ctr, eye, [0, 0, 1]); return cv2.cvtColor(np.asarray(V.rd.render_to_image()), cv2.COLOR_RGB2BGR)

# ------------------------------------------------------------ 2D panels
def bev(layers, cxy, circle=None):
    w, h, ppm = V.RC[2], V.RC[3], 8.0; im = np.full((h, w, 3), (20, 17, 14), np.uint8)
    for gx in np.arange(np.floor((cxy[0] - 30) / 10) * 10, cxy[0] + 90, 10): cv2.line(im, (int((gx - cxy[0]) * ppm + w * 0.25), 0), (int((gx - cxy[0]) * ppm + w * 0.25), h), (36, 32, 28), 1)
    for gy in range(-20, 21, 10): cv2.line(im, (0, int(h / 2 - (gy - cxy[1]) * ppm)), (w, int(h / 2 - (gy - cxy[1]) * ppm)), (36, 32, 28), 1)
    for pts, c, r in layers:
        if len(pts) == 0: continue
        u = ((pts[:, 0] - cxy[0]) * ppm + w * 0.25).astype(int); v = (h / 2 - (pts[:, 1] - cxy[1]) * ppm).astype(int); ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        for a, b in zip(u[ok], v[ok]): cv2.circle(im, (int(a), int(b)), r, c, -1)
    cv2.drawMarker(im, (int(w * 0.25), int(h / 2 - (0 - cxy[1]) * ppm * 0)), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 0)
    if circle: cv2.circle(im, (int(w * 0.25), int(h / 2)), int(circle * ppm), (255, 255, 255), 1, cv2.LINE_AA)
    return im

def panel_a(i):  # method-specific image panel (top-right)
    if key == "orb": im, _, _ = V.panel_camera(i); return im
    if key == "vo":
        im = cv2.cvtColor(cv2.imread(str(V.img_files[i]), 0), cv2.COLOR_GRAY2BGR); im = (im * 0.8).astype(np.uint8); f = vo_F[i]
        for a, b, ok in zip(f["p_prev"], f["p_cur"], f["inlier"]):
            c = (80, 230, 80) if ok else (60, 60, 255); cv2.line(im, tuple(a.astype(int)), tuple(b.astype(int)), c, 1, cv2.LINE_AA); cv2.circle(im, tuple(b.astype(int)), 2, c, -1)
        return cv2.resize(im, (V.RC[2], V.RC[3]), interpolation=cv2.INTER_AREA)
    c0 = gt_p[i, :2]
    if key == "kiss":
        sg = d["kiss"]["sigma"][i]; m = d["kiss"]["maps"][i]; return bev([(m[:, :], (110, 150, 40), 1), (d["kiss"]["src"][i], (255, 255, 255), 2)], (pp[i, 0], pp[i, 1]), 3 * sg)
    if key in LIOK:
        return bev([(LI["map"][i], (110, 150, 40), 1), (LI["scan"][i], (255, 255, 255), 1), (LI["a"][i], (110, 255, 90), 2), (LI["b"][i], (40, 150, 255), 2)], (pp[i, 0], pp[i, 1]))
    f = ic_F[i]; Q0, Q1 = f["tgt_pose"] @ f["init"], f["tgt_pose"] @ f["final"]; s_ = f["src_local"].astype(float)
    return bev([(f["tgt_world"], (150, 140, 140), 1), (s_ @ Q0[:3, :3].T + Q0[:3, 3], (60, 60, 255), 2), (s_ @ Q1[:3, :3].T + Q1[:3, 3], (110, 255, 90), 2)], (pp[i, 0], pp[i, 1]))

def panel_b(i):  # second image panel
    if key == "vo":
        im = cv2.cvtColor(cv2.imread(str(V.img_files[i]), 0), cv2.COLOR_GRAY2BGR); im = (im * 0.55).astype(np.uint8); f = vo_F[i]; cols = A.depth_colors(f["tri_z"], 3, 45)
        for (u, v), c in zip(f["tri_p"], cols): cv2.circle(im, (int(u), int(v)), 3, (int(c[2]), int(c[1]), int(c[0])), -1, cv2.LINE_AA)
        return cv2.resize(im, (V.RL[2], V.RL[3]), interpolation=cv2.INTER_AREA), len(f["tri_p"])
    return V.panel_lidar(i)
LABA = {"orb": lambda i: "ORB-SLAM3 · left camera · matched map points (circle size = pyramid level, colour = depth)", "vo": lambda i: f"LK tracks prev→cur: {vo_F[i]['ninl']} RANSAC inliers (green), {vo_F[i]['ntracked'] - vo_F[i]['ninl']} outliers (red) of {vo_F[i]['ntracked']} tracked",
        "kiss": lambda i: f"Bird's-eye: KISS local map (green) · registered scan (white) · circle = 3σ = {3 * d['kiss']['sigma'][i]:.2f} m max correspondence distance",
        "icp_s2m": lambda i: "Bird's-eye: submap target (grey) · scan at initial guess (red) → after ICP (green)", "icp_s2s": lambda i: "Bird's-eye: previous scan = target (grey) · scan at initial guess (red) → after ICP (green)"}
LABA.update({"genz_icp": lambda i: f"Bird's-eye: local map (olive) · scan (white) · registration points: planar {int(SC['n_planar'][i]) if np.isfinite(SC['n_planar'][i]) else 0} (green) / non-planar {int(SC['n_nonplanar'][i]) if np.isfinite(SC['n_nonplanar'][i]) else 0} (orange)",
             "genz_lio": lambda i: "Bird's-eye: octree map (olive) · deskewed scan (white) · matched planar (green) / non-planar (orange) points" + ("" if i >= f0 else "  — NOT INITIALISED YET"),
             "rko_lio": lambda i: "Bird's-eye: voxel local map (olive) · deskewed scan (white)" + ("" if True else "")})
LABB = {"vo": lambda i, nb: f"Stereo triangulation of the corners used next frame: {nb} points (colour = depth 3-45 m)"}

# ------------------------------------------------------------ chart strip (method highlighted, others faint)
def series():
    if key == "orb": return ("matched MPs", orb_mp_n, "#ff9f1c", "tracking ms", 1e3 * d["orb_times"], "#cccccc")
    if key == "kiss": return ("σ adaptive (m)", d["kiss"]["sigma"], "#2ec4b6", "registration pts", d["kiss"]["nsrc"], "#cccccc")
    if key == "vo": return ("RANSAC inliers", np.array([f["ninl"] for f in vo_F]), "#4ea8de", "reproj. median (px)", np.array([f["reproj"] for f in vo_F]), "#cccccc")
    if key == "genz_icp":   # first scan has no map to register to: the wrapper returns the whole raw scan (~100k pts) -> blank it so it does not set the axis range
        tot = (SC["n_planar"] + SC["n_nonplanar"]).astype(float); fr = SC["n_planar"] / tot; tot[f0] = np.nan; fr[f0] = np.nan
        return ("registration pts", tot, col, "planar fraction", fr, "#cccccc")
    if key == "genz_lio": return ("plane matches", SC["plane_matches"], col, "adaptive leaf size (m)", SC["leaf_size"], "#cccccc")
    if key == "rko_lio": return ("local map pts", SC["map_n"], col, "IMU |a| mean (m/s²)", SC["imu_accel_mag"], "#cccccc")
    return ("ICP fitness", np.array([f["fitness"] for f in ic_F]), col, "inlier RMSE (m)", np.array([f["rmse"] for f in ic_F]), "#cccccc")
SER = series()
def charts(i):
    axs = V.axs
    for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
    others = [k for k in d["traj"] if k not in (A.NAMES[0], S["traj"])]
    a = axs[0]; a.set_title("top-down path (m)" if V.LONG else "lateral path y(x) — y exaggerated", fontsize=9)
    a.plot(gt[:i + 1, 0, 3], gt[:i + 1, 1, 3], color="w", lw=2.4); a.plot(pp[:i + 1, 0], pp[:i + 1, 1], color=col, lw=2)
    ym = max(np.abs(pp[:, 1]).max(), np.abs(gt_p[:, 1]).max()) * 1.2 + .05
    if V.LONG: a.set_aspect("equal", adjustable="datalim"); a.set_xlim(gt_p[:, 0].min() - 8, gt_p[:, 0].max() + 8); a.set_ylim(gt_p[:, 1].min() - 8, gt_p[:, 1].max() + 8)
    else: a.set_xlim(-.3, gt_p[:, 0].max() + .6); a.set_ylim(-ym, ym)
    a.set_xlabel("x forward (m)"); a.set_ylabel("y (m)")
    a = axs[1]; a.set_title("position error vs OXTS (m)", fontsize=9); a.plot(tt[:i + 1], err[:i + 1], color=col, lw=2.2)
    for k in others: a.plot(tt[:i + 1], d["err"][k][:i + 1], color=V.COL[k], lw=.9, alpha=.35)
    a.set_xlim(0, tt[-1]); a.set_ylim(0, max(np.nanmax(err), 0.3) * 1.1); a.set_xlabel("t (s)")
    a = axs[2]; a.set_title("heading error (deg)", fontsize=9); a.plot(tt[:i + 1], yerr[:i + 1], color=col, lw=2.2)
    for k in others: a.plot(tt[:i + 1], d["yaw_err"][k][:i + 1], color=V.COL[k], lw=.9, alpha=.35)
    lim = max(np.nanmax(np.abs(yerr)), .3) * 1.15; a.set_xlim(0, tt[-1]); a.set_ylim(-lim, lim); a.axhline(0, color="#666", lw=.6); a.set_xlabel("t (s)")
    a = axs[3]; a.set_title("speed (m/s): GT vs method", fontsize=9); a.plot(tt[1:i + 1], gspeed[:i], color="w", lw=2.2); a.plot(tt[1:i + 1], speed[:i], color=col, lw=1.4)
    a.set_xlim(0, tt[-1]); a.set_ylim(0, max(np.nanmax(gspeed), np.nanmax(speed)) * 1.1); a.set_xlabel("t (s)")
    a = axs[4]; a.set_title("internals", fontsize=9); a.plot(tt[:i + 1], SER[1][:i + 1], color=SER[2], lw=1.8); a.set_ylabel(SER[0], color=SER[2], fontsize=7)
    fin = SER[1][np.isfinite(SER[1])]; a.set_xlim(0, tt[-1]); a.set_ylim(0, fin.max() * 1.15 if len(fin) else 1); a.set_xlabel("t (s)")
    b = a.twinx(); b.plot(tt[:i + 1], SER[4][:i + 1], color=SER[5], lw=1.4, alpha=.9); fin = SER[4][np.isfinite(SER[4])]; b.set_ylim(0, fin.max() * 1.15 if len(fin) else 1); b.set_ylabel(SER[3], color="#ccc", fontsize=7); b.tick_params(colors="#aaa")
    for a in axs[1:4]: a.axvline(tt[i], color="#888", lw=.8, ls="--")
    V.fig.canvas.draw(); return cv2.cvtColor(np.asarray(V.fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)

# ------------------------------------------------------------ stats text
def rows(i):
    pre = [] if A.HAS_SCAN[i] else ["no LiDAR scan exists for this frame id: LiDAR panels show the previous scan, LiDAR pose is interpolated"]
    e = f"position error {err[i]:.3f} m · heading error {yerr[i]:+.2f}° · est. speed {speed[max(i - 1, 0)]:.2f} m/s (GT {gspeed[max(i - 1, 0)]:.2f})"
    if key == "orb":
        f = d["orb"][i]; return pre + [f"state {'OK' if f['state'] == 2 else f['state']} · {f['nkp']} ORB keypoints · {int(orb_mp_n[i])} matched map points", f"keyframes so far: {int((V.kf_frame <= i).sum())} · tracking thread {1e3 * d['orb_times'][i]:.0f} ms (mapping runs in a parallel thread)", e]
    if key == "kiss": return pre + [f"σ(adaptive) {d['kiss']['sigma'][i]:.3f} m → max correspondence distance 3σ = {3 * d['kiss']['sigma'][i]:.2f} m", f"{d['kiss']['nsrc'][i]} registration points · local map {len(d['kiss']['maps'][i]) // 1000}k pts shown · {1e3 * d['kiss']['times'][i]:.0f} ms", e]
    if key == "vo": f = vo_F[i]; return [f"{f['nkeypts']} corners → {f['ntracked']} tracked → {f['ninl']} RANSAC inliers ({100 * f['ninl'] / max(f['ntracked'], 1):.0f}%)", f"median reprojection error {f['reproj']:.2f} px (gate 1.5 px)", e]
    if key in LIOK:
        if i < f0: return [f"NOT INITIALISED: {S['traj']} emits no pose for the first {f0} scans (IMU initialisation) — GT shown, error not scored"]
        pre = pre + ([] if HAVE[i] else [f"{S['traj']} produced no pose for this frame (dropped / missing scan): pose interpolated"])
        if key == "genz_icp": return pre + [f"registration points: {int(SC['n_planar'][i])} planar + {int(SC['n_nonplanar'][i])} non-planar ({100 * SC['n_planar'][i] / max(SC['n_planar'][i] + SC['n_nonplanar'][i], 1):.0f}% planar)", f"local map {len(LI['map'][i]) // 1000}k pts shown", e]
        if key == "genz_lio": return pre + [f"plane matches {int(SC['plane_matches'][i])} · point matches {int(SC['point_matches'][i])} · adaptive leaf {SC['leaf_size'][i]:.2f} m (setpoint {SC['setpoint'][i]:.0f}) · scale indicator {SC['scale_indicator'][i]:.1f}", f"{int(SC['voxelized_points'][i])} voxelized points · IMU: 1 sample / scan (10 Hz OXTS)", e]
        return pre + [f"deskewed scan {int(SC['scan_pts'][i])} pts · local map {int(SC['map_n'][i]) // 1000}k pts · mean IMU |a| {SC['imu_accel_mag'][i]:.2f} m/s²", "IMU: 1 sample / scan (10 Hz OXTS)", e]
    f = ic_F[i]; return pre + [f"ICP fitness {f['fitness']:.2f} · inlier RMSE {f['rmse']:.3f} m · {f['ncorr']} correspondences", f"source {f['nsrc']} pts → target {f['ntgt']} pts" + (" (last 10 scans)" if key == "icp_s2m" else " (previous scan only)"), e]

def compose(i, mode, a=0.0):
    cv = np.full((H, W, 3), (14, 12, 10), np.uint8); j = i if mode == "seq" else n - 1
    cv[V.R3[1]:V.R3[1] + V.R3[3], V.R3[0]:V.R3[0] + V.R3[2]] = render(j, V.chase_cam(i) if mode == "seq" else V.orbit_cam(a), mode != "seq")
    A_ = panel_a(j); B_ = panel_b(j); B_ = B_[0] if isinstance(B_, tuple) else B_
    V.put(cv, A_, V.RC); V.put(cv, B_, V.RL)
    for r in (V.RC, V.RL): cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] = (cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] * 0.25).astype(np.uint8)
    cv[V.RCH[1]:V.RCH[1] + V.RCH[3]] = charts(j)
    pil = Image.fromarray(cv[:, :, ::-1]); dr = ImageDraw.Draw(pil); dr.rectangle([0, 0, W, 64], fill=(8, 9, 14))
    dr.text((18, 8), S["title"] + f"  ·  {d['title'].replace('KITTI raw 2011-09-26 ', '')}", font=FB[24], fill=(240, 240, 240)); dr.text((18, 42), S["blurb"], font=F[13], fill=(160, 165, 175))
    dr.text((V.RC[0] + 10, V.RC[1] + 6), LABA[key](j) if key != "orb" else f"ORB-SLAM3 · left camera · {int(orb_mp_n[j])} matched map points (circle size = pyramid level, colour = depth)", font=F[13], fill=(255, 255, 255))
    b_lab = LABB["vo"](j, len(vo_F[j]["tri_p"])) if key == "vo" else f"Velodyne scan projected into camera 0 (colour = depth 3-45 m)"
    dr.text((V.RL[0] + 10, V.RL[1] + 6), b_lab, font=F[13], fill=(255, 255, 255))
    # legend + error colour bar in the 3D panel
    ly = V.R3[1] + 10
    for txt, c in (("ground truth (OXTS)", (255, 255, 255)), (f"{S['traj']} path, colour = position error", V.hexrgb(col)), ("whisker (red) = current error vector to GT", (255, 80, 80))):
        dr.ellipse([14, ly + 3, 24, ly + 13], fill=c); dr.text((32, ly), txt, font=F[13], fill=(205, 210, 220)); ly += 20
    bar = (turbo(np.linspace(0, 1, 160))[:, :3] * 255).astype(np.uint8); pil.paste(Image.fromarray(np.tile(bar[None], (10, 1, 1))), (32, ly + 4)); dr.text((32, ly + 16), f"0 m                                                  {ERRMAX:.1f} m+", font=F[13], fill=(190, 195, 205))
    if mode == "seq":
        tx = {"orb": "orange = ORB map points (bright = tracked now) · frustums = keyframes", "kiss": "teal = local map · white = registration points · cyan = deskewed scan", "vo": "blue = RANSAC inlier 3D points · red = outliers · cyan = LiDAR (context, GT poses)",
              "icp_s2m": "grey = submap target · red = scan at initial guess · green = after ICP", "icp_s2s": "grey = previous scan · red = scan at initial guess · green = after ICP",
              "genz_icp": "map = method colour · green/orange = planar/non-planar registration points · cyan = scan", "genz_lio": "map = method colour · green/orange = matched planar/non-planar points · cyan = deskewed scan",
              "rko_lio": "map = method colour · cyan = deskewed scan"}[key]
        dr.rectangle([0, V.R3[1] + V.R3[3] - 30, V.R3[2], V.R3[1] + V.R3[3]], fill=(8, 9, 14))
        dr.text((14, V.R3[1] + V.R3[3] - 24), tx + ("  · LiDAR map: GT poses (context)" if S["kind"] == "cam" else "  · map built from the method's OWN poses"), font=F[13], fill=(200, 205, 215))
        y0 = V.RS[1] + 6; dr.text((V.RS[0] + 14, y0), f"frame {j + 1}/{n} · t = {tt[j]:.1f} s", font=FB[15], fill=(235, 235, 235)); y0 += 26
        for t_ in rows(j): dr.text((V.RS[0] + 14, y0), t_, font=F[13], fill=(200, 205, 215)); y0 += 24
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

def card(frame):  # final result card drawn over the right column
    pil = Image.fromarray(frame[:, :, ::-1]); dr = ImageDraw.Draw(pil); x0, y0 = V.RC[0], V.RC[1]; dr.rectangle([x0, y0, W, V.RCH[1]], fill=(12, 14, 20))
    dr.text((x0 + 18, y0 + 12), S["traj"], font=FB[24], fill=V.hexrgb(col)); y = y0 + 52
    items = [("ATE RMSE, SE(3)-aligned", f"{mt['ATE_rmse_SE3aligned_m']:.3f} m"), (f"ATE RMSE, anchored at frame {f0}", f"{mt['ATE_rmse_anchored_m']:.3f} m"), ("final drift", f"{mt['final_drift_m']:.2f} m  ({mt['final_drift_pct']:.1f}% of path)"),
             ("RPE over 1 s windows", f"{mt['RPE10_trans_pct']:.1f} %   ·   {mt['RPE10_rot_deg_per_m']:.2f} °/m"), ("path length vs GT", f"{100 * path_ratio:.1f} %"), ("heading error at end", f"{yerr[-1]:+.2f} °"),
             ("peak position error", f"{np.nanmax(err):.2f} m at t = {tt[np.nanargmax(err)]:.1f} s"), ("speed (this machine)", {"orb": f"{1e3 * d['orb_times'].mean():.0f} ms/frame (tracking thread)", "kiss": f"{1e3 * d['kiss']['times'].mean():.0f} ms/frame", "vo": f"{d['ms']['vo']:.1f} ms/frame (CPU, OpenCV)", "icp_s2m": f"{d['ms']['icp_s2m']:.0f} ms/frame (Open3D)", "icp_s2s": f"{d['ms']['icp_s2s']:.0f} ms/frame (Open3D)", **{k_: f"{LMS:.0f} ms/scan (this machine)" for k_ in LIOK}}[key])]
    for a_, b_ in items: dr.text((x0 + 18, y), a_, font=F[15], fill=(150, 160, 175)); dr.text((x0 + 330, y), b_, font=FB[15], fill=(240, 240, 240)); y += 32
    notes = [f"OXTS reported position accuracy ~{d['oxts_acc']:.2f} m: smaller differences are not resolvable.", f"Single drive, {n} frames / {d['path']:.0f} m: indicative, not a benchmark.", d["orb_events_txt"] if key == "orb" else (f"Scored on its {LROW['n']} valid frames from id {f0}, re-anchored there (baselines are re-scored identically in lio_metrics.json)." if key in LIOK else "")]
    if key in LIOK and key != "genz_icp": notes.append("IMU = 10 Hz OXTS (1 sample/scan); these LIO methods expect >=100 Hz — an IMU-rate effect is untested.")
    for t_ in notes: dr.text((x0 + 18, y + 14), t_, font=F[13], fill=(170, 175, 185)); y += 22
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

if __name__ == "__main__":
    ORBIT = 40; out = A.ADV / f"video_{key}.mp4"; tmp = A.ADV / f"tmp_{key}.mp4"; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H)); t0 = time.time()
    for i in range(n):
        fr = compose(i, "seq"); vw.write(fr)
        if i in (n // 3, n - 1): cv2.imwrite(str(A.ADV / f"frame_{key}_{i:03d}.png"), fr)
        if i % 20 == 0: print(key, f"frame {i}/{n} {time.time() - t0:.0f}s", flush=True)
    for k in range(ORBIT):
        fr = card(compose(n - 1, "orbit", -62.0 + 360.0 * k / ORBIT)); vw.write(fr)
        if k == 0: cv2.imwrite(str(A.ADV / f"frame_{key}_finale.png"), fr)
    vw.release(); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", str(out)], check=True); tmp.unlink(); print("wrote", out, f"{time.time() - t0:.0f}s")
