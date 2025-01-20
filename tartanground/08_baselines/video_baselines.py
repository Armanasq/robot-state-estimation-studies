"""Method videos for the two reference baselines on TartanGround P0000.   python3 video_baselines.py <kiss|orb>   -> videos/baseline_<kiss|orb>.mp4
KISS-ICP: own accumulated map, path coloured by position error, bird's-eye overlay GT-placed scan (red) vs KISS-placed scan (green).
ORB-SLAM3: each OK run is a separate map with its own origin -> every run is SE(3)-aligned to GT individually (shown as such); lost periods are shown as lost."""
import sys, re, os
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_metrics as M, tg_video as V

KEY = sys.argv[1] if len(sys.argv) > 1 else "kiss"
seq = T.TartanGroundSeq(); n = int(os.environ.get("TG_N", seq.n)); Twb = G.T_world_body(seq.pose7()); GT = G.rel0(G.T_world_lidar(Twb)); gp = GT[:, :3, 3]; fps = 10.0
RUNS = Path(__file__).resolve().parent / "runs"; OUT = ROOT / "videos"; OUT.mkdir(exist_ok=True)
cam_of = lambda Tl: np.concatenate([Tl[:, :3, :3] @ T.R_CAM_LIDAR.T, Tl[:, :3, 3:]], axis=2)      # camera optical pose from a LiDAR-frame pose (rotation only)
def cam4(Tl):
    out = np.tile(np.eye(4), (len(Tl), 1, 1)); out[:, :3, :] = cam_of(Tl); return out
GTC = cam4(GT); chase = V.ChaseCam(GT); sub = lambda P, k=3: P[::k]
LIDAR_SCANS = [None] * n

def scan(i):
    if LIDAR_SCANS[i] is None: LIDAR_SCANS[i] = seq.lidar(i)
    return LIDAR_SCANS[i]

def project_panel(i, color_dim=0.55):
    im = (seq.image(i) * color_dim).astype(np.uint8); P = G.lidar_to_cam(scan(i)); P = P[P[:, 2] > 1]
    u = T.FX * P[:, 0] / P[:, 2] + T.CX; v = T.FY * P[:, 1] / P[:, 2] + T.CY; ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 640) & (P[:, 2] < 40)
    cols = (turbo_u8(P[ok, 2]));
    for (a, b), c in zip(zip(u[ok].astype(int), v[ok].astype(int)), cols): cv2.circle(im, (a, b), 2, (int(c[2]), int(c[1]), int(c[0])), -1)
    return im
turbo_u8 = lambda z: (V.turbo(np.clip((np.asarray(z) - 1) / 30, 0, 1))[:, :3] * 255).astype(np.uint8)

def bev(layers, cxy, half=13.0, w=V.RB[2], h=V.RB[3]):
    ppm = h / (2 * half); im = np.full((h, w, 3), (20, 17, 14), np.uint8)
    for g in np.arange(-half, half + 1, 5):
        cv2.line(im, (0, int(h / 2 - g * ppm)), (w, int(h / 2 - g * ppm)), (36, 32, 28), 1); cv2.line(im, (int(w / 2 + g * ppm), 0), (int(w / 2 + g * ppm), h), (36, 32, 28), 1)
    for P, c, r in layers:
        u = ((P[:, 0] - cxy[0]) * ppm + w / 2).astype(int); v = (h / 2 - (P[:, 1] - cxy[1]) * ppm).astype(int); ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        for a, b in zip(u[ok], v[ok]): cv2.circle(im, (int(a), int(b)), r, c, -1)
    cv2.circle(im, (w // 2, h // 2), 4, (255, 255, 255), -1); return im

def finish(hooks, out_name, title, blurb, legend):
    V.render_video(OUT / out_name, n, title, blurb, legend, hooks, fps=fps, orbit=int(os.environ.get("TG_ORBIT", 36)))

# ======================================================================= KISS-ICP
if KEY == "kiss":
    K = np.load(RUNS / "kiss_r100.npy"); err = np.linalg.norm(K[:, :3, 3] - gp, axis=1); rot = M.rot_error_deg(K, GT); ERRMAX = 5.0
    at = M.ate(K, GT); rp = M.rpe(K, GT, 10); sp_g = np.r_[0, np.linalg.norm(np.diff(gp, axis=0), axis=1)] / 0.1; sp_k = np.r_[0, np.linalg.norm(np.diff(K[:, :3, 3], axis=0), axis=1)] / 0.1
    place = lambda i: sub(scan(i), 4) @ K[i, :3, :3].T + K[i, :3, 3]
    acc = V.AccMap(place, K[:, :3, 3]); fig, axs = V.new_strip(5); ecol = V.color_for(err, ERRMAX)
    def scene(i, S, final):
        j = n - 1 if final else i; M_ = acc.get(j); S.points("map", M_, V.zcolor(M_[:, 2]), 2.0); S.grid(*(gp[j, :2]), half=45)
        e = slice(0, j + 1); S.path("gt", gp[e], [1, 1, 1], 7.0); S.path("est", K[e, :3, 3], ecol[1:j + 1] if j > 0 else ecol[:1], 8.0)
        L = scan(j) @ K[j, :3, :3].T + K[j, :3, 3]; S.points("scan", L, [0.75, 0.95, 1.0], 2.6)
        S.lines("whisker", K[j:j + 1, :3, 3], gp[j:j + 1], [1, 0.3, 0.3], 4.0); S.sphere("m_gt", gp[j], 0.12, (1, 1, 1)); S.sphere("m_est", K[j, :3, 3], 0.2, (0.18, 0.77, 0.71))
        S.frustum("fr_gt", GTC[j], 1.0, [1, 1, 1]); S.frustum("fr_est", cam4(K[j:j + 1])[0], 0.9, [0.18, 0.77, 0.71]); return chase.get(j)
    def charts(i):
        for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
        t = np.arange(i + 1) / fps; a = axs[0]; a.set_title("top-down path (m)", fontsize=9); a.plot(gp[:i + 1, 0], gp[:i + 1, 1], "w", lw=2.4); a.plot(K[:i + 1, 0, 3], K[:i + 1, 1, 3], color="#2ec4b6", lw=1.8); a.set_aspect("equal", adjustable="datalim")
        a.set_xlim(gp[:, 0].min() - 3, gp[:, 0].max() + 3); a.set_ylim(gp[:, 1].min() - 3, gp[:, 1].max() + 3)
        a = axs[1]; a.set_title("position error vs GT (m)", fontsize=9); a.plot(t, err[:i + 1], color="#2ec4b6", lw=2); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0, err.max() * 1.1); a.set_xlabel("t (s)")
        a = axs[2]; a.set_title("rotation error (deg)", fontsize=9); a.plot(t, rot[:i + 1], color="#2ec4b6", lw=2); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0, max(rot.max(), 1) * 1.1); a.set_xlabel("t (s)")
        a = axs[3]; a.set_title("speed (m/s): GT vs KISS", fontsize=9); a.plot(t[1:], sp_g[1:i + 1], "w", lw=2); a.plot(t[1:], sp_k[1:i + 1], color="#2ec4b6", lw=1.2); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0, max(sp_g.max(), sp_k.max()) * 1.1); a.set_xlabel("t (s)")
        a = axs[4]; a.set_title("path length ratio KISS/GT", fontsize=9); a.plot(t[1:], np.cumsum(sp_k[1:i + 1]) / np.maximum(np.cumsum(sp_g[1:i + 1]), 1e-6), color="#2ec4b6", lw=2); a.axhline(1, color="#666", lw=.6); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0.8, 1.6); a.set_xlabel("t (s)")
        for a in axs[1:4]: a.axvline(i / fps, color="#888", lw=.8, ls="--")
        return V.fig_to_bgr(fig)
    hooks = dict(scene=scene, orbit_center=lambda: gp.mean(0), charts=charts, panel_a=project_panel, panel_b=lambda i: bev([(sub(scan(i), 3) @ GT[i, :3, :3].T + GT[i, :3, 3], (60, 60, 255), 2), (sub(scan(i), 3) @ K[i, :3, :3].T + K[i, :3, 3], (110, 255, 90), 2)], gp[i]),
                 label_a=lambda i: "left camera + LiDAR projected with the GT extrinsic (colour = depth 1-31 m)", label_b=lambda i: "bird's-eye: scan placed by GT pose (red) vs by KISS-ICP pose (green)",
                 footer=lambda i: f"map = KISS-ICP's OWN accumulated map · path colour = position error (0-{ERRMAX:.0f} m) · red whisker = error vector to GT",
                 rows=lambda i: [f"position error {err[i]:.2f} m · rotation error {rot[i]:.1f}°", f"speed {sp_k[i]:.2f} m/s (GT {sp_g[i]:.2f})", f"{len(scan(i))} LiDAR points this scan (clipped at 100 m)", "KISS-ICP default range 100 m, voxel 1 m, no deskew (PLYs carry no per-point time)"],
                 card=lambda: [("ATE RMSE, anchored at frame 0", f"{at['anchored']:.2f} m  ({100 * at['anchored'] / M.path_length(GT):.1f}% of path)"), ("ATE RMSE, SE(3)-aligned", f"{at['se3']:.2f} m"), ("Sim(3) scale", f"{at['sim3_scale']:.3f}"), ("path length vs GT", f"{100 * at['path_ratio']:.0f} %"),
                                ("rotation error median / max", f"{np.median(rot):.1f}° / {rot.max():.1f}°"), ("RPE over 1 s", f"{rp['trans_rmse']:.2f} m · {rp['rot_mean_deg']:.1f}°"), ("final drift", f"{at['final_drift']:.2f} m"), ("", ""),
                                ("speed (this machine)", "11 ms/scan"), ("known failure", "max_range 30 / voxel 0.3 m: 45° rotation error"), ("", ""), ("only one 111 m trajectory;", "indicative, not a benchmark")])
    finish(hooks, "baseline_kiss_icp.mp4", "KISS-ICP 1.3.0 — LiDAR odometry on TartanGround P0000", "robust point-to-point ICP against a voxel-hash local map; adaptive correspondence threshold; here without deskew (the PLYs carry no per-point time)",
           [("ground truth", V.WHITE), ("KISS-ICP", "#2ec4b6")])

# ======================================================================= ORB-SLAM3
else:
    fr = []
    for l in open(RUNS / "orb/orb_frames.txt"):
        t = l.split()
        if l[0] == "F": fr.append(dict(state=int(t[2]), nkp=int(t[4]), Tcw=np.vstack([np.array(t[5:17], float).reshape(3, 4), [0, 0, 0, 1]]), kp=[]))
        else: fr[-1]["kp"].append([float(t[1]), float(t[2]), float(t[3]), float(t[4])] + ([float(x) for x in t[5:10]] if t[4] == "1" else [np.nan] * 5))
    for f in fr: f["kp"] = np.array(f["kp"]).reshape(-1, 9)
    ok = np.array([f["state"] == 2 for f in fr]); n_all = seq.n; idx = np.arange(seq.n); runs = [r for r in np.split(idx[ok], np.where(np.diff(idx[ok]) > 1)[0] + 1) if len(r) >= 10]
    Twc = np.array([np.linalg.inv(f["Tcw"]) for f in fr]); seg_of = -np.ones(seq.n, int); AL = {}
    for s_, r in enumerate(runs):
        sc, R, t = M.umeyama(Twc[r, :3, 3], gp[r], True); s1, R1, t1 = M.umeyama(Twc[r, :3, 3], gp[r]); AL[s_] = (R1, t1, sc); seg_of[r] = s_
    P_al = np.full((seq.n, 3), np.nan); err = np.full(seq.n, np.nan)
    for s_, r in enumerate(runs):
        R, t, _ = AL[s_]; P_al[r] = Twc[r, :3, 3] @ R.T + t; err[r] = np.linalg.norm(P_al[r] - gp[r], axis=1)
    seg_stats = []
    for s_, r in enumerate(runs):
        sc = AL[s_][2]; seg_stats.append((int(r[0]), int(r[-1]), len(r), float(np.sqrt((err[r] ** 2).mean())), float(sc)))
    nmaps = len(re.findall(r"New Map created", open(RUNS / "orb/orb.log").read())); mp_n = np.array([(f["kp"][:, 3] == 1).sum() for f in fr]); ERRMAX = 1.0
    def place(i): return np.zeros((0, 3))
    acc = V.AccMap(lambda i: sub(scan(i), 5) @ GT[i, :3, :3].T + GT[i, :3, 3], gp); fig, axs = V.new_strip(5)
    def mappts(i):
        k = fr[i]["kp"]; m = k[:, 3] == 1; s_ = seg_of[i]
        if s_ < 0 or m.sum() == 0: return np.zeros((0, 3))
        R, t, _ = AL[s_]; return k[m, 4:7] @ R.T + t
    mp_hist = {}
    def scene(i, S, final):
        j = n - 1 if final else i; Mp = acc.get(j); S.points("map", Mp, V.zcolor(Mp[:, 2]) * 0.6, 2.0); S.grid(*(gp[j, :2]), half=45); S.path("gt", gp[:j + 1], [1, 1, 1], 7.0)
        for s_, r in enumerate(runs):
            r2 = r[r <= j]
            if len(r2) > 1: S.path(f"seg{s_}", P_al[r2], V.color_for(err[r2[1:]], ERRMAX), 8.0)
        if not final:
            X = mappts(j); S.points("mp", X, [1.0, 0.62, 0.11], 5.5)
            if seg_of[j] >= 0: S.sphere("m_est", P_al[j], 0.2, (1.0, 0.62, 0.11)); S.lines("whisker", P_al[j:j + 1], gp[j:j + 1], [1, 0.3, 0.3], 4.0)
        S.sphere("m_gt", gp[j], 0.12, (1, 1, 1)); S.frustum("fr_gt", GTC[j], 1.0, [1, 1, 1]); return chase.get(j)
    def panel_a(i):
        im = (seq.image(i) * 0.85).astype(np.uint8); k = fr[i]["kp"]
        for u, v, o, h, z in zip(k[:, 0], k[:, 1], k[:, 2], k[:, 3], (fr[i]["Tcw"][:3, :3] @ np.nan_to_num(k[:, 4:7]).T + fr[i]["Tcw"][:3, 3:4])[2]):
            if h == 0: cv2.circle(im, (int(u), int(v)), 1, (110, 110, 110), -1)
        cols = turbo_u8(np.where(k[:, 3] == 1, (fr[i]["Tcw"][:3, :3] @ np.nan_to_num(k[:, 4:7]).T + fr[i]["Tcw"][:3, 3:4])[2], 1) + 1)
        for (u, v, o, h), c in zip(k[:, :4], cols):
            if h == 1: cv2.circle(im, (int(u), int(v)), int(2 + o), (int(c[2]), int(c[1]), int(c[0])), 1, cv2.LINE_AA)
        if fr[i]["state"] != 2: cv2.putText(im, "TRACKING LOST" if fr[i]["state"] == 3 else "NOT INITIALISED", (170, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 40, 255), 4, cv2.LINE_AA)
        return im
    def panel_b(i):
        z = seq.depth(i); im = (V.turbo(np.clip(z / 20, 0, 1))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1]; im[z > 100] = (30, 25, 20); return im
    def charts(i):
        for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
        t = np.arange(i + 1) / fps; a = axs[0]; a.set_title("top-down path (m): GT and aligned segments", fontsize=9); a.plot(gp[:i + 1, 0], gp[:i + 1, 1], "w", lw=2.4)
        for s_, r in enumerate(runs):
            r2 = r[r <= i]
            if len(r2) > 1: a.plot(P_al[r2, 0], P_al[r2, 1], lw=1.8, color="#ff9f1c")
        a.set_aspect("equal", adjustable="datalim"); a.set_xlim(gp[:, 0].min() - 3, gp[:, 0].max() + 3); a.set_ylim(gp[:, 1].min() - 3, gp[:, 1].max() + 3)
        a = axs[1]; a.set_title("tracking state (green OK / red lost)", fontsize=9); a.bar(t, np.ones(i + 1), width=0.1, color=["#2ca02c" if o else "#d62728" for o in ok[:i + 1]]); a.set_xlim(0, (n - 1) / fps); a.set_yticks([]); a.set_xlabel("t (s)")
        a = axs[2]; a.set_title("matched map points", fontsize=9); a.plot(t, mp_n[:i + 1], color="#ff9f1c", lw=1.6); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0, mp_n.max() * 1.1); a.set_xlabel("t (s)")
        a = axs[3]; a.set_title("position error of OK frames after per-segment SE(3) alignment (m)", fontsize=8); a.plot(t, err[:i + 1], ".", ms=3, color="#ff9f1c"); a.set_xlim(0, (n - 1) / fps); a.set_ylim(0, np.nanmax(err) * 1.1); a.set_xlabel("t (s)")
        a = axs[4]; a.set_title("Sim(3) scale per segment (1 = metric)", fontsize=9); done = [x for x in seg_stats if x[1] <= i]; a.bar(range(len(done)), [x[4] for x in done], color=["#2ca02c" if abs(x[4] - 1) < 0.07 else "#d62728" for x in done]); a.axhline(1, color="#666", lw=.6)
        a.set_xlim(-0.6, len(seg_stats) - 0.4); a.set_ylim(0, 1.3); a.set_xlabel("segment")
        return V.fig_to_bgr(fig)
    hooks = dict(scene=scene, orbit_center=lambda: gp.mean(0), charts=charts, panel_a=panel_a, panel_b=panel_b,
                 label_a=lambda i: f"left camera · ORB features (circle size = pyramid level, colour = depth) · {int(mp_n[i])} matched map points", label_b=lambda i: "ground-truth depth (turbo, 0-20 m; sky masked): the scene geometry the SLAM sees",
                 footer=lambda i: "each OK run is a separate ORB map with its own origin: aligned to GT PER SEGMENT (SE(3)) · LiDAR context map placed with GT poses",
                 rows=lambda i: [f"state {'OK' if fr[i]['state'] == 2 else 'LOST' if fr[i]['state'] == 3 else 'not initialised'} · {fr[i]['nkp']} ORB keypoints · {int(mp_n[i])} matched map points", (f"segment {seg_of[i] + 1}/{len(runs)} · position error {err[i]:.2f} m after alignment" if seg_of[i] >= 0 else "no pose this frame"),
                                 f"maps created so far in the log: see result card (total {nmaps})", "stereo b = 0.25 m, 2000 ORB features, ThDepth 60"],
                 card=lambda: [("frames tracked", f"{int(ok.sum())}/{n}  ({100 * ok.mean():.1f} %)"), ("tracking lost", f"{int((np.array([f['state'] for f in fr]) == 3).sum())} frames"), ("maps created (re-initialisations)", f"{nmaps} ({nmaps - 1} after the first)"), ("longest unbroken run", f"{max(len(r) for r in runs)} frames"), ("", "")] +
                                [(f"segment frames {a}-{b} ({c} fr)", f"ATE {e:.2f} m · scale {s:.2f}") for a, b, c, e, s in seg_stats] + [("", ""), ("verdict", "not a continuous pose source on this trajectory")])
    finish(hooks, "baseline_orbslam3.mp4", "ORB-SLAM3 (stereo) on TartanGround P0000", "ORB features + stereo depth + local mapping; tracking is lost repeatedly on this trajectory and the system restarts in new maps (5 re-initialisations)",
           [("ground truth", V.WHITE), ("ORB-SLAM3 (per-segment aligned)", "#ff9f1c")])
