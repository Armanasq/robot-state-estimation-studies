"""FoundationVIO method video on TartanGround P0000 (mono RGB + synthetic IMU).   python3 video_foundationvio.py -> videos/foundationvio.mp4
Reads runs/foundationvio/results/P0000/<latest>/{tum_poses.csv, submap_scales.csv, slam_clouds_downsampled/cloud_<s>_<ns>.ply} (the repo's own outputs).
The estimated world is mapped to the GT frame (frame-0 LiDAR) with a Sim(3) fit on the positions; the scale s is reported (1.0 = metric). Clouds go through the same fit."""
import sys, os, glob, json, re
from pathlib import Path
import numpy as np, cv2
import open3d as o3d
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_metrics as M, tg_video as V

seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); GT = G.rel0(G.T_world_lidar(Twb)); gp = GT[:, :3, 3]
res = sorted(glob.glob(str(ROOT / "runs/foundationvio/results/P0000/*")))[-1]; res = Path(res)
def load_table(f):
    first = open(f).readline(); delim = "," if first.count(",") >= 3 else None
    try: return np.loadtxt(f, delimiter=delim)
    except ValueError: return np.loadtxt(f, delimiter=delim, skiprows=1)
tum = load_table(res / "tum_poses.csv"); ts = tum[:, 0]; ts = ts * (1e-9 if ts.max() > 1e6 else 1.0)
kf = np.rint(ts * T.IMG_HZ).astype(int); keep = (kf >= 0) & (kf < seq.n); tum, ts, kf = tum[keep], ts[keep], kf[keep]; m = len(kf); n = int(os.environ.get("TG_N", m))
pe = tum[:, 1:4]; qe = tum[:, 4:8]; Re = Rot.from_quat(qe).as_matrix(); pg = gp[kf]
s_, R_, t_ = M.umeyama(pe, pg, True); s1, R1, t1 = M.umeyama(pe, pg)             # Sim(3) fit and SE(3) fit (scale fixed to 1)
al = lambda X, s=s_: s * X @ R_.T + t_; P = al(pe); err = np.linalg.norm(P - pg, axis=1); err_se3 = np.linalg.norm(pe @ R1.T + t1 - pg, axis=1)
Test = np.tile(np.eye(4), (m, 1, 1)); Test[:, :3, :3] = R_ @ Re; Test[:, :3, 3] = P                  # estimated IMU(body) pose in the GT frame (axes of the body, not of the LiDAR)
Tl = Test.copy(); Tl[:, :3, :3] = Test[:, :3, :3] @ G.C0.T                                           # -> LiDAR-axes pose for the chase camera / frustum
sp_g = np.r_[0, np.linalg.norm(np.diff(pg, axis=0), axis=1)] / np.maximum(np.r_[1, np.diff(ts)], 1e-6); sp_e = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)] / np.maximum(np.r_[1, np.diff(ts)], 1e-6)
ate = dict(se3=float(np.sqrt((err_se3 ** 2).mean())), sim3=float(np.sqrt((err ** 2).mean())), scale=float(s_), path_ratio=float(np.linalg.norm(np.diff(pe, axis=0), axis=1).sum() / np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()))
cl_dir = res / "slam_clouds_downsampled"; files = {}
for f in glob.glob(str(cl_dir / "cloud_*.ply")):
    a, b = re.search(r"cloud_(\d+)_(\d+)", f).groups(); files[int(a) + int(b) * 1e-9] = f
fts = np.array(sorted(files)); OUT = ROOT / "videos"; OUT.mkdir(exist_ok=True); fig, axs = V.new_strip(5); chase = V.ChaseCam(Tl); ERRMAX = max(1.0, round(float(err.max()), 1))
def cloud(i):
    j = int(np.argmin(np.abs(fts - ts[i]))); 
    if abs(fts[j] - ts[i]) > 0.02: return None, None
    pc = o3d.io.read_point_cloud(files[fts[j]]); X = al(np.asarray(pc.points)); C = np.asarray(pc.colors) if pc.has_colors() else np.tile([0.7, 0.7, 0.7], (len(X), 1)); return X, C
class ColorAcc:
    def __init__(self): self.P, self.C, self.i = np.zeros((0, 3)), np.zeros((0, 3)), -1
    def get(self, i):
        while self.i < i:
            self.i += 1; X, C = cloud(self.i)
            if X is None: continue
            P = np.vstack([self.P, X]); Cc = np.vstack([self.C, C]); _, first = np.unique(np.floor(P / 0.12).astype(np.int64), axis=0, return_index=True); P, Cc = P[first], Cc[first]
            keep = np.linalg.norm(P[:, :2] - Tl[self.i, :2, 3], axis=1) < 45; self.P, self.C = P[keep], Cc[keep]
        return self.P, self.C
acc = ColorAcc(); ecol = V.color_for(err, ERRMAX)
sc_file = res / "submap_scales.csv"; scales = load_table(sc_file) if sc_file.exists() else None
def scene(i, S, final):
    j = n - 1 if final else i; X, C = acc.get(j); S.points("cloud", X, np.clip(C * 0.95, 0, 1), 2.4); S.grid(*Tl[j, :2, 3], half=40, z=gp[j, 2] - 1.19)
    S.path("gt", gp[:j + 1], [1, 1, 1], 7.0); S.path("est", P[:j + 1], ecol[1:j + 1] if j > 0 else ecol[:1], 8.0); S.sphere("mg", gp[j], 0.12, (1, 1, 1)); S.sphere("me", P[j], 0.2, (0.9, 0.4, 0.9)); S.lines("wh", P[j:j + 1], pg[j:j + 1], [1, 0.3, 0.3], 4.0)
    cam = np.tile(np.eye(4), (1, 1, 1))[0]; cam[:3, :3] = Test[j, :3, :3] @ G.R_CB.T; cam[:3, 3] = P[j]; S.frustum("fe", cam, 1.0, [0.9, 0.4, 0.9]); S.frustum("fg", np.concatenate([np.concatenate([GT[kf[j], :3, :3] @ T.R_CAM_LIDAR.T, gp[kf[j]][:, None]], 1), [[0, 0, 0, 1]]]), 1.0, [1, 1, 1]); return chase.get(j)
def panel_b(i): z = seq.depth(kf[i]); im = (V.turbo(np.clip(z / 20, 0, 1))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1]; im[z > 100] = (30, 25, 20); return im
def charts(i):
    for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
    t = ts[:i + 1] - ts[0]; tt_ = ts[-1] - ts[0]; a = axs[0]; a.set_title("top-down path (m)", fontsize=9); a.plot(pg[:i + 1, 0], pg[:i + 1, 1], "w", lw=2.4); a.plot(P[:i + 1, 0], P[:i + 1, 1], color="#d36cd3", lw=1.8); a.set_aspect("equal", adjustable="datalim"); a.set_xlim(pg[:, 0].min() - 3, pg[:, 0].max() + 3); a.set_ylim(pg[:, 1].min() - 3, pg[:, 1].max() + 3)
    a = axs[1]; a.set_title("position error after Sim(3) fit (m)", fontsize=9); a.plot(t, err[:i + 1], color="#d36cd3", lw=2); a.plot(t, err_se3[:i + 1], color="#888", lw=1, label="SE(3) fit (scale 1)"); a.legend(fontsize=7, loc="upper left", facecolor="#161a22", edgecolor="#333"); a.set_xlim(0, tt_); a.set_ylim(0, max(err_se3.max(), err.max()) * 1.1); a.set_xlabel("t (s)")
    a = axs[2]; a.set_title("speed (m/s): GT vs FoundationVIO", fontsize=9); a.plot(t[1:], sp_g[1:i + 1], "w", lw=2); a.plot(t[1:], sp_e[1:i + 1], color="#d36cd3", lw=1.2); a.set_xlim(0, tt_); a.set_ylim(0, max(sp_g.max(), sp_e.max()) * 1.1); a.set_xlabel("t (s)")
    a = axs[3]; a.set_title("path length ratio est/GT", fontsize=9); a.plot(t[1:], np.cumsum(sp_e[1:i + 1] * np.maximum(np.diff(ts[:i + 1]), 1e-6)) / np.maximum(np.cumsum(sp_g[1:i + 1] * np.maximum(np.diff(ts[:i + 1]), 1e-6)), 1e-6), color="#d36cd3", lw=2); a.axhline(1, color="#666", lw=.6); a.set_xlim(0, tt_); a.set_ylim(0.5, 1.5); a.set_xlabel("t (s)")
    a = axs[4]; a.set_title("per-submap scale (repo output)" if scales is not None else "orientation error (deg)", fontsize=9)
    if scales is not None and scales.ndim == 2 and scales.shape[1] >= 2: a.plot(scales[:, 0] if scales.shape[1] == 2 else scales[:, -1], ".-", color="#d36cd3")
    else: a.plot(t, M.rot_error_deg(Test[:i + 1], np.concatenate([Twb[kf[:i + 1]]])), color="#d36cd3")
    a.set_xlabel("submap" if scales is not None else "t (s)"); a.axvline(0, color="#000", lw=0); a.axvline(i / max(n, 1) * (len(scales) if scales is not None else 0), color="#888", lw=.8, ls="--") if scales is not None else None
    return V.fig_to_bgr(fig)
met = json.load(open(ROOT / "runs/foundationvio/metrics.json")) if (ROOT / "runs/foundationvio/metrics.json").exists() else {}
hooks = dict(time_of=lambda i: ts[i] - ts[0], scene=scene, orbit_center=lambda: pg.mean(0), charts=charts, panel_a=lambda i: seq.image(kf[i]), panel_b=panel_b,
             label_a=lambda i: "left camera (monocular input, 5 Hz)", label_b=lambda i: "ground-truth depth (turbo 0-20 m): geometry the foundation model must recover",
             footer=lambda i: f"FoundationVIO's own coloured clouds, Sim(3)-fitted to GT (scale s = {ate['scale']:.3f}) · path colour = position error (0-{ERRMAX:.1f} m)",
             rows=lambda i: [f"image {kf[i]} · position error {err[i]:.2f} m (SE(3) fit {err_se3[i]:.2f} m)", f"est. speed {sp_e[i]:.2f} m/s (GT {sp_g[i]:.2f})", "IMU: synthetic and noise-free (derived from GT), see 00_data_audit", "DA3 + VGGT-Omega frontends, SALAD loop closure, factor graph with IMU preintegration"],
             card=lambda: [("ATE RMSE, SE(3) fit (scale = 1)", f"{ate['se3']:.2f} m  ({100 * ate['se3'] / M.path_length(GT):.1f}% of path)"), ("ATE RMSE, Sim(3) fit", f"{ate['sim3']:.2f} m"), ("Sim(3) scale (1 = metric)", f"{ate['scale']:.3f}"), ("path length vs GT", f"{100 * ate['path_ratio']:.0f} %"),
                           ("frames processed", f"{m} of 295 (5 Hz)"), ("", ""), ("IMU", "synthetic, noise-free gyro, spiky accelerometer"), ("hypothesis H1", f"|scale-1| < 0.05 and ATE < 2% of path: {'HOLDS' if (abs(ate['scale'] - 1) < 0.05 and ate['se3'] < 0.02 * M.path_length(GT)) else 'REFUTED'}")] + [(k, str(v)) for k, v in list(met.items())[:4]])
V.render_video(OUT / "foundationvio.mp4", n, "FoundationVIO — visual-inertial SLAM with geometric foundation models on TartanGround", "monocular RGB + IMU preintegration + DA3/VGGT-Omega dense predictions in a factor graph; run on the 5 Hz left camera and the 100 Hz synthetic IMU", [("ground truth", V.WHITE), ("FoundationVIO", "#d36cd3")], hooks, fps=10.0, orbit=int(os.environ.get("TG_ORBIT", 36)))
