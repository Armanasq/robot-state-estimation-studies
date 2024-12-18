"""FoundationVIO research videos (bespoke).   python3 fvio_videos.py <demo|gt_comparison|ablation|failure_cases>  -> deliverables/<name>.mp4
demo: metric-scale recovery (3D reconstruction growing, per-batch scale, IMU excitation, factor-graph schematic drawn from the logged factor counts / loop closures).
gt_comparison: SE(3)-aligned estimate vs GT (orientation triads, error colouring) + reconstruction error heat map against the OFFICIAL reference cloud.
ablation: with / without the inertial contribution (+ consumer-grade IMU), then reconstruction before vs after inertial fusion.  failure_cases: the worst scale batches and why."""
import sys, os, glob, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_data as T, tg_geom as G, tg_video as V, tg_gt, fvio_analysis as A
from PIL import Image, ImageDraw
NAME = sys.argv[1] if len(sys.argv) > 1 else "demo"; DEL = Path(__file__).resolve().parent / "deliverables"; W, H = 1920, 1080; F, FB = V.F, V.FB
seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); P_w = Twb[:, :3, 3]; R_w = Twb[:, :3, :3]; imu = seq.imu(); ref = tg_gt.reference(12.0, "world"); tree = cKDTree(ref); D = np.array([1, -1, -1.0])
bt = pd.read_csv(DEL / "per_batch.csv"); met = pd.read_csv(DEL / "metrics.csv").set_index("run"); RUNS = A.RUNS
runs = {}
for nm in A.NAMES:
    r = A.load_run(nm)
    if r is not None: m, al = A.metrics_for(r); runs[nm] = dict(r=r, m=m, al=al)
COL = {"slam": "#4ade80", "odom": "#a3e635", "noimu_slam": "#f87171", "noimu_odom": "#fb923c", "consumer_odom": "#60a5fa"}
plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8, "grid.color": "#2a2e38"})
def txt(cv, items):
    pil = Image.fromarray(cv[:, :, ::-1]); d = ImageDraw.Draw(pil)
    for (x, y, s, f, c) in items: d.text((x, y), s, font=f, fill=c)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
def blank(title, sub): cv = np.full((H, W, 3), (14, 12, 10), np.uint8); cv[:70] = (8, 9, 14); return cv, [(20, 8, title, FB[24], (240, 240, 240)), (20, 44, sub, F[13], (160, 165, 175))]
def put(cv, im, x, y): im = cv2.resize(im, None, fx=1, fy=1) if im.shape[0] + y <= H and im.shape[1] + x <= W else im[:H - y, :W - x]; cv[y:y + im.shape[0], x:x + im.shape[1]] = im
def vw_open(name): tmp = DEL / f"{name}.tmp.mp4"; return tmp, cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
def vw_close(name, tmp, vw):
    vw.release(); out = DEL / f"{name}.mp4"; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", str(out)], check=True); tmp.unlink(); print("wrote", out, flush=True)
def clouds_of(run):
    import open3d as o3d; r = runs[run]["r"]; al = runs[run]["al"]; fs = {int(round(float(Path(f).stem.split("_")[1]) + float(Path(f).stem.split("_")[2]) * 1e-9 + 0.0, 1) * 10): f for f in glob.glob(str(r["dir"] / "slam_clouds_downsampled/cloud_*.ply"))}
    return fs, al
class CloudAcc:
    def __init__(self, run, color="rgb"):
        self.fs, self.al = clouds_of(run); self.mode, self.P, self.C, self.i, self.run = color, np.zeros((0, 3)), np.zeros((0, 3)), -1, run; self.keys = {k: f for k, f in self.fs.items()}
    def add(self, k):
        import open3d as o3d; f = self.keys.get(int(k))
        if f is None: return
        pc = o3d.io.read_point_cloud(f); X = np.asarray(pc.points) @ self.al["R"].T + self.al["t"]; C = np.asarray(pc.colors) if pc.has_colors() else np.full((len(X), 3), .7)
        if self.mode == "dist": d = tree.query(X)[0]; C = V.turbo(np.clip(d / 0.5, 0, 1))[:, :3]
        P = np.vstack([self.P, X]); Cc = np.vstack([self.C, C]); _, u = np.unique(np.floor(P / 0.15).astype(np.int64), axis=0, return_index=True); self.P, self.C = P[u], Cc[u]
def disp(X): return np.asarray(X) * D
def imu_win(t0, t1): return imu["gyro"][int(t0 * 100):int(t1 * 100)], imu["acc_nograv_body"][int(t0 * 100):int(t1 * 100)]
main = runs["slam"]; r0 = main["r"]; al0 = main["al"]; n = len(r0["k"]); ts = r0["ts"]; kf = r0["k"]
S3 = V.Scene3D()
def render_scene(P_gt, P_est, err, cloud, ccol, eye, ctr, extra=None, ptsize=2.4):
    S3.clear(); S3.points("cloud", disp(cloud), ccol, ptsize); S3.path("gt", disp(P_gt), [1, 1, 1], 7.0)
    if len(P_est) > 1: S3.path("est", disp(P_est), V.color_for(err[1:], 3.0), 8.0)
    if extra: extra(S3)
    return S3.render(eye, ctr)
centre = disp(P_w[kf].mean(0))
def cam_at(a): return V.orbit_cam(centre, a, dist=24.0, elev=35.0)
def graph_axes(ax, t_now):
    g = pd.read_csv(RUNS / "slam/graph_events.csv"); lc = pd.read_csv(RUNS / "slam/lc_events.csv"); ax.clear(); ax.set_xlim(0, ts[-1]); ax.set_ylim(-1.2, 1.6); ax.set_yticks([]); ax.set_xlabel("time (s)"); ax.grid(alpha=.3)
    ti = ts[ts <= t_now]; ax.plot(ti, np.zeros(len(ti)), "o", ms=2.5, color="#ddd")
    for b in g.itertuples():
        if b.t_end <= t_now:
            ax.add_patch(plt.Rectangle((b.t_start, -0.25), b.t_end - b.t_start, 0.5, fc="none", ec="#fb923c", lw=.8)); ax.plot([b.t_end, b.t_end], [-0.9, 0.9], color="#fb923c", lw=1.2) if b.batch < len(g) - 1 else None
    for a, b in zip(ti[:-1], ti[1:]): ax.plot([a, b], [-0.45, -0.45], color="#60a5fa", lw=1.4)
    for l in lc.itertuples():
        if l.t_query <= t_now and l.applied: tm = (l.t_query + l.t_match) / 2; xs = np.linspace(l.t_match, l.t_query, 40); ax.plot(xs, 0.3 + 1.0 * np.sin(np.pi * (xs - l.t_match) / (l.t_query - l.t_match)), color="#f87171", lw=1.2)
    nimu = int(g[g.t_end <= t_now].n_imu_factors.sum()); nvis = int(g[g.t_end <= t_now].n_visual_factors.sum()); nss = int(g[g.t_end <= t_now].n_scale_scale_factors.sum()); nlc = int(((lc.t_query <= t_now) & lc.applied).sum())
    ax.set_title(f"factor graph (schematic from logged events): {nimu} IMU preintegration (blue), {nvis} visual GFM, {nss} scale-scale (orange), {nlc} loop closures (red)", fontsize=8)

# ======================================================================== demo
if NAME == "demo":
    tmp, vw = vw_open("demo"); acc = CloudAcc("slam"); figR = plt.figure(figsize=(8.2, 3.4), dpi=100); aR = figR.add_axes((0.1, 0.18, 0.86, 0.68)); figB = plt.figure(figsize=(19.2, 3.6), dpi=100)
    bI = figB.add_axes((0.04, 0.2, 0.2, 0.68)); bG = figB.add_axes((0.30, 0.2, 0.42, 0.68)); bE = figB.add_axes((0.78, 0.2, 0.2, 0.68)); b1 = bt[bt.run == "slam"]; tm = 0.5 * (b1.t_start + b1.t_end); t0 = time.time()
    for i in range(n):
        acc.add(kf[i]); k = kf[i]; tn = ts[i]; P_e = al0["pa"][:i + 1]; err = al0["err"][:i + 1]; eye, ctr = cam_at(30 + 0.5 * i)
        img3 = render_scene(P_w[kf[:i + 1]], P_e, err, acc.P if len(acc.P) else np.zeros((1, 3)), np.clip(acc.C * 0.95, 0, 1) if len(acc.C) else np.ones((1, 3)), eye, ctr)
        cv, items = blank("FoundationVIO — recovering metric scale from IMU + geometric foundation models", f"TartanGround P0000 · monocular RGB 5 Hz + synthetic IMU 100 Hz · estimate SE(3)-aligned to ground truth (scale NOT absorbed) · t = {tn:.1f} s")
        put(cv, cv2.resize(img3, (1100, 650)), 0, 70); put(cv, cv2.resize(seq.image(k), (300, 300)), 1100, 80)
        aR.clear(); aR.grid(alpha=.3); done = b1[b1.t_end <= tn]; aR.bar(0.5 * (done.t_start + done.t_end), done.scale_ratio, width=1.4, color=["#4ade80" if abs(x - 1) < .25 else "#f87171" for x in done.scale_ratio]); aR.axhline(1, color="w", lw=.8, ls="--"); aR.set_xlim(0, ts[-1]); aR.set_ylim(0, 2.0)
        aR.set_title("metric scale per batch: estimated / true step length (1 = metric)", fontsize=9); aR.set_xlabel("time (s)"); put(cv, V.fig_to_bgr(figR), 1100, 380) if False else None
        fR = np.asarray(figR.canvas.buffer_rgba()) if False else None; figR.canvas.draw(); put(cv, cv2.cvtColor(np.asarray(figR.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)[:340], 1100, 385)
        for a in (bI, bE): a.clear(); a.grid(alpha=.3)
        g_, a_ = imu_win(0, ts[-1]); tt = np.arange(len(g_)) / 100.0; bI.plot(tt[:int(tn * 100)], g_[:int(tn * 100), 2], color="#60a5fa", lw=.7, label="yaw rate (rad/s)"); bI.plot(tt[:int(tn * 100)], np.linalg.norm(a_, axis=1)[:int(tn * 100)] / 10, color="#fb923c", lw=.6, label="|a|/10 (m/s^2)"); bI.set_xlim(0, ts[-1]); bI.set_ylim(-1.5, 4); bI.legend(fontsize=6, loc="upper right"); bI.set_title("IMU: motion excitation", fontsize=9)
        bE.plot(ts[:i + 1], al0["err"][:i + 1], color="#4ade80", lw=1.4, label="position (m)"); bE.plot(ts[:i + 1], al0["rot"][:i + 1] / 10, color="#fb923c", lw=1.2, label="orientation (deg/10)"); bE.set_xlim(0, ts[-1]); bE.set_ylim(0, max(al0["err"].max(), al0["rot"].max() / 10) * 1.1); bE.legend(fontsize=6); bE.set_title("error vs GT (SE(3) fit)", fontsize=9); graph_axes(bG, tn)
        put(cv, V.fig_to_bgr(figB), 0, 720)
        items += [(1420, 85, f"image {k}", F[13], (220, 220, 220)), (1420, 120, f"position error {al0['err'][i]:.2f} m", FB[15], (74, 222, 128)), (1420, 150, f"orientation error {al0['rot'][i]:.1f} deg", FB[15], (251, 146, 60)), (1420, 190, f"path so far est/GT: {np.linalg.norm(np.diff(al0['pa'][:i + 1], axis=0), axis=1).sum() / max(np.linalg.norm(np.diff(P_w[kf[:i + 1]], axis=0), axis=1).sum(), 1e-6):.2f}", F[15], (230, 230, 230))]
        vw.write(txt(cv, items))
        if i % 40 == 0: print(f"demo {i}/{n} {time.time() - t0:.0f}s", flush=True)
    vw_close("demo", tmp, vw)

def triad(S, name, p, R, col, L=1.0):
    A_, B_ = [], []
    for j in range(3): A_.append(p); B_.append(p + R[:, j] * L)
    S.lines(name, disp(np.array(A_)), disp(np.array(B_)), col, 4.0)
class CloudDist(CloudAcc):
    def __init__(self, run): super().__init__(run, "dist"); self.fd = {}
    def add(self, k):
        import open3d as o3d; f = self.keys.get(int(k))
        if f is None: return
        pc = o3d.io.read_point_cloud(f); X = np.asarray(pc.points) @ self.al["R"].T + self.al["t"]; d = tree.query(X)[0]; self.fd[int(k)] = float(np.median(d)); C = V.turbo(np.clip(d / 0.5, 0, 1))[:, :3]
        P = np.vstack([self.P, X]); Cc = np.vstack([self.C, C]); _, u = np.unique(np.floor(P / 0.15).astype(np.int64), axis=0, return_index=True); self.P, self.C = P[u], Cc[u]

# ======================================================================== gt_comparison
if NAME == "gt_comparison":
    tmp, vw = vw_open("gt_comparison"); acc = CloudDist("slam"); figB = plt.figure(figsize=(19.2, 3.6), dpi=100); a1 = figB.add_axes((0.04, 0.2, 0.28, 0.68)); a2 = figB.add_axes((0.37, 0.2, 0.28, 0.68)); a3 = figB.add_axes((0.70, 0.2, 0.28, 0.68)); t0 = time.time()
    for i in range(n):
        acc.add(kf[i]); k = kf[i]; Re = al0["R"] @ r0["R"][i]
        def extra(S):
            triad(S, "tg", P_w[k], R_w[k], [1, 1, 1]); triad(S, "te", al0["pa"][i], Re, [0.3, 0.9, 0.4]); S.lines("wh", disp(al0["pa"][i:i + 1]), disp(P_w[k:k + 1]), [1, .3, .3], 4.0)
        img3 = render_scene(P_w[kf[:i + 1]], al0["pa"][:i + 1], al0["err"][:i + 1], acc.P if len(acc.P) else np.zeros((1, 3)), acc.C if len(acc.C) else np.ones((1, 3)), *cam_at(30 + 0.5 * i), extra=extra)
        cv, items = blank("FoundationVIO vs ground truth — SE(3)-aligned trajectory, orientation and reconstruction error", "white = ground truth (provided poses) · green = estimate · triads = body axes · cloud colour = distance to the OFFICIAL reference cloud (blue 0 m, red 0.5 m)")
        put(cv, cv2.resize(img3, (1100, 650)), 0, 70); put(cv, cv2.resize(seq.image(k), (400, 400)), 1130, 80); z = seq.depth(k); dd = (V.turbo(np.clip(z / 20, 0, 1))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1]; dd[z > 100] = (30, 25, 20); put(cv, cv2.resize(dd, (400, 400)), 1520, 80)
        items += [(1130, 484, "left camera (input)", F[13], (220, 220, 220)), (1520, 484, "ground-truth depth (provided)", F[13], (220, 220, 220)), (1130, 520, f"t = {ts[i]:.1f} s · image {k}", FB[18], (255, 255, 255)),
                  (1130, 560, f"position error {al0['err'][i]:.2f} m (SE(3) fit, scale not absorbed)", F[15], (74, 222, 128)), (1130, 590, f"orientation error {al0['rot'][i]:.1f} deg", F[15], (251, 146, 60)), (1130, 620, f"scale (Sim(3) fit of the full run): {main['m']['scale_sim3']:.2f}", F[15], (230, 230, 230)),
                  (1130, 650, f"reconstruction: median distance of this frame's cloud to the reference {acc.fd.get(int(k), float('nan')):.2f} m", F[15], (230, 230, 230)), (1130, 690, "GT provenance: poses and reference cloud PROVIDED; estimate is never used as GT", F[13], (160, 165, 175))]
        for a in (a1, a2, a3): a.clear(); a.grid(alpha=.3)
        a1.plot(ts[:i + 1], al0["err"][:i + 1], color="#4ade80"); a1.set_xlim(0, ts[-1]); a1.set_ylim(0, al0["err"].max() * 1.1); a1.set_title("position error (m)", fontsize=9)
        a2.plot(ts[:i + 1], al0["rot"][:i + 1], color="#fb923c"); a2.set_xlim(0, ts[-1]); a2.set_ylim(0, al0["rot"].max() * 1.1); a2.set_title("orientation error (deg)", fontsize=9)
        ks = sorted(acc.fd); a3.plot(ts[:len(ks)], [acc.fd[q] for q in ks], color="#60a5fa"); a3.set_xlim(0, ts[-1]); a3.set_ylim(0, 1.2); a3.set_title("reconstruction: per-frame median distance to the reference (m)", fontsize=9)
        put(cv, V.fig_to_bgr(figB), 0, 720); vw.write(txt(cv, items))
        if i % 40 == 0: print(f"gt {i}/{n} {time.time() - t0:.0f}s", flush=True)
    vw_close("gt_comparison", tmp, vw)

# ======================================================================== ablation
if NAME == "ablation":
    show = [r for r in ("slam", "noimu_slam", "consumer_odom", "odom") if r in runs][:4]; tmp, vw = vw_open("ablation"); t0 = time.time()
    figT = plt.figure(figsize=(19.2, 4.6), dpi=100); axT = [figT.add_axes((0.02 + 0.245 * j, 0.1, 0.225, 0.78)) for j in range(len(show))]; figB = plt.figure(figsize=(19.2, 3.1), dpi=100); b1 = figB.add_axes((0.04, 0.2, 0.28, 0.65)); b2 = figB.add_axes((0.37, 0.2, 0.28, 0.65)); b3 = figB.add_axes((0.70, 0.2, 0.28, 0.65))
    for i in range(n):
        cv, items = blank("Ablation — what the inertial contribution buys (SE(3) alignment, scale not absorbed)", "same images, same model; the IMU factors are removed or corrupted · estimate (colour) vs ground truth (white)")
        for a, run in zip(axT, show):
            a.clear(); R_ = runs[run]; pe = R_["al"]["pa"]; kk = R_["r"]["k"]; m_ = min(i, len(pe) - 1); a.plot(P_w[kk, 0], P_w[kk, 1], color="#555", lw=1); a.plot(P_w[kk[:m_ + 1], 0], P_w[kk[:m_ + 1], 1], "w", lw=2); a.plot(pe[:m_ + 1, 0], pe[:m_ + 1, 1], color=COL[run], lw=1.8); a.set_aspect("equal"); a.axis("off")
            a.set_title(f"{run}\nATE {R_['m']['ate_se3_rmse']:.1f} m · scale {R_['m']['scale_sim3']:.2f} · path ratio {R_['m']['path_ratio']:.2f}", fontsize=9, color=COL[run])
        put(cv, V.fig_to_bgr(figT)[:, :], 0, 80); tn = ts[min(i, n - 1)]
        for a in (b1, b2, b3): a.clear(); a.grid(alpha=.3)
        for run in show:
            d = bt[(bt.run == run) & (bt.t_end <= tn)]; b1.plot(0.5 * (d.t_start + d.t_end), d.scale_ratio, "o-", ms=3, lw=1.2, color=COL[run], label=run)
            e = pd.read_csv(DEL / "per_frame.csv"); e = e[(e.run == run) & (e.t <= tn)]; b2.plot(e.t, e.pos_err, color=COL[run], lw=1.2); b3.plot(e.t, e.rot_err, color=COL[run], lw=1.2)
        b1.axhline(1, color="w", lw=.7, ls="--"); b1.set_xlim(0, ts[-1]); b1.set_ylim(0, 3); b1.set_title("estimated / true step length per batch (1 = metric)", fontsize=9); b1.legend(fontsize=6, loc="upper right"); b2.set_xlim(0, ts[-1]); b2.set_ylim(0, 8); b2.set_title("position error, SE(3) fit (m)", fontsize=9); b3.set_xlim(0, ts[-1]); b3.set_ylim(0, 60); b3.set_title("orientation error (deg)", fontsize=9)
        put(cv, V.fig_to_bgr(figB)[:, :], 0, 700 + 120 - 120 + 0) if False else None; put(cv, V.fig_to_bgr(figB), 0, 700 + 0 + 280 - 280 + 0)
        vw.write(txt(cv, items))
        if i % 40 == 0: print(f"abl {i}/{n} {time.time() - t0:.0f}s", flush=True)
    # ---- before vs after inertial fusion
    import fvio_analysis as AA; S_a, S_b = V.Scene3D(), V.Scene3D(); files = sorted(glob.glob(str(RUNS / "slam/before_after/batch_*.npz"))); fig_ = None
    from tg_metrics import umeyama
    for bi, f in enumerate(files):
        z = np.load(f); after = z["after_world_m"] @ al0["R"].T + al0["t"]; Tl = z["T_local_bodies_model_units"]; pl = Tl[:, :3, 3]; k0 = int(round(z["t_ns"][0] / 1e9 * 10)); pg = P_w[np.clip(k0 + 2 * np.arange(len(pl)), 0, seq.n - 1)]
        s_, R_, t_ = umeyama(pl, pg); before = z["raw_model_units"] @ R_.T + t_; sub = np.arange(0, len(after), 4); db = tree.query(before[sub])[0]; da = tree.query(after[sub])[0]; c = pg.mean(0)
        for fr in range(25):
            cv, items = blank("Reconstruction before vs after inertial fusion (one batch of 10 images)", f"batch {bi + 1}/{len(files)} · cloud colour = distance to the OFFICIAL reference (blue 0 m, red 0.5 m) · model scale = {float(z['scale_model_units_per_m']):.2f} model units per metre")
            for S_, X_, d_, x0, lab in ((S_a, before, db, 0, "BEFORE fusion: foundation-model units, rigid fit to GT positions only"), (S_b, after, da, 960, "AFTER inertial fusion: metric cloud from the factor graph")):
                S_.clear(); S_.points("c", disp(X_[sub]), V.turbo(np.clip(d_ / 0.5, 0, 1))[:, :3], 2.6); S_.path("gt", disp(pg), [1, 1, 1], 6.0); put(cv, cv2.resize(S_.render(*V.orbit_cam(disp(c), 20 + 4 * fr, dist=14.0, elev=30.0)), (940, 700)), x0, 90)
            items += [(20, 794, "BEFORE: foundation-model units, rigidly fitted to GT positions (no scale correction)", FB[15], (248, 113, 113)), (980, 794, "AFTER: metric cloud from the factor graph", FB[15], (74, 222, 128)),
                      (20, 830, f"median distance to reference {np.median(db):.2f} m · {100 * (db < .1).mean():.0f}% of points within 10 cm", F[18], (235, 235, 235)), (980, 830, f"median distance to reference {np.median(da):.2f} m · {100 * (da < .1).mean():.0f}% of points within 10 cm", F[18], (235, 235, 235)),
                      (20, 900, "the model predicts geometry in its own units; the IMU + scale factors fix the metric size and make the batches consistent", F[15], (200, 205, 215))]
            vw.write(txt(cv, items))
    vw_close("ablation", tmp, vw)

# ======================================================================== failure_cases
if NAME == "failure_cases":
    b1 = bt[bt.run == "slam"].copy(); b1["dev"] = np.abs(b1.scale_ratio - 1); g = pd.read_csv(RUNS / "slam/graph_events.csv").set_index("batch")
    cases = list(b1.sort_values("scale_ratio").batch.iloc[:2]) + list(b1.sort_values("scale_ratio", ascending=False).batch.iloc[:2]); tmp, vw = vw_open("failure_cases"); t0 = time.time()
    fig = plt.figure(figsize=(19.2, 4.6), dpi=100); aT = fig.add_axes((0.03, 0.12, 0.2, 0.74)); aI = fig.add_axes((0.30, 0.12, 0.30, 0.74)); aS = fig.add_axes((0.68, 0.12, 0.30, 0.74))
    for ci, bid in enumerate(cases):
        r = b1[b1.batch == bid].iloc[0]; f0, f1 = 2 * int(pd.read_csv(RUNS / "slam/scale_over_time.csv").set_index("batch").loc[bid, "first_img"]), 2 * int(pd.read_csv(RUNS / "slam/scale_over_time.csv").set_index("batch").loc[bid, "last_img"])
        gyr, accb = imu_win(r.t_start, r.t_end); tt = r.t_start + np.arange(len(gyr)) / 100.0; kind = "UNDER-estimated" if r.scale_ratio < 1 else "OVER-estimated"
        for f in range(70):
            cv, items = blank("Failure cases — batches where the metric scale is most wrong", f"case {ci + 1}/{len(cases)} · batch {int(bid)} (t = {r.t_start:.1f}-{r.t_end:.1f} s) · metric step {kind}: estimated {r.fused_m:.2f} m vs true {r.gt_m:.2f} m (ratio {r.scale_ratio:.2f})")
            for j, kk in enumerate(np.linspace(f0, f1, 5).astype(int)): put(cv, cv2.resize(seq.image(int(kk)), (300, 300)), 20 + 310 * j, 85)
            for a in (aT, aI, aS): a.clear(); a.grid(alpha=.3)
            sel = np.arange(max(f0 - 20, 0), min(f1 + 21, seq.n)); aT.plot(P_w[sel, 0], P_w[sel, 1], color="#666", lw=1); aT.plot(P_w[f0:f1 + 1, 0], P_w[f0:f1 + 1, 1], "w", lw=2.2); aT.set_aspect("equal"); aT.set_title("true path (white = this batch)", fontsize=9)
            e1 = np.interp(np.arange(f0, f1 + 1) / 10, ts, al0["pa"][:, 0]); e2 = np.interp(np.arange(f0, f1 + 1) / 10, ts, al0["pa"][:, 1]); aT.plot(e1, e2, color="#f87171", lw=1.6)
            aI.plot(tt, gyr[:, 2], color="#60a5fa", lw=.9, label="yaw rate (rad/s)"); aI.plot(tt, np.linalg.norm(accb, axis=1) / 10, color="#fb923c", lw=.9, label="|a|/10"); aI.legend(fontsize=7); aI.set_title("IMU during the batch: motion excitation", fontsize=9)
            aS.bar([0, 1, 2], [r.gt_m, r.fused_m, r.gt_m * r.scale_ratio], color=["#fff", "#f87171", "#888"][:3]); aS.set_xticks([0, 1]); aS.set_xticklabels(["true step (m)", "estimated step (m)"]); aS.set_title("metric displacement over the batch", fontsize=9); aS.set_xlim(-0.6, 1.6)
            put(cv, V.fig_to_bgr(fig), 0, 400)
            lo = b1.acc_std.quantile(0.25); hi = b1.acc_std.quantile(0.75); exc = "LOW IMU excitation" if r.acc_std < lo else "HIGH IMU excitation" if r.acc_std > hi else "typical excitation"
            items += [(20, 400 + 0, "", F[13], (0, 0, 0)), (20, 880, f"true speed {r.speed_gt:.2f} m/s · IMU |a| std {r.acc_std:.2f} m/s^2 ({exc}) · mean |yaw rate| {r.gyro_mean:.2f} rad/s · model scale {r.b2m_scale:.2f}", FB[15], (255, 200, 80)),
                      (20, 915, f"factors in this batch: {int(g.loc[bid, 'n_imu_factors'])} IMU, {int(g.loc[bid, 'n_visual_factors'])} visual, {int(g.loc[bid, 'n_scale_scale_factors'])} scale-scale, {int(g.loc[bid, 'n_loop_closure_factors'])} loop-closure", F[15], (220, 220, 220)),
                      (20, 955, "Interpretation is limited to this single sequence: the IMU is synthetic (noise-free gyro, spiky accelerometer) so excitation and scale error are only indicative.", F[13], (160, 165, 175))]
            vw.write(txt(cv, items))
        print(f"case {ci + 1}/{len(cases)} {time.time() - t0:.0f}s", flush=True)
    fig5 = cv2.imread(str(DEL / "figures/fig5_excitation_vs_scale_error.png")); fig3 = cv2.imread(str(DEL / "figures/fig3_scale_and_excitation.png"))
    for f in range(80):
        cv, items = blank("Failure cases — summary", "per-batch metric scale error and motion excitation (full run, SE(3) evaluation)")
        put(cv, cv2.resize(fig3, (1100, int(1100 * fig3.shape[0] / fig3.shape[1]))), 20, 100); put(cv, cv2.resize(fig5, (1100, int(1100 * fig5.shape[0] / fig5.shape[1]))), 20, 520)
        items += [(1180, 120, f"batches: {len(b1)} · median estimated/true step length {b1.scale_ratio.median():.2f}", FB[15], (255, 255, 255)), (1180, 160, f"worst under-estimates: {', '.join(f'{x:.2f}' for x in b1.scale_ratio.nsmallest(3))}", F[15], (220, 220, 220)), (1180, 190, f"worst over-estimates: {', '.join(f'{x:.2f}' for x in b1.scale_ratio.nlargest(3))}", F[15], (220, 220, 220)),
                  (1180, 240, "Metric scale is systematically under-estimated early in the run;", F[15], (255, 200, 80)), (1180, 268, "path length ratio 0.65 with the IMU, 0.38 without.", F[15], (255, 200, 80))]
        vw.write(txt(cv, items))
    vw_close("failure_cases", tmp, vw)
