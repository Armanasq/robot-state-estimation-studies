"""Visualise run_slam.py results: interactive Plotly 3D page + MP4.
usage: python3 viz.py <drive_dir> <calib_dir> <out_dir>   (same args as run_slam.py; run it first)
"""
import sys, glob, json, subprocess
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from run_slam import drive, calib, out, T_cam0_velo, detect, track  # parses sys.argv, defines calib

# ---------- everything in the frame-0 velodyne frame ----------
Tvc = np.linalg.inv(T_cam0_velo)
ld = lambda n: np.load(out / n)
gt = ld("gt_vel.npy")
est = {"Ground truth (OXTS)": gt,
       "Stereo VO": np.array([Tvc @ p @ np.linalg.inv(Tvc) for p in ld("stereo_vo.npy")]),
       "LiDAR scan-to-scan": ld("lidar_scan2scan.npy"),
       "LiDAR scan-to-submap": ld("lidar_scan2submap.npy")}
n = len(gt)
col = {"Ground truth (OXTS)": "#222222", "Stereo VO": "#1f77b4", "LiDAR scan-to-scan": "#d62728", "LiDAR scan-to-submap": "#2ca02c"}
pos = {k: v[:n, :3, 3] for k, v in est.items()}
err = {k: np.linalg.norm(pos[k] - pos["Ground truth (OXTS)"], axis=1) for k in pos if k != "Ground truth (OXTS)"}
res = json.load(open(out / "results.json"))["results"]

# ---------- scans -> map in frame-0 using the scan-to-submap poses ----------
scans = []
for i, f in enumerate(sorted(glob.glob(str(drive / "velodyne_points/data/*.bin")))[:n]):
    p = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    r = np.linalg.norm(p, axis=1); p = p[(r > 3) & (r < 60)]
    p = p[np.unique(np.floor(p / 0.3).astype(int), axis=0, return_index=True)[1]]  # 0.3 m voxel
    scans.append(p)
world = [s @ est["LiDAR scan-to-submap"][i, :3, :3].T + est["LiDAR scan-to-submap"][i, :3, 3] for i, s in enumerate(scans)]

# ======================= Plotly =======================
def line(k, w=6, **kw):
    p = pos[k]; return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", name=k,
                                    line=dict(color=col[k], width=w), **kw)
allp = np.concatenate(world); allp = allp[(allp[:, 2] > -2.5) & (allp[:, 2] < 6)]
allp = allp[np.random.default_rng(0).permutation(len(allp))[:90000]]
f1 = go.Figure([go.Scatter3d(x=allp[:, 0], y=allp[:, 1], z=allp[:, 2], mode="markers", name="LiDAR map",
                             marker=dict(size=1.2, color=allp[:, 2], colorscale="Viridis", opacity=0.6, colorbar=dict(title="z (m)", len=0.5)))]
               + [line(k, 8) for k in pos])
f1.update_layout(title="LiDAR map (scan-to-submap poses) + trajectories", scene=dict(aspectmode="data", xaxis_title="x fwd (m)", yaxis_title="y left (m)", zaxis_title="z up (m)"),
                 height=650, margin=dict(l=0, r=0, t=40, b=0))

# animated trajectory-only view (no map -> equal axes zoomed to 8 m path)
allxyz = np.concatenate(list(pos.values())); lo, hi = allxyz.min(0) - 0.3, allxyz.max(0) + 0.3
base = [go.Scatter3d(x=pos[k][:, 0], y=pos[k][:, 1], z=pos[k][:, 2], mode="lines", name=k, line=dict(color=col[k], width=3), opacity=0.25) for k in pos]
def dyn(i):
    return [go.Scatter3d(x=pos[k][:i + 1, 0], y=pos[k][:i + 1, 1], z=pos[k][:i + 1, 2], mode="lines+markers", name=k + " (so far)",
                         line=dict(color=col[k], width=7), marker=dict(size=[0] * i + [7], color=col[k]), showlegend=False) for k in pos]
f2 = go.Figure(base + dyn(0), frames=[go.Frame(data=dyn(i), traces=list(range(4, 8)), name=str(i)) for i in range(n)])
f2.update_layout(title="Trajectory replay (drag to rotate)", height=600, margin=dict(l=0, r=0, t=40, b=0),
                 scene=dict(aspectmode="data", xaxis=dict(range=[lo[0], hi[0]], title="x fwd (m)"), yaxis=dict(range=[lo[1], hi[1]], title="y left (m)"), zaxis=dict(range=[lo[2], hi[2]], title="z up (m)")),
                 updatemenus=[dict(type="buttons", x=0.05, y=0.02, buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=100, redraw=True), fromcurrent=True)]),
                                                                           dict(label="⏸", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
                 sliders=[dict(steps=[dict(label=str(i), method="animate", args=[[str(i)], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for i in range(n)], currentvalue=dict(prefix="frame "))])

f3 = make_subplots(rows=1, cols=2, subplot_titles=("Position error vs ground truth (anchored at frame 0)", "Per-frame step length"))
for k in err: f3.add_trace(go.Scatter(x=np.arange(n) / 10, y=err[k], name=k, line=dict(color=col[k])), 1, 1)
for k in pos: f3.add_trace(go.Scatter(x=np.arange(1, n) / 10, y=np.linalg.norm(np.diff(pos[k], axis=0), axis=1), name=k, line=dict(color=col[k]), showlegend=False), 1, 2)
f3.update_xaxes(title_text="time (s)"); f3.update_yaxes(title_text="error (m)", row=1, col=1); f3.update_yaxes(title_text="step (m)", row=1, col=2); f3.update_layout(height=420)

rows = "".join(f"<tr><td>{m['name']}</td><td>{m['ATE_rmse_anchored_m']:.2f}</td><td>{m['ATE_rmse_SE3aligned_m']:.2f}</td><td>{m['final_drift_m']:.2f} ({m['final_drift_pct']:.1f}%)</td>"
               f"<td>{m['RPE10_trans_pct']:.1f}%</td><td>{m['ms_per_frame']:.0f} ms / {m['fps']:.1f} FPS</td></tr>" for m in res)
html = ("<html><head><meta charset='utf-8'><title>KITTI 0052 SLAM results</title><style>body{font-family:sans-serif;max-width:1200px;margin:auto}td,th{border:1px solid #ccc;padding:4px 10px}table{border-collapse:collapse}</style></head><body>"
        "<h2>KITTI raw 2011_09_26 drive 0052 — odometry vs OXTS</h2><p>78 frames, 8.3 m path. Odometry only, no loop closure.</p>"
        f"<table><tr><th>method</th><th>ATE anchored (m)</th><th>ATE SE3-aligned (m)</th><th>final drift</th><th>RPE 1 s</th><th>speed</th></tr>{rows}</table>"
        + pio.to_html(f1, full_html=False, include_plotlyjs=True) + pio.to_html(f2, full_html=False, include_plotlyjs=False, auto_play=False)
        + pio.to_html(f3, full_html=False, include_plotlyjs=False) + "</body></html>")
(out / "slam_results.html").write_text(html)
print("wrote", out / "slam_results.html")

# ======================= video =======================
Ls = sorted(glob.glob(str(drive / "image_00/data/*.png")))
X0, X1, Y0, Y1, res_m = -15, 50, -20, 20, 0.25
H, W = int((Y1 - Y0) / res_m), int((X1 - X0) / res_m); grid = np.full((H, W), -np.inf)
tmp = out / "slam_tmp.mp4"; vw = None
fig = plt.figure(figsize=(16, 9), dpi=100); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
axI, axM, axE, axT = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
prev = None
for i in range(n):
    # accumulate max-height BEV grid
    w = world[i]; ix = ((w[:, 0] - X0) / res_m).astype(int); iy = ((w[:, 1] - Y0) / res_m).astype(int)
    m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (w[:, 2] < 4); np.maximum.at(grid, (iy[m], ix[m]), w[m, 2])
    img = cv2.imread(Ls[i], 0); rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    nt = 0
    if prev is not None:
        p0 = detect(prev, 600); p1, ok = track(prev, img, p0); nt = int(ok.sum())
        for a, b in zip(p0[ok], p1[ok]): cv2.line(rgb, tuple(a.astype(int)), tuple(b.astype(int)), (0, 255, 0), 2); cv2.circle(rgb, tuple(b.astype(int)), 2, (255, 60, 60), -1)
    prev = img
    for a in (axI, axM, axE, axT): a.clear()
    axI.imshow(rgb); axI.set_title(f"left camera + LK tracks ({nt} tracked)"); axI.axis("off")
    g = np.ma.masked_invalid(np.where(np.isfinite(grid), grid, np.nan))
    axM.imshow(g, origin="lower", extent=[X0, X1, Y0, Y1], cmap="viridis", vmin=-2, vmax=3, interpolation="nearest")
    axM.set_facecolor("#111")
    for k in pos: axM.plot(pos[k][:i + 1, 0], pos[k][:i + 1, 1], color=col[k] if k != "Ground truth (OXTS)" else "white", lw=2.5, label=k)
    axM.scatter(*pos["LiDAR scan-to-submap"][i, :2], c="yellow", s=50, zorder=5)
    axM.set_title("LiDAR map, bird's-eye (colour = height), built from scan-to-submap poses"); axM.set_xlabel("x forward (m)"); axM.set_ylabel("y left (m)"); axM.legend(loc="upper right", fontsize=8, facecolor="#333", labelcolor="w")
    for k in err: axE.plot(np.arange(i + 1) / 10, err[k][:i + 1], color=col[k], label=k)
    axE.set_xlim(0, (n - 1) / 10); axE.set_ylim(0, max(e.max() for e in err.values()) * 1.05); axE.set_xlabel("time (s)"); axE.set_ylabel("position error (m)"); axE.set_title("error vs OXTS ground truth"); axE.legend(fontsize=8); axE.grid(alpha=.3)
    axT.axis("off"); axT.set_title("final metrics (full sequence)")
    cells = [[m_["name"].split(" (")[0].replace("lidar_ICP_pt2plane", "LiDAR ICP") + (" s2s" if "scan2scan" in m_["name"] else " s2m" if "scan2submap" in m_["name"] else ""),
              f"{m_['ATE_rmse_SE3aligned_m']:.2f}", f"{m_['final_drift_m']:.2f}", f"{m_['fps']:.1f}"] for m_ in res]
    t = axT.table(cellText=cells, colLabels=["method", "ATE aligned (m)", "final drift (m)", "FPS"], loc="center"); t.scale(1, 2.2); t.auto_set_font_size(False); t.set_fontsize(11)
    fig.suptitle(f"KITTI 2011_09_26 drive 0052 — frame {i + 1}/{n}", fontsize=14); fig.tight_layout()
    fig.canvas.draw(); fr = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)
    if vw is None: vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (fr.shape[1], fr.shape[0]))
    vw.write(fr)
    if i == n - 1: cv2.imwrite(str(out / "final_frame.png"), fr)
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "slam_results.mp4")], check=True)
tmp.unlink(); print("wrote", out / "slam_results.mp4")
