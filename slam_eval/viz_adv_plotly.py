"""Interactive Plotly report: 3D map + trajectories + ORB-SLAM3 map points/keyframes, animated replay, metrics dashboard.
python3 viz_adv_plotly.py  ->  out_adv/slam_advanced.html (self-contained)
"""
import numpy as np
import plotly.graph_objects as go, plotly.io as pio
from plotly.subplots import make_subplots
import adv_data as A

d = A.load(); n = len(d["gt_vel"]); NAMES, COL = A.NAMES, A.COLORS
short = {NAMES[0]: "GT", "ORB-SLAM3 stereo": "ORB-SLAM3", "KISS-ICP": "KISS-ICP", "Stereo VO (mine)": "stereo VO", "LiDAR ICP s2submap (mine)": "ICP s2m"}
rng = np.random.default_rng(0); tt = d["t"][:n] - d["t"][0]
gt_p = d["gt_vel"][:, :3, 3]; LONG = d["path"] > 30.0; STEP = max(1, n // 90)   # long drive: thin the replay, no radial crop, top-down path chart

# ---- data in the frame-0 velodyne frame
def vox(p, v=0.3): return p[np.unique(np.floor(p / v).astype(np.int64), axis=0, return_index=True)[1]]
cloud = vox(np.vstack(d["kiss"]["raw"])); cloud = cloud[(LONG | (np.linalg.norm(cloud[:, :2], axis=1) < 55)) & (cloud[:, 2] < 6)]
cloud = cloud[rng.permutation(len(cloud))[:110000]]
orb_mp = {}; per_frame_ids = []
for f in d["orb"]:
    k = f["kp"]; m = k[k[:, 3] == 1]; xyz = (A.Tvc[:3, :3] @ m[:, 4:7].T).T + A.Tvc[:3, 3]
    for pid, p in zip(m[:, 7].astype(int), xyz): orb_mp[pid] = p
    per_frame_ids.append((m[:, 7].astype(int), xyz))
X = np.array(list(orb_mp.values())); X = X[(LONG | (np.linalg.norm(X[:, :2], axis=1) < 70)) & (X[:, 2] > -3) & (X[:, 2] < 8)]
if LONG and len(X) > 40000: X = X[rng.permutation(len(X))[:40000]]
Tcam = lambda Pv: Pv @ A.Tvc
def frustum_xyz(T, s):
    c = np.array([[0, 0, 0], [-.8, -.5, 1.2], [.8, -.5, 1.2], [.8, .5, 1.2], [-.8, .5, 1.2]]) * s; w = (T[:3, :3] @ c.T).T + T[:3, 3]
    seq = [0, 1, 2, 0, 3, 4, 0, 1, 4, 3, 2]; pts = w[seq]; return pts[:, 0], pts[:, 1], pts[:, 2]

# ================= Figure 1: scene =================
f1 = go.Figure()
f1.add_trace(go.Scatter3d(x=cloud[:, 0], y=cloud[:, 1], z=cloud[:, 2], mode="markers", name="LiDAR map (KISS-ICP poses)", marker=dict(size=1.1, color=cloud[:, 2], colorscale="Turbo", cmin=-2, cmax=5, opacity=0.55, colorbar=dict(title="height z (m)", len=0.45, x=1.0)), hoverinfo="skip"))
f1.add_trace(go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers", name="ORB-SLAM3 map points", marker=dict(size=2.4, color="#ff9f1c"), hoverinfo="skip"))
for k, P in d["traj"].items():
    p = P[:, :3, 3]; f1.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", name=short[k], line=dict(color=COL[k].replace("#ffffff", "#f5f5f5"), width=9 if k == NAMES[0] else 6),
                                               customdata=np.c_[tt, d["err"][k] if k != NAMES[0] else np.zeros(n)], hovertemplate=short[k] + "<br>t=%{customdata[0]:.1f}s<br>err=%{customdata[1]:.3f} m<extra></extra>"))
kx, ky, kz = [], [], []
for T in Tcam(d["kf_vel"]):
    a, b, c = frustum_xyz(T, 0.6); kx += list(a) + [None]; ky += list(b) + [None]; kz += list(c) + [None]
f1.add_trace(go.Scatter3d(x=kx, y=ky, z=kz, mode="lines", name=f"ORB-SLAM3 keyframes ({len(d['kf_t'])})", line=dict(color="#ff9f1c", width=3)))
a, b, c = frustum_xyz(Tcam(d["gt_vel"][-1]), 1.3); f1.add_trace(go.Scatter3d(x=a, y=b, z=c, mode="lines", name="camera at end (GT)", line=dict(color="#fff", width=4)))
f1.update_layout(template="plotly_dark", height=720, margin=dict(l=0, r=0, t=36, b=0), title="3D scene — LiDAR map (colour = height), ORB-SLAM3 sparse map and keyframes, all trajectories (legend toggles layers)",
                 scene=dict(aspectmode="data", xaxis_title="x forward (m)", yaxis_title="y left (m)", zaxis_title="z up (m)", camera=dict(eye=dict(x=-0.6, y=-1.2, z=0.7), center=dict(x=0.05, y=0, z=-0.1))), legend=dict(bgcolor="rgba(0,0,0,.4)"))

# ================= Figure 2: replay =================
allp = np.vstack([P[:, :3, 3] for P in d["traj"].values()]); lo, hi = allp.min(0) - [3, 3, 1.5], allp.max(0) + ([40, 40, 8] if LONG else [12, 3, 3])
raw_s = [r[rng.permutation(len(r))[:3500 if not LONG else 2500]] for r in d["kiss"]["raw"]]
def dyn(i):
    tr = []
    for k, P in d["traj"].items():
        p = P[:i + 1, :3, 3]; tr.append(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines+markers", line=dict(color=COL[k], width=7), marker=dict(size=[0] * i + [6], color=COL[k]), showlegend=False))
    ids, xyz = per_frame_ids[i]; tr.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", marker=dict(size=3, color="#ffe96b"), showlegend=False))
    r = raw_s[i]; tr.append(go.Scatter3d(x=r[:, 0], y=r[:, 1], z=r[:, 2], mode="markers", marker=dict(size=1.3, color=r[:, 2], colorscale="Turbo", cmin=-2, cmax=5, opacity=.7), showlegend=False))
    a, b, c = frustum_xyz(Tcam(d["gt_vel"][i]), 1.3); tr.append(go.Scatter3d(x=a, y=b, z=c, mode="lines", line=dict(color="#fff", width=4), showlegend=False))
    return tr
FR = list(range(0, n, STEP)) + ([n - 1] if (n - 1) % STEP else [])
f2 = go.Figure(dyn(0), frames=[go.Frame(data=dyn(i), name=str(i)) for i in FR])
f2.update_layout(template="plotly_dark", height=640, margin=dict(l=0, r=0, t=36, b=0), title="Replay — current LiDAR scan, ORB-SLAM3 tracked map points (yellow), live trajectories",
                 scene=dict(aspectmode="data", xaxis=dict(range=[lo[0], hi[0]], title="x (m)"), yaxis=dict(range=[lo[1], hi[1]], title="y (m)"), zaxis=dict(range=[lo[2], hi[2]], title="z (m)"), camera=dict(eye=dict(x=-1.0, y=-1.3, z=0.8))),
                 updatemenus=[dict(type="buttons", x=0.02, y=0.02, buttons=[dict(label="▶ play", method="animate", args=[None, dict(frame=dict(duration=110, redraw=True), fromcurrent=True)]), dict(label="❚❚", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")])])],
                 sliders=[dict(steps=[dict(label=f"{tt[i]:.1f}s", method="animate", args=[[str(i)], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for i in FR], currentvalue=dict(prefix="t = "), pad=dict(t=10))])

# ================= Figure 3: dashboard =================
f3 = make_subplots(rows=2, cols=3, subplot_titles=("Position error vs OXTS (m)", "Heading error (deg)", "Speed (m/s)", ("Top-down path (m)" if LONG else "Lateral path y(x) (m) — y exaggerated"), "Per-frame step length error vs GT (m)", "ORB-SLAM3 matched map points  ·  KISS-ICP adaptive σ"),
                   specs=[[{}, {}, {}], [{}, {}, {"secondary_y": True}]], vertical_spacing=0.16)
for k in NAMES[1:]:
    f3.add_trace(go.Scatter(x=tt, y=d["err"][k], name=short[k], line=dict(color=COL[k]), legendgroup=k), 1, 1)
    f3.add_trace(go.Scatter(x=tt, y=d["yaw_err"][k], line=dict(color=COL[k]), legendgroup=k, showlegend=False), 1, 2)
for k in NAMES:
    f3.add_trace(go.Scatter(x=tt[1:], y=d["speed"][k], name=short[k], line=dict(color=COL[k], width=3 if k == NAMES[0] else 1.5), legendgroup=k, showlegend=False), 1, 3)
    P = d["traj"][k]; f3.add_trace(go.Scatter(x=P[:, 0, 3], y=P[:, 1, 3], line=dict(color=COL[k], width=3 if k == NAMES[0] else 1.5), legendgroup=k, showlegend=False), 2, 1)
sg = np.linalg.norm(np.diff(gt_p, axis=0), axis=1)
for k in NAMES[1:]:
    sk = np.linalg.norm(np.diff(d["traj"][k][:, :3, 3], axis=0), axis=1); f3.add_trace(go.Scatter(x=tt[1:], y=sk - sg, line=dict(color=COL[k]), legendgroup=k, showlegend=False), 2, 2)
f3.add_trace(go.Scatter(x=tt, y=[(f["kp"][:, 3] == 1).sum() for f in d["orb"]], name="ORB matched MPs", line=dict(color=COL["ORB-SLAM3 stereo"])), 2, 3, secondary_y=False)
f3.add_trace(go.Scatter(x=tt, y=d["kiss"]["sigma"], name="KISS σ (m)", line=dict(color=COL["KISS-ICP"])), 2, 3, secondary_y=True)
f3.update_layout(template="plotly_dark", height=720, margin=dict(t=50, b=40), legend=dict(orientation="h", y=1.1))
f3.update_xaxes(title_text="t (s)"); f3.update_xaxes(title_text="x forward (m)", row=2, col=1)

# ================= metrics table =================
ms = {"ORB-SLAM3 stereo": 1e3 * d["orb_times"].mean(), "KISS-ICP": 1e3 * d["kiss"]["times"].mean(), "Stereo VO (mine)": d["ms"]["vo"], "LiDAR ICP s2submap (mine)": d["ms"]["icp_s2m"]}
hdr = ["method", "ATE SE(3)-aligned (m)", "ATE anchored (m)", "final drift (m)", "path length ratio", "RPE 1 s trans (%)", "RPE 1 s rot (°/m)", "yaw error at end (°)", "ms/frame", "FPS"]
rows = []
for k, m in d["metrics"].items():
    pl = np.linalg.norm(np.diff(d["traj"][k][:, :3, 3], axis=0), axis=1).sum() / sg.sum()
    rows.append([short[k], f"{m['ATE_rmse_SE3aligned_m']:.3f}", f"{m['ATE_rmse_anchored_m']:.3f}", f"{m['final_drift_m']:.2f}", f"{pl:.3f}", f"{m['RPE10_trans_pct']:.1f}", f"{m['RPE10_rot_deg_per_m']:.2f}", f"{d['yaw_err'][k][-1]:+.2f}", f"{ms[k]:.0f}", f"{1e3 / ms[k]:.0f}"])
tbl = "<table><tr>" + "".join(f"<th>{h}</th>" for h in hdr) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
html = ("<html><head><meta charset='utf-8'><title>ORB-SLAM3 vs KISS-ICP — KITTI 0052</title><style>body{background:#0b0d12;color:#ddd;font-family:sans-serif;max-width:1400px;margin:auto;padding:12px}"
        "table{border-collapse:collapse;margin:10px 0}td,th{border:1px solid #333;padding:5px 12px;text-align:right}th{background:#161a22}td:first-child,th:first-child{text-align:left}h2{margin-bottom:4px}.n{color:#9aa;font-size:13px;max-width:1100px}</style></head><body>"
        f"<h2>ORB-SLAM3 (stereo) vs KISS-ICP (LiDAR) vs own baselines — {d['title']}</h2>"
        f"<p class='n'>{n} frames, {d['path']:.0f} m path, odometry only. {d['orb_events_txt']}. Errors vs OXTS ground truth (reported OXTS position accuracy ≈ {d['oxts_acc']:.2f} m), so differences below that are within ground-truth noise and the ranking is indicative, not a benchmark. "
        "ORB-SLAM3 ms/frame is the tracking thread only; local mapping runs in a separate thread.</p>" + tbl
        + pio.to_html(f1, full_html=False, include_plotlyjs=True) + pio.to_html(f2, full_html=False, include_plotlyjs=False, auto_play=False) + pio.to_html(f3, full_html=False, include_plotlyjs=False) + "</body></html>")
(A.ADV / "slam_advanced.html").write_text(html); print("wrote", A.ADV / "slam_advanced.html", f"{len(html) / 1e6:.1f} MB; cloud {len(cloud)} pts, ORB MPs {len(X)}")
