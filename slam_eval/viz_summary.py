"""Cross-drive, all-method interactive report (Plotly). Everything is computed from result files, nothing typed by hand.
usage: python3 viz_summary.py <calib_dir> <out_html>
Reads: out/ (drive 0052) and out2/ (drive 0009): comparison.json, gt_vel.npy, lidar_ids.npy, stereo_vo.npy, lidar_*.npy, kiss_*.npy,
       orb_run/r1/CameraTrajectory.txt, drsvpt_<drive>.json; and out_drsvpt/drsvpt_stages_*.json when present.
"""
import sys, json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go, plotly.io as pio
from plotly.subplots import make_subplots

calib, outp = Path(sys.argv[1]), Path(sys.argv[2])
root = Path(__file__).parent
DR = {"0052": dict(out=root / "out", title="Drive 0052 (78 frames, 8 m, braking in traffic)"), "0009": dict(out=root / "out2", title="Drive 0009 (447 frames, 333 m, straight + 90° turn)")}
COL = {"ORB-SLAM3 (stereo)": "#f0883e", "KISS-ICP (plain)": "#2dd4bf", "KISS-ICP (KITTI deskew)": "#38bdf8", "Stereo VO (own)": "#a78bfa", "LiDAR ICP scan-to-submap (own)": "#f472b6", "LiDAR ICP scan-to-scan (own)": "#ef4444", "Ground truth (OXTS)": "#e6edf3"}

def kv(p, k):
    for l in open(p):
        if l.startswith(k + ":"): return np.array(l.split(":")[1].split(), float)
Rr = np.eye(4); Rr[:3, :3] = kv(calib / "calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
Tc = np.eye(4); Tc[:3, :3] = kv(calib / "calib_velo_to_cam.txt", "R").reshape(3, 3); Tc[:3, 3] = kv(calib / "calib_velo_to_cam.txt", "T")
Tvc = np.linalg.inv(Rr @ Tc); to_v = lambda P: np.array([Tvc @ p @ np.linalg.inv(Tvc) for p in P])

def load(d):
    o = d["out"]; gt = np.load(o / "gt_vel.npy"); ids = np.load(o / "lidar_ids.npy"); allid = np.arange(len(gt))
    orb = np.loadtxt(o / "orb_run/r1/CameraTrajectory.txt").reshape(-1, 3, 4); P = np.tile(np.eye(4), (len(orb), 1, 1)); P[:, :3] = orb
    d["gt"] = gt; d["dist"] = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    d["tr"] = {"ORB-SLAM3 (stereo)": (to_v(P), allid), "KISS-ICP (plain)": (np.load(o / "kiss_plain.npy"), ids), "KISS-ICP (KITTI deskew)": (np.load(o / "kiss_kitti.npy"), ids),
               "Stereo VO (own)": (to_v(np.load(o / "stereo_vo.npy")), allid), "LiDAR ICP scan-to-submap (own)": (np.load(o / "lidar_scan2submap.npy"), ids),
               "LiDAR ICP scan-to-scan (own)": (np.load(o / "lidar_scan2scan.npy"), ids)}
    d["cmp"] = json.load(open(o / "comparison.json")); return d
for k in DR: load(DR[k])

def nm(r):  # comparison.json names -> display names
    n = r["name"]
    return ("ORB-SLAM3 (stereo)" if n.startswith("ORB") else "KISS-ICP (plain)" if "plain" in n else "KISS-ICP (KITTI deskew)" if "kitti" in n else "Stereo VO (own)" if n.startswith("stereo")
            else "LiDAR ICP scan-to-submap (own)" if "submap" in n else "LiDAR ICP scan-to-scan (own)")
LAYOUT = dict(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#0d1117", font=dict(family="Inter, system-ui, sans-serif", size=13, color="#c9d1d9"), margin=dict(l=60, r=20, t=60, b=50))
div = lambda f, first=False: pio.to_html(f, full_html=False, include_plotlyjs=True if first else False, config=dict(displaylogo=False))
figs = []

# 1 accuracy vs speed
f = make_subplots(rows=1, cols=2, subplot_titles=[DR[k]["title"] for k in DR], shared_yaxes=False)
for c, k in enumerate(DR, 1):
    for r in DR[k]["cmp"]:
        n = nm(r); f.add_trace(go.Scatter(x=[r["ms_per_frame"]], y=[r["ATE_rmse_SE3aligned_m"]], mode="markers+text", text=[n.replace(" (own)", "*").replace("LiDAR ICP ", "ICP ")], textposition=("top center" if list(COL).index(n) % 2 == 0 else "bottom center"), textfont=dict(size=10),
                   marker=dict(size=10 + 3 * r["final_drift_pct"], color=COL[n], line=dict(width=1, color="#0b0e14")), name=n, legendgroup=n, showlegend=(c == 1),
                   hovertemplate=f"<b>{n}</b><br>%{{x:.1f}} ms/frame<br>ATE aligned %{{y:.2f}} m<br>final drift {r['final_drift_m']:.2f} m ({r['final_drift_pct']:.1f}% of path)<extra></extra>"), 1, c)
    f.update_xaxes(type="log", range=[np.log10(7), np.log10(400)], title_text="ms per frame (log, CPU)", row=1, col=c)
f.update_yaxes(title_text="ATE after SE(3) alignment (m, lower better)", row=1, col=1); f.update_layout(**LAYOUT, height=470, title="Accuracy vs speed: marker area ∝ final drift %; * = own implementation")
figs.append(f)

# 2 trajectories 3D (0009) + error vs distance both drives
f = go.Figure()
for n, (T, ix) in DR["0009"]["tr"].items(): f.add_trace(go.Scatter3d(x=T[:, 0, 3], y=T[:, 1, 3], z=T[:, 2, 3], mode="lines", name=n, line=dict(color=COL[n], width=4)))
g = DR["0009"]["gt"][:, :3, 3]; f.add_trace(go.Scatter3d(x=g[:, 0], y=g[:, 1], z=g[:, 2], mode="lines", name="Ground truth (OXTS)", line=dict(color=COL["Ground truth (OXTS)"], width=8)))
f.update_layout(**LAYOUT, height=520, title="Drive 0009: all trajectories (frame-0 LiDAR frame, drag to rotate)", scene=dict(aspectmode="data", xaxis_title="x fwd (m)", yaxis_title="y left (m)", zaxis_title="z (m)"))
figs.append(f)
f = make_subplots(rows=2, cols=2, subplot_titles=("0052: position error vs distance", "0009: position error vs distance", "0052: lateral (y) error", "0009: lateral (y) error"), vertical_spacing=0.16)
for c, k in enumerate(DR, 1):
    d = DR[k]
    for n, (T, ix) in d["tr"].items():
        e = T[:, :3, 3] - d["gt"][ix, :3, 3]
        f.add_trace(go.Scatter(x=d["dist"][ix], y=np.linalg.norm(e, axis=1), name=n, legendgroup=n, showlegend=(c == 1), line=dict(color=COL[n], width=2)), 1, c)
        f.add_trace(go.Scatter(x=d["dist"][ix], y=e[:, 1], name=n, legendgroup=n, showlegend=False, line=dict(color=COL[n], width=2)), 2, c)
    f.update_xaxes(title_text="distance travelled (m)", row=2, col=c)
f.update_yaxes(title_text="|error| (m)", row=1, col=1); f.update_yaxes(title_text="y error (m)", row=2, col=1)
f.update_layout(**LAYOUT, height=640, title="Error vs OXTS, anchored at frame 0: methods agree with each other better than with the reference")
figs.append(f)

# 3 DRS-VPT
sd = {}
for p in (root / "out_drsvpt").glob("drsvpt_stages_*.json"): sd[p.stem.split("stages_")[1]] = json.load(open(p))
def ms(k, fallback):  # median (best) encode+localize ms from the video run, which had no concurrent CPU load of mine; GPU is shared with other sessions
    if k not in sd: return f"{fallback:.0f}"
    t = np.array([f["ms_enc"] + f["ms_loc"] for f in sd[k]["frames"]]); return f"{np.median(t):.0f} (best {t.min():.0f})"
dv = {k: json.load(open(DR[k]["out"] / f"drsvpt_{k}.json")) for k in DR if (DR[k]["out"] / f"drsvpt_{k}.json").exists()}
verdict = []; trows = ""
if dv:
    f = make_subplots(rows=1, cols=3, subplot_titles=("Translation error CDF (paper protocol)", "Rotation error CDF (paper protocol)", "Transformer-only vs refined (median RTE, m)"))
    pal = {"0052": "#f0883e", "0009": "#2dd4bf"}
    for k, d in dv.items():
        rows = [r for r in d["rows"] if r["mode"] == "paper"]
        for c, key, lab in ((1, "rte", "m"), (2, "rre", "°")):
            v = np.sort([r[key] for r in rows]); f.add_trace(go.Scatter(x=v, y=np.arange(1, len(v) + 1) / len(v) * 100, mode="lines", name=f"drive {k} (n={len(v)})", legendgroup=k, showlegend=(c == 1), line=dict(color=pal[k], width=3, shape="hv")), 1, c)
            f.update_xaxes(type="log", title_text=f"{key.upper()} ({lab})", row=1, col=c)
        s = d["summary"]["paper"]; f.add_trace(go.Bar(x=["transformer only", "after refinement"], y=[s["coarse_rte_median"], s["rte_median"]], name=f"drive {k}", legendgroup=k, showlegend=False, marker_color=pal[k], text=[f"{s['coarse_rte_median']:.2f}", f"{s['rte_median']:.3f}"], textposition="outside"), 1, 3)
        S, C = d["summary"]["paper"], d["summary"]["calib"]
        verdict.append((k, S["recall_pct"], S["rte_median"], S["rre_median"]))
        trows += f"<tr><td>{k}</td><td>paper protocol</td><td>{S['n']}</td><td>{S['recall_pct']:.1f}%</td><td>{S['rre_mean']:.2f} / {S['rre_median']:.2f}</td><td>{S['rte_mean']:.3f} / {S['rte_median']:.3f}</td><td>{S['rte_max']:.2f}</td><td>{ms(k, S['ms_encode_map'] + S['ms_localize'])}</td></tr>"
        trows += f"<tr><td>{k}</td><td>calibration (no shift)</td><td>{C['n']}</td><td>{C['recall_pct']:.1f}%</td><td>{C['rre_mean']:.2f} / {C['rre_median']:.2f}</td><td>{C['rte_mean']:.3f} / {C['rte_median']:.3f}</td><td>{C['rte_max']:.2f}</td><td>—</td></tr>"
    f.update_yaxes(title_text="% of frames with error ≤ x", row=1, col=1); f.update_yaxes(type="log", range=[-2, 0.3], row=1, col=3)
    f.update_layout(**LAYOUT, height=430, title="DRS-VPT re-run: image-to-scan localization with no pose prior, two KITTI drives", barmode="group"); figs.append(f)
    # joint calibration
    jr = "".join(f"<tr><td>{k}</td><td>{j['frames']}</td><td>{j['rot_err_deg']:.2f}°</td><td>{j['trans_err_m']:.3f} m</td></tr>" for k, d in dv.items() for j in d.get("joint_calibration", []))
else: jr = ""

if sd:
    f = go.Figure()
    for k, d in sd.items(): f.add_trace(go.Bar(x=[s["stage"] for s in d["stage_stats"]], y=[s["rte_median"] for s in d["stage_stats"]], marker_color={"0052": "#f0883e", "0009": "#2dd4bf"}[k], name=f"drive {k}: median RTE (m)", text=[f"{s['rte_median']:.3f} m<br>{s['rre_median']:.2f}°" for s in d["stage_stats"]], textposition="outside"))
    f.update_layout(**LAYOUT, height=420, barmode="group", title="DRS-VPT internals: error after each coarse-to-fine stage (median over frames)", yaxis=dict(type="log", range=[-2, 0.3], title="camera-centre error (m)")); figs.append(f)

hyp = ""
if verdict:
    ok = all(v[1] > 95 for v in verdict); hyp = (f"<b>H1 (stated before running):</b> recall (RRE&lt;5°, RTE&lt;2 m) &gt; 95 % on unseen KITTI drives under the paper's perturbation protocol. "
        f"<b>Result:</b> " + "; ".join(f"drive {k}: {r:.1f} % (median {t:.3f} m, {a:.2f}°)" for k, r, t, a in verdict) + f" → hypothesis {'<b>not refuted</b>' if ok else '<b>refuted</b>'} on these drives. "
        "Caveat: 'unseen' is my inference (these raw drives are not in the odometry benchmark split, but the training set composition is not fully specified), ground truth is the factory calibration, and both drives come from one recording day.")
rows = ""
for k in DR:
    for r in DR[k]["cmp"]:
        rows += f"<tr><td>{k}</td><td><span style='color:{COL[nm(r)]}'>■</span> {nm(r)}</td><td>{r['ATE_rmse_SE3aligned_m']:.2f}</td><td>{r['ATE_rmse_anchored_m']:.2f}</td><td>{r['final_drift_m']:.2f} ({r['final_drift_pct']:.1f}%)</td><td>{r['RPE10_trans_pct']:.1f}%</td><td>{r['ms_per_frame']:.0f}</td></tr>"
css = "body{background:#0b0e14;color:#c9d1d9;font-family:Inter,system-ui,sans-serif;max-width:1280px;margin:auto;padding:16px}h1,h2{color:#e6edf3}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #30363d;padding:5px 12px;text-align:right}td:nth-child(2),th:nth-child(2){text-align:left}.box{background:#161b22;border-left:4px solid #f0883e;padding:10px 16px;margin:12px 0}small{color:#8b949e}"
body = (f"<h1>SLAM baselines and DRS-VPT: two KITTI drives</h1><small>Own runs 2026-11-27. Odometry only (no loop closure fired). Reference = OXTS (reports ~0.1 m position accuracy). * = own implementation.</small>"
        f"<h2>Odometry / SLAM</h2><table><tr><th>drive</th><th>method</th><th>ATE aligned (m)</th><th>ATE anchored (m)</th><th>final drift</th><th>RPE 10 fr</th><th>ms/frame</th></tr>{rows}</table>")
body += div(figs[0], True) + div(figs[1]) + div(figs[2])
body += "<h2>DRS-VPT (Fallon group): image ↔ LiDAR registration</h2>" + (f"<div class='box'>{hyp}</div>" if hyp else "")
if trows: body += f"<table><tr><th>drive</th><th>mode</th><th>n</th><th>recall</th><th>RRE mean/median (°)</th><th>RTE mean/median (m)</th><th>RTE max</th><th>ms/frame (median, best)</th></tr>{trows}</table><small>Timing: RTX 4090 laptop, fp16, GPU shared with other sessions so treat as an upper bound.&nbsp; Paper (README of ori-drs/drs-vpt, released model, KITTI seq 09/10): t 0.08/0.05 m, r 0.28/0.22°, recall 99.71 %.</small>"
for f in figs[3:]: body += div(f)
if jr: body += f"<h2>Joint camera–LiDAR calibration from 6 frames (vs factory calibration)</h2><table><tr><th>drive</th><th>frames</th><th>rotation error</th><th>translation error</th></tr>{jr}</table>"
outp.parent.mkdir(parents=True, exist_ok=True); outp.write_text(f"<html><head><meta charset='utf-8'><title>SLAM + DRS-VPT report</title><style>{css}</style></head><body>{body}</body></html>"); print("wrote", outp, round(outp.stat().st_size / 1e6, 1), "MB")
