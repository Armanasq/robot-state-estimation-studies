"""v2 interactive HTML for ScaRF-SLAM on TartanGround P0000: one offline file (plotly.js embedded).   python3 scarf_v2_html.py [--png]
data = existing dumps only (nothing re-run). Downsampling (stated in the page): submaps 2,400 pts each (scale-1 'before' points + exact per-submap scale applied in the browser), reference heat 90k pts of the 0.08 m thinned reference,
reconstruction 60k pts per pose source (random sample of the <=12 m cloud), depth pair 32x32 pixel grid per keyframe (DA3 x frame scale vs PROVIDED), 589 poses at 10 Hz."""
import sys, json, re
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np, pandas as pd, cv2
import scarf_v2_data as S
import plotly.graph_objects as go, plotly.offline as po
import matplotlib
from scarf_v2_engine import hue, err_color
A = S.A; seq, Tcam, path = S.seq, S.Tcam, S.path; D3 = S.D3; rng = np.random.default_rng(0)
def r2(a, n=2): return np.round(np.asarray(a, np.float64), n).tolist()
m = S.met.loc["gt_main"]; kdg = S.kd[S.kd.run == "gt_main"].sort_values("t").reset_index(drop=True); smg = S.smt[S.smt.run == "gt_main"].sort_values("submap").reset_index(drop=True)
ids = S.poses("gt_main")[1]; ts_all = seq.t.astype(float); PD = D3(path)
# ---------------- 3D traces (python side: also used for the static kaleido check)
traces = []; meta = {}
def add(tr, name, group): tr.name = name; tr.meta = group; traces.append(tr); return len(traces) - 1
# 0 GT path (full, thin) and 1 GT path up to t (thick; updated in JS)
add(go.Scatter3d(x=PD[:, 0], y=PD[:, 1], z=PD[:, 2], mode="lines", line=dict(color="#56B4E9", width=3), opacity=0.35, hoverinfo="skip", showlegend=False), "GT path (PROVIDED)", "gt")
add(go.Scatter3d(x=PD[:1, 0], y=PD[:1, 1], z=PD[:1, 2], mode="lines", line=dict(color="#56B4E9", width=8), hovertemplate="GT camera path<br>t=%{customdata:.1f} s<extra></extra>", customdata=ts_all[:1], showlegend=False), "GT path so far", "gt")
add(go.Scatter3d(x=[0], y=[0], z=[0], mode="lines", line=dict(color="#F0E442", width=5), hoverinfo="skip", showlegend=False), "camera frustum", "cam")
# submaps (scale-1 'before' points; JS applies the exact scale about the anchor camera)
d = S.submap_display(); B, R_, I_ = d["before"].astype(np.float64), d["rgb"], d["idx"]; lum = (R_ @ np.array([0.3, 0.59, 0.11]))[:, None]; COL = np.clip(np.array([hue(j) for j in range(29)])[I_] * (0.45 + 0.75 * lum), 0, 1)
sub_idx0 = len(traces); SUBS = []; ANC = np.array([D3(path[ids[5 * j + 3]]) for j in range(29)])
for j in range(29):
    sel = np.flatnonzero(I_ == j); sel = rng.choice(sel, min(2400, len(sel)), replace=False); P = D3(B[sel]); c = (COL[sel] * 255).astype(int); SUBS.append(dict(P=P))
    row = smg.iloc[j]
    add(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", marker=dict(size=1.6, color=[f"rgb({a},{b},{c_})" for a, b, c_ in c]), visible=False, showlegend=False,
                     hovertemplate=f"submap {j}<br>scale applied {row.scale_applied:.3f} (oracle {row.scale_oracle:.3f})<br>median error before/after {row.med_err_before * 100:.1f} / {row.med_err_after * 100:.1f} cm<extra></extra>"), f"submap {j}", "sub")
# covisibility links
LK = S.lk; keys = list(np.load(S.E / "gt_main/submaps.npz")["submap_keys"]); kix = {k: j for j, k in enumerate(keys)}; xs, ys, zs, tx = [], [], [], []
for a, b, n_, mx in zip(LK.submap_a, LK.submap_b, LK.n_frame_pairs, LK.inliers_max):
    ja, jb = kix[a], kix[b]; t_ = np.linspace(0, 1, 20)[:, None]; dist = np.linalg.norm(ANC[ja] - ANC[jb]); P = ANC[ja] * (1 - t_) + ANC[jb] * t_ + np.c_[np.zeros(20), np.zeros(20), 1.2 + np.sin(np.pi * t_[:, 0]) * (0.5 + 0.16 * dist)]
    xs += P[:, 0].tolist() + [None]; ys += P[:, 1].tolist() + [None]; zs += P[:, 2].tolist() + [None]; tx += [f"link submaps {ja}-{jb}: {int(n_)} frame pair(s), best {int(mx)} inlier matches (schematic arc, real link)"] * 21
add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#E69F00", width=3), hovertext=tx, hoverinfo="text", visible=False, showlegend=False), "covisibility links (31)", "links")
# reference error heat: completeness distance reference -> final map (viewed region), grey = never viewed
ref = S.ref(); rc = S.recon_cache("gt_main"); k = S.ref_thin(); fv = S.first_visible(); sel = rng.choice(len(k), 90000, replace=False); X = D3(ref["xyz"][k[sel]]); dC = rc["dC"][k[sel]].astype(np.float32); vis = rc["vis"][k[sel]]
col = np.where(vis, np.clip(dC, 0, 0.2), np.nan)
add(go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers", marker=dict(size=1.5, color=np.where(vis, np.clip(dC, 0, 0.2) * 100, -5), colorscale=[[0, "#555a66"], [0.0001, "#555a66"], [0.0002, matplotlib.colors.to_hex(err_color(0.0))], [0.5, matplotlib.colors.to_hex(err_color(0.1))], [1, matplotlib.colors.to_hex(err_color(0.2))]], cmin=-5, cmax=20, colorbar=dict(title="cm", len=0.4, x=0.0, thickness=10, tickvals=[0, 5, 10, 20])), visible=False, showlegend=False,
                 customdata=np.c_[dC * 100, vis], hovertemplate="reference point<br>distance to map %{customdata[0]:.1f} cm<br>viewed=%{customdata[1]}<extra></extra>"), "reference error heat (completeness, DERIVED)", "heat")
# per pose source: reconstruction sample coloured by accuracy error + estimated trajectory coloured by pose error
RUN_IDX = {}; recs = {}
for run in S.RUNS:
    r = S.recon_cache(run); n = len(r["err"]); s2 = rng.choice(n, 60000, replace=False); Xr = D3(r["xyz"][s2].astype(np.float64)); e = r["err"][s2].astype(np.float32); ts, idr, Ta = S.poses(run); Pe = D3(Ta[:, :3, 3]); pe = S.pose_err(run)
    i0 = add(go.Scatter3d(x=Xr[:, 0], y=Xr[:, 1], z=Xr[:, 2], mode="markers", marker=dict(size=1.3, color=np.clip(e, 0, 0.2) * 100, colorscale=[[0, matplotlib.colors.to_hex(err_color(0.0))], [0.5, matplotlib.colors.to_hex(err_color(0.1))], [1, matplotlib.colors.to_hex(err_color(0.2))]], cmin=0, cmax=20, colorbar=dict(title="cm", len=0.4, x=0.0, thickness=10)), visible=False, showlegend=False,
                          customdata=e * 100, hovertemplate=f"{S.LAB[run]}<br>accuracy error %{{customdata:.1f}} cm<extra></extra>"), f"map: {S.LAB[run]}", f"recon_{run}")
    i1 = add(go.Scatter3d(x=Pe[:, 0], y=Pe[:, 1], z=Pe[:, 2], mode="lines+markers", line=dict(color=pe, colorscale="Viridis", cmin=0, cmax=max(0.3, float(pe.max())), width=6), marker=dict(size=3, color=pe, colorscale="Viridis", cmin=0, cmax=max(0.3, float(pe.max()))), visible=False, showlegend=False, customdata=np.c_[ts, pe], hovertemplate=f"{S.LAB[run]}<br>t=%{{customdata[0]:.1f}} s<br>position error vs GT (after Sim(3)) %{{customdata[1]:.3f}} m<extra></extra>"), f"est. trajectory: {S.LAB[run]}", f"est_{run}")
    RUN_IDX[run] = (i0, i1)
# depth pair for the current keyframe (JS swaps the data): precompute per keyframe 32x32 grids, ints in cm
PAIR = []; v, u = np.mgrid[0:504:16, 0:504:16]
for i in range(146):
    k_ = int(kdg.frame[i]); Pp, Pg, rgb, rel, valid, p, g, row = S.dep_pair(k_); ok = (valid & (g < 12.0))[::16, ::16].ravel()
    Pp_ = D3(Pp[::16, ::16].reshape(-1, 3))[ok]; Pg_ = D3(Pg[::16, ::16].reshape(-1, 3))[ok]; rl = rel[::16, ::16].ravel()[ok]
    PAIR.append(dict(pp=np.round(Pp_ * 100).astype(int).ravel().tolist(), pg=np.round(Pg_ * 100).astype(int).ravel().tolist(), rel=np.round(rl * 100).astype(int).tolist()))
add(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=3, color="#56B4E9"), visible=False, showlegend=False, hovertemplate="PROVIDED depth, back-projected<extra></extra>"), "PROVIDED depth (current keyframe)", "pair")
add(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", marker=dict(size=3, color=[0], colorscale=[[0, matplotlib.colors.to_hex(err_color(0.0))], [1, matplotlib.colors.to_hex(err_color(0.5, 0.5))]], cmin=0, cmax=50), visible=False, showlegend=False, customdata=[0], hovertemplate="DA3 depth x frame scale, back-projected<br>relative error %{customdata}%<extra></extra>"), "DA3 depth (current keyframe)", "pair")
fig = go.Figure(traces); fig.update_layout(scene=dict(aspectmode="data", bgcolor="#0b0d14", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), camera=dict(eye=dict(x=1.1, y=-1.4, z=0.9))), paper_bgcolor="#0b0d14", margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision="keep")
# per-frame camera (position, forward, right, down) in display coords for the frustum
cam = np.zeros((589, 12));
for f in range(589): T = Tcam[f]; cam[f] = np.r_[D3(T[:3, 3]), D3(T[:3, 2]), D3(T[:3, 0]), D3(T[:3, 1])]
# ---------------- 2D data
runs = [dict(run=r, label=S.LAB[r], f1v=float(S.met.loc[r, "f1_5cm_viewed"]), p5=float(S.met.loc[r, "precision_5cm"]), r5=float(S.met.loc[r, "recall_5cm_viewed"]), ate=float(S.met.loc[r, "ate_sim3_m"]), absrel=float(S.met.loc[r, "depth_absrel_mean"]), color=__import__("scarf_v2_engine").RUNCOL[r]) for r in S.RUNS]
fc = {r: dict(thr=(S.fcur[S.fcur.run == r].thr_m * 100).round(1).tolist(), p=S.fcur[S.fcur.run == r].precision.round(4).tolist(), rv=S.fcur[S.fcur.run == r].recall_viewed.round(4).tolist()) for r in S.RUNS}
dat = dict(ts=r2(ts_all, 2), cam=np.round(cam, 3).tolist(), kt=r2(kdg.t, 2), kabs=r2(kdg.absrel, 4), kframe=kdg.frame.astype(int).tolist(), krmse=r2(kdg.rmse, 3), kfs=r2(kdg.frame_scale, 4), kd125=r2(kdg.delta125, 4),
           scales=r2(smg.scale_applied, 4), oracle=r2(smg.scale_oracle, 4), mb=r2(smg.med_err_before * 100, 2), ma=r2(smg.med_err_after * 100, 2), anc=r2(ANC, 3), subs=[r2(s["P"], 2) for s in SUBS], pair=PAIR, runs=runs, fc=fc, sub_idx0=sub_idx0, run_idx={r: list(v_) for r, v_ in RUN_IDX.items()},
           groups={g: [i for i, t in enumerate(traces) if t.meta == g] for g in ("gt", "cam", "links", "heat", "pair")}, n_traces=len(traces))
# ---------------- provenance + definitions from the evaluation files
ev = open(S.DEL / "evaluation.md").read(); sec = ev.split("## 3.")[1].split("## 4.")[0]; rows = [[c.strip().replace("**", "").replace("`", "") for c in l.strip().strip("|").split("|")] for l in sec.splitlines() if l.startswith("|") and not l.startswith("|---")]
rows = [r_ for r_ in rows if r_[0] != "Quantity"]; rrd = (S.V2 / "results.rrd").exists()
rows = [r_ if "results.rrd" not in r_[0] else ["results.rrd (v2)", "PRODUCED" if rrd else "not produced", "v2/results.rrd (Rerun recording)" if rrd else "Rerun not installed; the user (no downloads)"] for r_ in rows]
prov = "".join(f"<tr><td>{a}</td><td class='k {b.split()[0].lower()}'>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
defs = pd.read_csv(S.DEL / "metrics_definitions.csv"); defh = "".join(f"<tr><td><code>{a}</code></td><td>{b}</td></tr>" for a, b in zip(defs.iloc[:, 0], defs.iloc[:, 1]))
js = open(__file__.rsplit("/", 1)[0] + "/scarf_v2_html.js").read()
head = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ScaRF-SLAM P0000 interactive</title>
<style>:root{{--bg:#0b0d14;--panel:#141824;--panel2:#1a2030;--fg:#e6e8ee;--dim:#9aa3b5;--accent:#56b4e9;--ok:#009e73;--warn:#e69f00;--bad:#d55e00}}
*{{box-sizing:border-box}}html,body{{margin:0;height:100%;background:var(--bg);color:var(--fg);font:13px/1.45 "DejaVu Sans",system-ui,sans-serif}}
#app{{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(360px,1fr);grid-template-rows:auto 1fr;height:100vh}}
header{{grid-column:1/3;padding:8px 14px;background:var(--panel);display:flex;gap:18px;align-items:center;flex-wrap:wrap;border-bottom:1px solid #232a3b}}
header h1{{font-size:15px;margin:0}}header small{{color:var(--dim)}}
#left{{display:flex;flex-direction:column;min-width:0;min-height:0}}#ctrl{{padding:8px 12px;background:var(--panel2);display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center}}
#ctrl label{{white-space:nowrap}}#scene{{flex:1;min-height:360px}}input[type=range]{{accent-color:var(--accent)}}
button,select{{background:#232b40;color:var(--fg);border:1px solid #33405e;border-radius:6px;padding:4px 10px;font:inherit}}
#right{{overflow:auto;padding:8px;background:var(--bg);min-width:0}}.card{{background:var(--panel);border-radius:10px;padding:8px 10px;margin-bottom:10px}}.card h3{{margin:0 0 6px;font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{border-bottom:1px solid #232a3b;padding:3px 5px;vertical-align:top;text-align:left}}code{{color:#b9c4dd}}
.k{{font-weight:700;white-space:nowrap}}.provided{{color:#56b4e9}}.derived{{color:#f0e442}}.estimated{{color:#e69f00}}.unavailable,.not{{color:#aaa}}.produced{{color:#009e73}}
#hud{{font-variant-numeric:tabular-nums;color:var(--dim)}}.note{{color:var(--dim);font-size:12px}}
@media(max-width:900px){{#app{{grid-template-columns:1fr;grid-template-rows:auto auto auto}}#scene{{height:60vh}}}}</style></head><body>
<div id="app"><header><h1>ScaRF-SLAM on TartanGround P0000 (v2 interactive)</h1><small>file mode: poses given and fixed, <b>no loop closure</b> | DA3-BASE | one run per row, no seeds | map scored against the OFFICIAL reference</small><small id="hud"></small></header>
<div id="left"><div id="ctrl"><button id="play">play</button><label>time <input id="tsl" type="range" min="0" max="588" value="0" step="1" style="width:260px"> <span id="tl">0.0 s</span></label>
<label>submap scale morph <input id="msl" type="range" min="0" max="100" value="100" style="width:130px"></label><label>pose source <select id="runsel"></select></label>
<label><input type="checkbox" id="l_gt" checked> GT path</label><label><input type="checkbox" id="l_sub" checked> submaps</label><label><input type="checkbox" id="l_rev" checked> reveal by time</label><label><input type="checkbox" id="l_links"> covisibility links</label>
<label><input type="checkbox" id="l_heat"> reference error heat</label><label><input type="checkbox" id="l_rec"> map (error)</label><label><input type="checkbox" id="l_est"> estimated path</label><label><input type="checkbox" id="l_pair"> depth pair</label></div><div id="scene"></div></div>
<div id="right"><div class="card"><h3>Linked plots (cursor = slider time)</h3><div id="p_abs" style="height:170px"></div><div id="p_scale" style="height:190px"></div><div id="p_f1" style="height:190px"></div><div id="p_pr" style="height:190px"></div></div>
<div class="card"><h3>What is on screen</h3><div class="note">blue = PROVIDED camera path / depth; submap colours = submaps (scale-1 points, morph slider applies each submap's exact scale about its anchor camera); amber arcs = the 31 covisibility links (arc shape schematic, links real); heat = distance to the OFFICIAL reference (magma 0-20 cm, grey = never viewed); depth pair = DA3 x frame scale (error-coloured) vs PROVIDED depth back-projected with the GT pose (32x32 grid).
Downsampled for size: submaps 2,400 pts each (of 1.8 M display pts), reference heat 90k (of 2.49 M), map 60k per run, depth pair 32x32 per keyframe, poses 10 Hz (no interpolation here). The submap pass is a reconstruction from the dumps (scale-1 vs final scale), not a recording.</div></div>
<div class="card"><h3>Provenance</h3><table><tr><th>quantity</th><th>status</th><th>note</th></tr>{prov}</table></div>
<div class="card"><h3>Metric definitions</h3><table>{defh}</table></div>
<div class="card"><h3>Key numbers (gt_main, official reference)</h3><div class="note">F1@5 cm viewed {m.f1_5cm_viewed:.3f} | precision@5 cm {m.precision_5cm:.3f} | recall@5 cm viewed {m.recall_5cm_viewed:.3f} | accuracy median {m.accuracy_median_m * 100:.1f} cm | Chamfer-L1 viewed {m.chamfer_l1_m_viewed:.3f} m | depth AbsRel {m.depth_absrel_mean:.3f}, delta&lt;1.25 {m.depth_delta125_mean:.3f}. H1 (scale step helps) REFUTED on these data: F1@5 viewed 0.560 vs 0.593 (frame scale only) / 0.575 (none), single run each.</div></div></div></div>
<script>{po.get_plotlyjs()}</script><script>const FIG={fig.to_json()};const DAT={json.dumps(dat, separators=(",", ":"))};{js}</script></body></html>"""
out = S.V2 / "interactive.html"; out.write_text(head); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB", "traces", len(traces))
if "--png" in sys.argv:
    # static check of the python-built figure (what the page starts from): show submaps + links + heat
    for j in range(29): fig.data[sub_idx0 + j].visible = True
    fig.data[[i for i, t in enumerate(traces) if t.meta == "links"][0]].visible = True; fig.write_image(str(S.SCR / "html_check1.png"), width=1200, height=800)
