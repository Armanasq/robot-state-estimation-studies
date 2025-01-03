"""LAPS v2 interactive HTML: one offline file (plotly.js inlined, data as base64 typed arrays).
   python3 laps_v2_html.py  ->  deliverables/v2/interactive.html
Downsampling (also stated in the page): meshes decimated to ~9k triangles per snapshot (display crop 13 m around the path), replay pool = 9k of the 300k dumped subset, reference heat = 25k of 2.49 M points,
SDF slices on a 0.3 m grid (every 3rd cell of the 0.1 m grid), lost early points <= 12k."""
import sys, json, base64, os
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "common"))
import laps_analysis as A
import open3d as o3d, plotly
from scipy.spatial import cKDTree
CACHE, RUNS, KEY = A.CACHE, A.RUNS, A.KEY; OUT = HERE / "deliverables/v2"; OUT.mkdir(parents=True, exist_ok=True)
RUNS_SHOWN = ["laps", "randret", "t50"]; TRI = 9000; NPOOL = 9000; NREF = 25000; EARLY = 100
buf = bytearray(); meta = {}
def put(name, arr):
    a = np.ascontiguousarray(arr); pad = (-len(buf)) % 8; buf.extend(b"\0" * pad); meta[name] = [len(buf), str(a.dtype), list(a.shape)]; buf.extend(a.tobytes())
poses = np.loadtxt(RUNS / "input/poses.txt").reshape(-1, 3, 4); path = poses[:, :, 3]; tp = cKDTree(path); put("path", path.astype(np.float32))
ref = np.load(RUNS / "ref_official_12m_lidar0.npy"); rng = np.random.default_rng(0); rr_ = tp.query(ref)[0]; ridx = np.sort(rng.choice(np.where(rr_ < 12)[0], NREF, replace=False)); put("ref_xyz", (ref[ridx] * 100).astype(np.int16)); put("ref_early", (tp.query(ref[ridx])[1] < EARLY).astype(np.uint8))
sm = A.load_snapshot_metrics().set_index(["run", "frame"]); frames = sorted(f for (r, f) in sm.index if r == "laps"); meta["frames"] = frames
fg = pd.read_csv(CACHE / "forgetting_curves.csv"); ps = pd.read_csv(CACHE / "pool_stats.csv")
CEN = np.array([float(path[:, 0].mean()), float(path[:, 1].mean()), 0.0]); meta["center"] = CEN.tolist()
def q(xyz): return np.round((xyz - CEN) * 200).astype(np.int16)           # 5 mm steps, +-163 m
d104 = {}
for run in RUNS_SHOWN:
    for fr in frames:
        z = np.load(CACHE / "snap" / run / f"snap_{fr:04d}.npz"); V = z["V"].astype(np.float64); F = z["F"]; dv = z["dv"].astype(np.float32)
        keep = (tp.query(V)[0] < 13.0)[F].all(1); F = F[keep]; used = np.unique(F); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used)); V, F, dv = V[used], rm[F], dv[used]
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m = m.simplify_quadric_decimation(TRI); V2, F2 = np.asarray(m.vertices), np.asarray(m.triangles)
        dv2 = cKDTree(V).query(V2)[1]; e = np.clip(dv[dv2] * 100, 0, 30); early = (tp.query(V2)[1] < EARLY).astype(np.uint8)
        k = f"{run}_{fr}"; put(k + "_v", q(V2)); put(k + "_f", F2.astype(np.uint16)); put(k + "_e", np.round(e * 8).astype(np.uint8)); put(k + "_y", early)
        dr = z["dr"].astype(np.float32)[ridx]; put(k + "_dr", np.round(np.clip(dr * 100, 0, 30) * 8).astype(np.uint8))
        if run == "laps" and fr == 104: d104 = dr
        if run == "laps" and fr == frames[-1]: lost = ridx[(tp.query(ref[ridx])[1] < EARLY) & (d104 < 0.10) & (dr >= 0.10)]
    print("meshes", run, flush=True)
# lost early points: all reference early points (not only the 25k sample), final LAPS snapshot vs 104
z104 = np.load(CACHE / "snap/laps/snap_0104.npz")["dr"].astype(np.float32); zf = np.load(CACHE / "snap/laps/snap_0588.npz")["dr"].astype(np.float32); early_all = tp.query(ref)[1] < EARLY; lo = np.where(early_all & (z104 < .1) & (zf >= .1))[0]
meta["n_early_good_104"] = int((early_all & (z104 < .1)).sum()); meta["n_lost"] = int(len(lo)); lo = lo[np.random.default_rng(1).choice(len(lo), min(len(lo), 12000), replace=False)]; put("lost_xyz", (ref[lo] * 100).astype(np.int16))
# pool + slices (LAPS only) per dump frame
dfs = [f for f in frames if f <= 584]; meta["dump_frames"] = dfs; hists = []; unc_h = []; edges = np.concatenate([[0], np.logspace(-1.5, 2.0, 41)]); meta["unc_edges"] = edges.tolist()
for fr in dfs:
    d = np.load(RUNS / KEY["laps"][1] / f"dumps/snap_{fr:04d}.npz"); P = d["pool_pos"]; keep = np.where(tp.query(P)[0] < 11)[0]; sel = np.sort(np.random.default_rng(fr).choice(keep, min(NPOOL, len(keep)), replace=False))
    put(f"pool_{fr}_p", q(P[sel].astype(np.float64))); put(f"pool_{fr}_a", d["pool_frame"][sel].astype(np.uint16)); h = np.zeros(589); h[:len(d["pool_frame_hist"])] = d["pool_frame_hist"]; hists.append(h)
    unc_h.append(np.histogram(d["pool_unc"], bins=edges)[0])
    sp = float(d["slice_h_spacing"]); S = d["slice_h_sdf"][::3, ::3]; o = d["slice_h_origin"]; put(f"sh_{fr}", np.where(np.isnan(S), 255, np.round(np.clip(S, -.3, .3) / .6 * 254 + 127)).astype(np.uint8)); meta[f"sh_{fr}_o"] = [float(o[0]), float(o[1]), float(o[2]), sp * 3]
    Sv = d["slice_v_sdf"][::3, ::3]; put(f"sv_{fr}", np.where(np.isnan(Sv), 255, np.round(np.clip(Sv, -.3, .3) / .6 * 254 + 127)).astype(np.uint8)); ov = d["slice_v_origin"]; hd = d["heading"]; meta[f"sv_{fr}_o"] = [float(ov[0]), float(ov[1]), float(ov[2]), sp * 3, float(hd[0]), float(hd[1])]
    meta[f"rob_{fr}"] = [float(x) for x in d["robot_pos"]]; meta[f"tot_{fr}"] = int(d["pool_total"])
put("pool_hist", np.array(hists, np.uint32)); put("unc_hist", np.array(unc_h, np.uint32))
# series for the linked plots
ser = {}
for run in ["laps", "randret", "sampoff", "t50"]:
    r = sm.loc[run]; ser[run] = dict(frame=[int(x) for x in r.index], F10=r.fscore_10cm.round(4).tolist(), P10=r.precision_10cm.round(4).tolist(), R10=r.recall_10cm.round(4).tolist(), early=r.early_recall_10cm.round(4).tolist(), tri=[int(x) for x in r.n_tri])
    f = fg[fg.run == run]; ser[run]["pf"] = [int(x) for x in f.frame]; ser[run]["persist"] = (100 * f.persist10).round(3).tolist()
fm = pd.read_csv(RUNS / "laps_probe/frames.csv"); fs = pd.read_csv(RUNS / "ablation_sampling/frames.csv"); ser["mem"] = dict(frame=fm.frame.tolist()[::4], laps=(fm.mem_alloc_MB / 1024).round(3).tolist()[::4], sampoff=(fs.mem_alloc_MB / 1024).round(3).tolist()[::4])
mt = pd.read_csv(OUT.parent / "metrics.csv").set_index("run"); ser["seeds"] = {k: float(mt.loc[k].fscore_10cm) for k in mt.index}; ser["pool_total"] = [int(ps[(ps.run == "laps") & (ps.frame == f)].pool_total.iloc[0]) for f in dfs]
ser["pool_stats"] = {c: ps[ps.run == "laps"].set_index("frame").loc[dfs][c].round(4).tolist() for c in ("frac_pool_from_first100", "unc_p50", "unc_p99", "frac_unc_above_50", "mean_age_frames")}
meta["series"] = ser; meta["final"] = {k: float(mt.loc["laps"][k]) for k in ("fscore_10cm", "precision_10cm", "recall_10cm", "accuracy_median_m", "chamfer_l1_m")}
defs = pd.read_csv(OUT.parent / "metrics_definitions.csv").values.tolist()
blob = base64.b64encode(bytes(buf)).decode(); print("binary MB", len(buf) / 1e6, "b64 MB", len(blob) / 1e6, "meta keys", len(meta))
plotlyjs = open(os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js"), encoding="utf-8").read()
tmpl = (HERE / "laps_v2_page.html").read_text()
html = tmpl.replace("/*PLOTLYJS*/", plotlyjs).replace("/*META*/", json.dumps(meta)).replace("/*DEFS*/", json.dumps(defs)).replace("/*BLOB*/", blob)
(OUT / "interactive.html").write_text(html, encoding="utf-8"); print("wrote", OUT / "interactive.html", round(len(html) / 1e6, 1), "MB")
