"""ScaRF-SLAM analysis on TartanGround P0000 (file mode: poses are INPUTS and never change; no loop closure on poses).
Recomputes, from the raw outputs under runs/scarf_slam/e/<run>/, every number reported in evaluation.md:
  * reconstruction vs the OFFICIAL reference cloud (observable region = points <= 12 m from the trajectory; derived subset): accuracy / completeness / precision / recall / F1 at 3-5-10 cm,
    Chamfer-L1 = 0.5 (mean accuracy + mean completeness), 'whole' completeness (all reference points) and 'viewed' completeness (reference points visible in the mapped keyframes, exact depth test)
  * depth of the 146 keyframes vs the PROVIDED planar depth (sky / far field > 100 m masked): AbsRel, RMSE, delta<1.25 (raw DA3, after ScaRF frame scale, and median-aligned)
  * submaps before / after scale correction, scale applied vs the oracle scale (best scale about the anchor, uses the reference: a diagnostic, never an input)
  * pose-source accuracy (ATE), runtime and GPU memory from run_stats.json, an oracle row built from the PROVIDED depth + GT poses (the floor of what this metric can see)
Outputs: deliverables/{metrics.csv, metrics_definitions.csv, per_keyframe_depth.csv, per_submap.csv, per_link.csv, error_by_class.csv, f_curves.csv, depth_by_range.csv} and cache/ (regenerable, used by figures + videos).
Usage: python3 scarf_analysis.py [run ...]  (runs sequentially; each run writes cache/part_<run>.pkl)   then   python3 scarf_analysis.py --merge   (builds the csvs). Without arguments: all runs + merge."""
import sys, json, time, glob
from pathlib import Path
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_metrics as M, tg_gt
RUNS = ROOT / "runs/scarf_slam"; E = RUNS / "e"; HERE = Path(__file__).resolve().parent; DEL = HERE / "deliverables"; CACHE = HERE / "cache"; DEL.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
NAMES = {"gt_main": "GT poses, frame+submap scale (default)", "gt_no_submap_scale": "GT poses, frame scale only", "gt_no_scale_opt": "GT poses, no scale optimisation",
         "pert_0.1m_1deg": "GT + noise 0.1 m / 1 deg", "pert_0.3m_3deg": "GT + noise 0.3 m / 3 deg", "kiss": "KISS-ICP poses (estimated)"}
TH = (0.03, 0.05, 0.10); REF_R = 12.0; SKY = 100.0; DEPTH_RES = 504; RBINS = [0, 2, 4, 6, 8, 12, 20, 40, 100]
seq = T.TartanGroundSeq(); Tcam = G.T_world_cam(G.T_world_body(seq.pose7())); path = Tcam[:, :3, 3]

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def key_t(k): return int(k[:10]) + int(k[11:]) / 1e9
def load_poses(run):
    P = np.loadtxt(E / run / "recon/gt/poses_da.txt"); Tm = np.tile(np.eye(4), (len(P), 1, 1)); Tm[:, :3, :3] = Rot.from_quat(P[:, 4:8]).as_matrix(); Tm[:, :3, 3] = P[:, 1:4]
    ids = np.array([int(np.argmin(np.abs(seq.t - t))) for t in P[:, 0]]); assert np.abs(seq.t[ids] - P[:, 0]).max() < 2e-3; return P[:, 0], ids, Tm
def sim3_align(Tm, ids):
    pc = lambda T_: np.concatenate([T_[:, :3, 3]] + [T_[:, :3, 3] + T_[:, :3, a] for a in range(3)]); return M.umeyama(pc(Tm), pc(Tcam[ids]), with_scale=True)
def apply(X, al): s, R, t = al; return (X @ R.T) * s + t

def ref_data():
    f = CACHE / "ref.npz"
    if f.exists(): return dict(np.load(f))
    import open3d as o3d
    ref = tg_gt.reference(REF_R, "world"); pc = o3d.io.read_point_cloud(str(tg_gt.OG / "HQWesternSaloon_rgb_pcd/HQWesternSaloon_rgb.pcd")); X = np.asarray(pc.points); keep = cKDTree(path).query(X)[0] < REF_R
    Xk = X[keep].astype(np.float32); assert np.array_equal(Xk, ref), "reference ordering mismatch"; rgb = (np.asarray(pc.colors)[keep] * 255).astype(np.uint8)
    Xs, cs = tg_gt.region(30, "world"); d, i = cKDTree(Xs).query(ref, workers=8); cls = cs[i].astype(np.uint8); cls[d > 0.05] = 255          # DERIVED: NN label transfer from the official semantic cloud
    np.savez(f, xyz=ref, rgb=rgb, cls=cls); return dict(xyz=ref, rgb=rgb, cls=cls)

def visible(pts, ids, zmax=REF_R, tol=0.15):
    vis = np.zeros(len(pts), bool)
    for k in ids:
        Tk = Tcam[k]; d = seq.depth(k); Pc = (pts - Tk[:3, 3]) @ Tk[:3, :3]; z = Pc[:, 2]; ok = (z > 0.3) & (z < zmax); zz = np.where(ok, z, 1)
        u = np.round(Pc[:, 0] / zz * T.FX + T.CX).astype(int); v = np.round(Pc[:, 1] / zz * T.FY + T.CY).astype(int); ok &= (u >= 0) & (u < 640) & (v >= 0) & (v < 640)
        vis |= ok & (np.abs(d[np.clip(v, 0, 639), np.clip(u, 0, 639)] - z) < tol)
    return vis

def scores(dA, dC, sfx=""):
    r = {f"accuracy_mean_m": float(dA.mean()), "accuracy_median_m": float(np.median(dA)), f"completeness_mean_m{sfx}": float(dC.mean()), f"completeness_median_m{sfx}": float(np.median(dC))}
    for th in TH:
        n = f"{int(round(th * 100))}cm"; p, q = float((dA < th).mean()), float((dC < th).mean()); r[f"precision_{n}"] = p; r[f"recall_{n}{sfx}"] = q; r[f"f1_{n}{sfx}"] = 2 * p * q / (p + q) if p + q else 0.0
    r[f"chamfer_l1_m{sfx}"] = 0.5 * (r["accuracy_mean_m"] + r[f"completeness_mean_m{sfx}"]); r[f"chamfer_l1_median_m{sfx}"] = 0.5 * (r["accuracy_median_m"] + r[f"completeness_median_m{sfx}"]); return r

def recon_eval(X, vis, name, save=True):
    """X: recon points in the GT world (aligned). Returns metrics, curves, dA, Xr; saves the sub-sampled error cloud for figures / videos."""
    Xr = X[cKDTree(path).query(X, workers=8)[0] <= REF_R]; ref = ref_data()["xyz"]; dA = cKDTree(ref).query(Xr, workers=8)[0]; dC = cKDTree(Xr).query(ref, workers=8)[0]
    m = dict(n_recon=len(Xr), n_ref_whole=len(dC), n_ref_viewed=int(vis.sum())); m.update(scores(dA, dC)); v = scores(dA, dC[vis], "_viewed"); m.update({k: x for k, x in v.items() if "viewed" in k}); m["viewed_frac"] = float(vis.mean())
    if save:
        rng = np.random.default_rng(0); sel = np.sort(rng.choice(len(Xr), min(2_500_000, len(Xr)), replace=False))
        np.savez(CACHE / f"recon_{name}.npz", xyz=Xr[sel].astype(np.float32), err=dA[sel].astype(np.float16), dC=dC.astype(np.float16), vis=vis)
    edges = np.arange(0.005, 0.3001, 0.005); curves = pd.DataFrame(dict(run=name, thr_m=edges, precision=[(dA < e).mean() for e in edges], recall_whole=[(dC < e).mean() for e in edges], recall_viewed=[(dC[vis] < e).mean() for e in edges]))
    return m, curves, dA, Xr, dC

def fscale(z): f = np.ravel(z["frame_scale"]); return float(f[0]) if len(f) else 1.0          # empty when the frame-scale step is off

def depth_eval(run, gtd):
    """per keyframe: DA3 depth (504x504, after DA3's own pose-scale alignment) vs PROVIDED planar depth; mask = GT in (0.3, 100) m"""
    rows, rng_rows = [], []
    for f in sorted(glob.glob(str(E / run / "depth/*.npz"))):
        z = np.load(f); k = int(np.argmin(np.abs(seq.t - float(z["t"])))); g = gtd(k); p = z["depth"].astype(np.float32); fs = fscale(z)
        valid = (g > 0.3) & (g < SKY); row = dict(run=run, frame=k, t=float(z["t"]), key=str(z["key"]), frame_scale=fs, valid_frac=float(valid.mean()), sky_frac=float((g >= SKY).mean()))
        def met(pp, msk, sfx):
            gg, q = g[msk], pp[msk]; r = np.maximum(q / gg, gg / q); row[f"absrel{sfx}"] = float(np.mean(np.abs(q - gg) / gg)); row[f"rmse{sfx}"] = float(np.sqrt(np.mean((q - gg) ** 2))); row[f"delta125{sfx}"] = float(np.mean(r < 1.25))
        met(p, valid, "_raw"); met(p * fs, valid, ""); so = float(np.median(g[valid] / p[valid])); row["scale_oracle"] = so; met(p * so, valid, "_medaligned"); met(p * fs, valid & (g < REF_R), "_near12"); rows.append(row)
        gv, pv = g[valid], (p * fs)[valid]; b = np.digitize(gv, RBINS[1:-1]); err = np.abs(pv - gv) / gv
        for bi in range(len(RBINS) - 1): rng_rows.append(dict(run=run, range_lo_m=RBINS[bi], range_hi_m=RBINS[bi + 1], n=int((b == bi).sum()), absrel_sum=float(err[b == bi].sum())))
    rr = pd.DataFrame(rng_rows).groupby(["run", "range_lo_m", "range_hi_m"], as_index=False).sum(); rr["absrel"] = rr.absrel_sum / rr.n.clip(lower=1); return pd.DataFrame(rows), rr.drop(columns="absrel_sum")

def submap_eval(run, al, rtree, cap=30000):
    """errors before / after the submap-scale step on a fixed random subsample (<= cap points per submap, seed 0, <= 12 m); oracle scale = argmin over s of the median distance of c + s (p - c) to the reference (c = anchor camera centre)"""
    from scipy.optimize import minimize_scalar
    s = np.load(E / run / "submaps.npz"); keys = list(s["submap_keys"]); P = np.loadtxt(E / run / "recon/gt/poses_da.txt"); idx_all = s["submap_idx"]; rng = np.random.default_rng(0); keep = []
    for j in range(len(keys)): i = np.flatnonzero(idx_all == j); keep.append(np.sort(rng.choice(i, min(cap, len(i)), replace=False)))
    keep = np.concatenate(keep); b = apply(s["pts_before"][keep].astype(np.float64), al); a = apply(s["pts_after"][keep].astype(np.float64), al); idx = idx_all[keep]
    near = cKDTree(path).query(a, workers=8)[0] <= REF_R; eb = np.full(len(b), np.nan, np.float32); ea = eb.copy(); eb[near] = rtree.query(b[near], workers=8)[0]; ea[near] = rtree.query(a[near], workers=8)[0]; rows = []
    for j, k in enumerate(keys):
        m = (idx == j) & near; i = np.argmin(np.abs(P[:, 0] - key_t(k))); c = apply(P[i:i + 1, 1:4], al)[0]; sc = float(s["scales"][j]); pj = b[m]; sub = pj[rng.choice(len(pj), min(4000, len(pj)), replace=False)]
        med = lambda g: float(np.median(rtree.query(c + g * (sub - c), workers=8)[0])); o = minimize_scalar(med, bounds=(0.8, 1.3), method="bounded", options=dict(xatol=2e-3))
        rows.append(dict(run=run, submap=j, key=k, t_anchor=key_t(k), n_pts=int(m.sum()), scale_applied=sc, scale_oracle=float(o.x), med_err_before=float(np.median(eb[m])), med_err_after=float(np.median(ea[m])), mean_err_before=float(eb[m].mean()), mean_err_after=float(ea[m].mean()),
                         med_err_oracle_sub=float(o.fun), med_err_at1_sub=med(1.0), med_err_applied_sub=med(sc), moved_max_m=float(np.linalg.norm(a[idx == j] - b[idx == j], axis=1).max())))
    np.savez(CACHE / f"sub_{run}.npz", eb=eb.astype(np.float16), ea=ea.astype(np.float16), idx=idx, near=near, keep=keep); return pd.DataFrame(rows), (np.nanmedian(eb), np.nanmedian(ea), np.nanmean(eb), np.nanmean(ea))

def submap_sample(run, cap=None):
    """the saved submap subsample of a run (needs cache/sub_<run>.npz): aligned GT-world points before / after the scale step, colours, submap index, errors; optional further thinning to <= cap per submap"""
    s = np.load(E / run / "submaps.npz"); c = np.load(CACHE / f"sub_{run}.npz"); _, ids, Tm = load_poses(run); al = sim3_align(Tm, ids); sel = np.flatnonzero(c["near"])
    if cap:
        rng = np.random.default_rng(0); sel = np.concatenate([np.sort(rng.choice(i, min(cap, len(i)), replace=False)) for i in (np.flatnonzero((c["idx"] == j) & c["near"]) for j in range(len(s["scales"])))])
    k = c["keep"][sel]; return dict(before=apply(s["pts_before"][k].astype(np.float64), al), after=apply(s["pts_after"][k].astype(np.float64), al), rgb=s["colors"][k] / 255.0, idx=c["idx"][sel], eb=c["eb"][sel].astype(np.float32), ea=c["ea"][sel].astype(np.float32), scales=s["scales"], keys=list(s["submap_keys"]))

def oracle_cloud(ids, stride=3):
    """oracle row: PROVIDED depth back-projected with GT poses, every `stride`-th pixel, <= 12 m. Shows the floor of this metric (reference/sensor discretisation), not a method"""
    P = []
    for k in ids:
        d = seq.depth(k)[::stride, ::stride]; v, u = np.mgrid[0:640:stride, 0:640:stride]; m = (d > 0.3) & (d < REF_R); z = d[m]
        Xc = np.stack([(u[m] - T.CX) * z / T.FX, (v[m] - T.CY) * z / T.FY, z], 1); P.append(Xc @ Tcam[k][:3, :3].T + Tcam[k][:3, 3])
    return np.concatenate(P)

def one_run(run, ref, rtree, gtd, old):
    import open3d as o3d, pickle
    ts, ids, Tm = load_poses(run); al = sim3_align(Tm, ids); log(run, "keyframes", len(ids), "sim3 scale", round(al[0], 4)); vis = visible(ref["xyz"], ids); log("  visibility done", vis.mean())
    X = apply(np.asarray(o3d.io.read_point_cloud(str(next((E / run / "recon/gt").glob("pts_global*.pcd")))).points), al); m, cv, dA, Xr, dC = recon_eval(X, vis, run); del X
    a = M.ate(Tm, Tcam[ids]); rot = M.rot_error_deg(Tm, Tcam[ids]); st = json.load(open(E / run / "run_stats.json"))
    m.update(run=run, description=NAMES[run], pose_source={"kiss": "ESTIMATED (KISS-ICP)", "pert_0.1m_1deg": "GT + synthetic noise", "pert_0.3m_3deg": "GT + synthetic noise"}.get(run, "PROVIDED (GT)"), n_keyframes=len(ids),
             ate_anchored_m=a["anchored"], ate_se3_m=a["se3"], ate_sim3_m=a["sim3"], sim3_scale=a["sim3_scale"], path_ratio=a["path_ratio"], rot_err_median_deg=float(np.median(rot)), rot_err_mean_deg=float(rot.mean()),
             run_time_s=st["run_time_s"], peak_gpu_allocated_mib=st["peak_gpu_allocated_mib"], peak_gpu_reserved_mib=st["peak_gpu_reserved_mib"], t_da3_s=st["model_inference_time"], t_featmatch_s=st["feature_match_time"],
             t_frame_scale_s=st["frame_scale_opt_time"], t_submap_scale_s=st["submap_scale_opt_time"], t_fusion_s=st["fuse_pts_time"], n_submaps=st["n_submaps"])
    chk = max(abs(m[k] - old.loc[run, k]) for k in ("f1_5cm", "f1_5cm_viewed", "precision_3cm", "recall_10cm", "chamfer_l1_m", "accuracy_median_m")); m["max_abs_diff_vs_experiment_csv"] = float(chk); log("  check vs metrics_all.csv, max |diff| =", chk)
    d, r_ = depth_eval(run, gtd); sm, sstat = submap_eval(run, al, rtree); sc = sm.scale_applied.values
    m.update(submap_scale_min=float(sc.min()), submap_scale_max=float(sc.max()), submap_scale_std=float(sc.std()), submap_med_err_before_m=float(sstat[0]), submap_med_err_after_m=float(sstat[1]), submap_mean_err_before_m=float(sstat[2]), submap_mean_err_after_m=float(sstat[3]),
             depth_absrel_mean=float(d.absrel.mean()), depth_absrel_raw_mean=float(d.absrel_raw.mean()), depth_rmse_mean_m=float(d.rmse.mean()), depth_delta125_mean=float(d.delta125.mean()), depth_absrel_near12_mean=float(d.absrel_near12.mean()), depth_absrel_medaligned_mean=float(d.absrel_medaligned.mean()))
    part = dict(rows=[m], curves=[cv], dep=d, dr=r_, sub=sm, cls=None); log("  done", {k: round(m[k], 4) for k in ("f1_5cm", "f1_5cm_viewed", "chamfer_l1_m", "depth_absrel_mean")})
    if run == "gt_main":                                  # per-class accuracy / completeness (class of the nearest official semantic point: DERIVED) and the oracle-depth row
        part["cls"] = None          # per-class table: class_table(), computed in merge()
        mo, cvo, *_ = recon_eval(oracle_cloud(ids), vis, "oracle_gt_depth", save=False); mo.update(run="oracle_gt_depth", description="PROVIDED depth + GT poses back-projected (stride 3): floor of the metric, not a method", pose_source="PROVIDED (GT)", n_keyframes=len(ids)); part["rows"].append(mo); part["curves"].append(cvo); log("  oracle", mo["f1_5cm"], mo["precision_3cm"], mo["f1_5cm_viewed"])
    pickle.dump(part, open(CACHE / f"part_{run}.pkl", "wb"))

def class_table(min_pts=1500):
    """accuracy by semantic class: each recon point (2.5 M random sample of the <= 12 m cloud) takes the class of its NEAREST reference point (DERIVED label transfer from the official semantic cloud); completeness over viewed reference points by their own class"""
    ref = ref_data(); r = np.load(CACHE / "recon_gt_main.npz"); X, e, dC, vis = r["xyz"].astype(np.float64), r["err"].astype(np.float32), r["dC"].astype(np.float32), r["vis"]; _, ii = cKDTree(ref["xyz"]).query(X, workers=8); cA = ref["cls"][ii]; names = tg_gt.id_to_name(); rows = []
    for c in np.unique(ref["cls"]):
        mc, ma = (ref["cls"] == c) & vis, cA == c
        if mc.sum() < 2000 or ma.sum() < min_pts: continue
        rows.append(dict(cls=int(c), name={255: "no semantic pt < 5 cm", 0: "unlabelled (id 0)"}.get(int(c), names.get(int(c), "unlabelled")), n_ref_viewed=int(mc.sum()), n_recon_sample=int(ma.sum()), accuracy_median_m=float(np.median(e[ma])), accuracy_mean_m=float(e[ma].mean()), precision_5cm=float((e[ma] < .05).mean()), completeness_median_m=float(np.median(dC[mc])), recall_5cm_viewed=float((dC[mc] < .05).mean())))
    return pd.DataFrame(rows).sort_values("n_ref_viewed", ascending=False)

def merge():
    import pickle
    parts = {r: pickle.load(open(CACHE / f"part_{r}.pkl", "rb")) for r in NAMES if (CACHE / f"part_{r}.pkl").exists()}; missing = [r for r in NAMES if r not in parts]
    if missing: print("MISSING parts", missing)
    order = list(NAMES) + ["oracle_gt_depth"]; rows = pd.DataFrame([x for p in parts.values() for x in p["rows"]]); rows["o"] = rows.run.map(order.index); rows.sort_values("o").drop(columns="o").to_csv(DEL / "metrics.csv", index=False)
    pd.concat([p["dep"] for p in parts.values()]).to_csv(DEL / "per_keyframe_depth.csv", index=False); pd.concat([p["dr"] for p in parts.values()]).to_csv(DEL / "depth_by_range.csv", index=False); pd.concat([p["sub"] for p in parts.values()]).to_csv(DEL / "per_submap.csv", index=False)
    pd.concat([c for p in parts.values() for c in p["curves"]]).to_csv(DEL / "f_curves.csv", index=False)
    if "gt_main" in parts: class_table().to_csv(DEL / "error_by_class.csv", index=False)
    # covisibility links of the (identical-configuration) first run out/ : real graph, real match counts
    man = json.load(open(RUNS / "opt_graph_f1_s1_p1_b6_s6_o1/manifest.json")); sc_man = {k: v["scale"] for k, v in man["submaps"].items()}; lk = []
    for pk, v in man["matches"]["covisible_frame_pairs_by_submap"].items():
        a_, b_ = v["submap_key_a"], v["submap_key_b"]; n_in = []
        for fa, fb in v["frame_pairs"]:
            f = RUNS / f"opt_graph_f1_s1_p1_b6_s6_o1/matches/{fa}-{fb}.npz"
            if f.exists(): n_in.append(int(np.load(f)["num_inlier_matches"]))
        lk.append(dict(submap_a=a_, submap_b=b_, t_a=key_t(a_), t_b=key_t(b_), n_frame_pairs=len(v["frame_pairs"]), inliers_total=int(sum(n_in)), inliers_max=int(max(n_in)) if n_in else 0, scale_a=sc_man[a_], scale_b=sc_man[b_]))
    pd.DataFrame(lk).to_csv(DEL / "per_link.csv", index=False)
    sm0 = np.load(E / "gt_main/submaps.npz"); log("first-run manifest scale vs e/gt_main scale, max |diff|:", max(abs(sc_man[k] - v) for k, v in zip(sm0["submap_keys"], sm0["scales"]))); write_definitions(); log("merged", list(parts))

def main(args):
    if args == ["--merge"]: return merge()
    t0 = time.time(); ref = ref_data(); rtree = cKDTree(ref["xyz"]); log("reference", ref["xyz"].shape); gtc = {}
    def gtd(k):
        if k not in gtc: gtc[k] = cv2.resize(seq.depth(k), (DEPTH_RES, DEPTH_RES), interpolation=cv2.INTER_NEAREST)
        return gtc[k]
    old = pd.read_csv(RUNS / "metrics_all.csv").set_index("run")
    for run in (args or list(NAMES)): one_run(run, ref, rtree, gtd, old); log(f"{run} finished {time.time() - t0:.0f}s")
    if not args: merge()

DEFS = [("accuracy_mean_m / _median_m", "mean / median over recon points of the distance to the nearest OFFICIAL reference point; recon points restricted to <= 12 m (3D) of any GT trajectory position"),
        ("completeness_mean_m / _median_m", "same, reference -> nearest recon point. 'whole' (no suffix) = all 2,489,582 reference points of the observable region; '_viewed' = reference points visible in a mapped keyframe (project with GT pose, |depth - z| < 0.15 m, z <= 12 m)"),
        ("precision_{3,5,10}cm", "fraction of recon points within the threshold of the reference"), ("recall_{3,5,10}cm[_viewed]", "fraction of reference points (whole / viewed) within the threshold of a recon point"),
        ("f1_{3,5,10}cm[_viewed]", "2PR/(P+R) with the matching recall"), ("chamfer_l1_m[_viewed]", "0.5 * (mean accuracy + mean completeness) in metres (L1 distance, not squared)"),
        ("ate_anchored_m / ate_se3_m / ate_sim3_m", "RMSE of the pose source vs GT camera centres of the mapped keyframes: first pose anchored / best SE(3) / best Sim(3). The map is scored after the Sim(3) alignment of the pose-source world to GT (fit on camera centres + axis points)"),
        ("sim3_scale, path_ratio", "scale of the Sim(3) fit; estimated / GT path length"), ("rot_err_{median,mean}_deg", "angle of GT^T est rotation per keyframe in the raw (unaligned) world: ~0 for GT inputs"),
        ("depth_absrel_mean", "mean over keyframes of mean |pred - gt| / gt after ScaRF's frame scale; pixels with GT in (0.3, 100) m (sky / far field > 100 m masked); DA3 504x504 vs GT resized (nearest) to 504"),
        ("depth_absrel_raw_mean", "same without the frame scale (raw DA3 output after DA3's own pose-scale alignment)"), ("depth_absrel_medaligned_mean", "per-frame median-scale-aligned AbsRel (scale-free structure error)"),
        ("depth_rmse_mean_m, depth_delta125_mean", "RMSE in metres; fraction of pixels with max(pred/gt, gt/pred) < 1.25"), ("depth_absrel_near12_mean", "AbsRel restricted to GT <= 12 m (the evaluated region)"),
        ("submap_scale_{min,max,std}", "per-submap scale ScaRF applies about the anchor camera centre (verified |after - (c + s (before - c))| < 1.2e-5 m)"), ("submap_med_err_{before,after}_m", "median distance to the reference of the (every 8th) submap points before / after the submap scale step"),
        ("run_time_s, peak_gpu_*_mib, t_*_s", "from run_stats.json of the experiment; GPU was shared (flock): wall times are NOT a benchmark. peak_gpu_allocated = torch max_memory_allocated during mapping (model + DA3 + matcher)"),
        ("max_abs_diff_vs_experiment_csv", "max |this recomputation - runs/scarf_slam/metrics_all.csv| over f1_5cm, f1_5cm_viewed, precision_3cm, recall_10cm, chamfer_l1_m, accuracy_median_m"),
        ("oracle_gt_depth row", "PROVIDED depth back-projected with GT poses every 3rd pixel (<= 12 m): what a perfect-depth cloud scores on this metric (reference discretisation, depth/reference mismatch); not a method")]
def write_definitions(): pd.DataFrame(DEFS, columns=["column", "definition"]).to_csv(DEL / "metrics_definitions.csv", index=False)

if __name__ == "__main__": main(sys.argv[1:] or list(NAMES))
