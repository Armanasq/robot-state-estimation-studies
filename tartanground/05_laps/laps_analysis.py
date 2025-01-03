"""LAPS analysis on TartanGround P0000: everything numeric that the report, figures and videos use. CPU only; heavy results cached in 05_laps/cache/ (regenerable).
Stages (python3 laps_analysis.py <stage>, default all):
  snapshots : every mesh snapshot (+ final mesh) of the 5 key runs and the final meshes of the seed runs -> per-snapshot precision/recall/F, per-region (age) recall matrix, early-region persistence,
              per-reference-point distance to the mesh (dr), decimated mesh with per-vertex error (for rendering)          -> cache/snap/<run>/*.npz, cache/snapshot_metrics.csv
  pools     : replay-pool statistics from the dumps (insertion-frame histogram, weights, uncertainty, fraction above threshold)  -> cache/pool_<run>.npz, cache/pool_stats.csv
  inputs    : LiDAR support of every reference point (nearest accumulated scan point, #frames that observed it), local geometry (linearity), range to the trajectory -> cache/ref_features.npz
  tables    : deliverables/metrics.csv (+ metrics_definitions.csv), cache/forgetting_summary.csv, cache/hypotheses.json
Provenance: scans/poses/reference = PROVIDED; the 12 m observable-region reference subset and the region/age bins = DERIVED; meshes, SDF, replay pool, uncertainty, all errors = ESTIMATED / computed here.
Reference: official global RGB cloud via tg_gt.reference(12.0,'lidar0') (2,489,582 points). Mesh -> area-uniform samples; precision = mesh samples (within 12 m of a pose) -> reference; recall = reference -> mesh samples."""
import sys, json, glob, os, re, csv, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "common"))
CACHE = HERE / "cache"; DEL = HERE / "deliverables"; RUNS = ROOT / "runs/laps"
KEY = {"laps": ("LAPS (reliability retention, shipped config)", "laps_probe"), "randret": ("random retention", "ablation_retention"), "sampoff": ("uncertainty sampling off", "ablation_sampling"),
       "randboth": ("random retention + sampling off", "ablation_random"), "t50": ("LAPS, uncertainty threshold 50 (sampling active)", "laps_unc_T50")}
NB = 10; FINAL = 588; T0 = 104                                  # age bins; frame label of the final mesh; snapshot right after the first 100 frames were mapped
def prf(p, r): return 2 * p * r / (p + r) if p + r > 0 else 0.0

# ------------------------------------------------------------------ shared geometry helpers (also imported by laps_report / laps_videos)
def load_ref(): import tg_gt; return tg_gt.reference(12.0, "lidar0")
def load_path(): return np.loadtxt(RUNS / "input/poses.txt")[:, [3, 7, 11]]
def snapshot_files(run_dir):
    fs = sorted(glob.glob(f"{run_dir}/snapshots/mesh_*.ply")); out = [(int(re.findall(r"mesh_(\d+)", f)[0]), f) for f in fs]
    if Path(f"{run_dir}/mesh.ply").exists(): out.append((FINAL, f"{run_dir}/mesh.ply"))
    return out
def plane_section(V, F, n, d):
    """segments (M,2,3) of the intersection of a triangle mesh with the plane n.x = d"""
    s = V @ n - d; sf = s[F]; neg = sf < 0; k = neg.sum(1); idx = np.where((k == 1) | (k == 2))[0]
    if len(idx) == 0: return np.zeros((0, 2, 3))
    Fi = F[idx]; si = s[Fi]; ng = neg[idx]; out = np.zeros((len(idx), 2, 3)); lone = np.where(ng.sum(1) == 1, ng.argmax(1), (~ng).argmax(1))
    ar = np.arange(len(idx)); a = Fi[ar, lone]; b = Fi[ar, (lone + 1) % 3]; c = Fi[ar, (lone + 2) % 3]
    for j, o in enumerate((b, c)):
        t = si[ar, lone] / (si[ar, lone] - s[o]); out[:, j] = V[a] + t[:, None] * (V[o] - V[a])
    return out

# ------------------------------------------------------------------ stage 1: snapshots
_G = {}
def _init():
    from scipy.spatial import cKDTree
    ref = load_ref(); path = load_path(); tp = cKDTree(path); nd, ni = tp.query(ref)
    _G.update(ref=ref, tref=cKDTree(ref), path=path, tp=tp, ref_idx=ni, ref_bin=np.minimum(ni * NB // len(path), NB - 1), early=ni < 100, ref_d=nd)
def _task(a):
    key, label, frame, f = a; import open3d as o3d; from scipy.spatial import cKDTree
    out = CACHE / "snap" / key / f"snap_{frame:04d}.npz"
    if out.exists() and out.with_suffix(".json").exists(): return json.load(open(out.with_suffix(".json")))
    if not _G: _init()
    g = _G; m = o3d.io.read_triangle_mesh(f); area = m.get_surface_area(); n = int(min(3_000_000 if frame == FINAL else 1_500_000, max(200_000, area / 0.02 ** 2)))
    S = np.asarray(m.sample_points_uniformly(n).points); tS = cKDTree(S); dr = tS.query(g["ref"])[0]; ds = g["tref"].query(S)[0]; sd, si = g["tp"].query(S); near = sd < 12.0; sb = np.minimum(si * NB // len(g["path"]), NB - 1)
    row = dict(run=key, frame=frame, n_tri=len(m.triangles), area_m2=area, n_samples=n)
    for k in (5, 10):
        p, r = float((ds[near] < k / 100).mean()), float((dr < k / 100).mean()); row.update({f"precision_{k}cm": p, f"recall_{k}cm": r, f"fscore_{k}cm": prf(p, r)})
        row[f"early_recall_{k}cm"] = float((dr[g["early"]] < k / 100).mean())
        for b in range(NB):
            row[f"rec{k}_bin{b}"] = float((dr[g["ref_bin"] == b] < k / 100).mean()); mb = near & (sb == b); row[f"prec{k}_bin{b}"] = float((ds[mb] < k / 100).mean()) if mb.sum() > 50 else np.nan
    row["accuracy_mean_m"] = float(ds[near].mean()); row["accuracy_median_m"] = float(np.median(ds[near])); row["completeness_mean_m"] = float(dr.mean())
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    if len(F) > 100_000:
        mm = m.simplify_quadric_decimation(100_000); V, F = np.asarray(mm.vertices), np.asarray(mm.triangles)
    dv = g["tref"].query(V)[0]; out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dr=dr.astype(np.float16), V=V.astype(np.float32), F=F.astype(np.int32), dv=dv.astype(np.float16)); json.dump(row, open(out.with_suffix(".json"), "w")); return row
ALIAS_FAIL = set()
ALIAS = {"sampoff": "laps", "randboth": "randret"}      # arms whose meshes are byte-identical to another arm (verified below): the uncertainty-sampling branch is dead code at threshold 980
def stage_snapshots(nproc=10):
    import multiprocessing as mp, filecmp, os
    for a, b in ALIAS.items():                                                  # verify byte identity of every snapshot and the final mesh, then reuse the cache of the twin
        fa, fb = snapshot_files(RUNS / KEY[a][1]), snapshot_files(RUNS / KEY[b][1]); assert [x for x, _ in fa] == [x for x, _ in fb]
        same = [filecmp.cmp(p, q, shallow=False) for (_, p), (_, q) in zip(fa, fb)]; print(f"{a} vs {b}: {sum(same)}/{len(same)} meshes byte-identical", flush=True)
        if all(same):
            tgt = CACHE / "snap" / a
            if not tgt.exists(): (CACHE / "snap").mkdir(parents=True, exist_ok=True); os.symlink(b, tgt)
        else: ALIAS_FAIL.add(a)
    jobs = []
    for k, (lab, d) in KEY.items():
        if k in ALIAS and k not in ALIAS_FAIL: continue
        for fr, f in snapshot_files(RUNS / d): jobs.append((k, lab, fr, f))
    for d in sorted(glob.glob(str(RUNS / "seeds/*/mesh.ply"))): jobs.append((f"seed_{Path(d).parent.name}", "seed", FINAL, d))
    t0 = time.time(); rows = []
    with mp.get_context("fork").Pool(nproc) as p:
        for i, r in enumerate(p.imap(_task, jobs, chunksize=1)):
            rows.append(r)
            if i % 20 == 0: print(f"snapshots {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    for a, b in ALIAS.items():
        if a not in ALIAS_FAIL: rows += [dict(r, run=a) for r in rows if r["run"] == b]
    keys = list(dict.fromkeys(k for r in rows for k in r)); w = csv.DictWriter(open(CACHE / "snapshot_metrics.csv", "w", newline=""), keys); w.writeheader(); w.writerows(rows); print("snapshot_metrics.csv", len(rows))

# ------------------------------------------------------------------ stage 2: replay pools
def stage_pools():
    rows = []; path = load_path()
    for k, (lab, d) in KEY.items():
        fr, H, fu, st = [], [], [], []
        for f in sorted(glob.glob(str(RUNS / d / "dumps/snap_*.npz"))):
            z = np.load(f); i = int(z["frame"]); h = np.zeros(FINAL + 1); h[:i + 1] = z["pool_frame_hist"]; unc = z["pool_unc"]; w = z["pool_weight"]; pf = z["pool_frame"]
            fr.append(i); H.append(h); fu.append(float(z["frac_uncertain_all"]))
            rows.append(dict(run=k, frame=i, pool_total=int(z["pool_total"]), unc_thresh=float(z["unc_thresh"]), frac_unc_above_thresh=float(z["frac_uncertain_all"]), unc_p50=float(np.percentile(unc, 50)), unc_p99=float(np.percentile(unc, 99)), unc_max=float(unc.max()),
                             frac_unc_above_50=float((unc > 50).mean()), frac_unc_above_10=float((unc > 10).mean()), w_mean=float(w.mean()), w_p10=float(np.percentile(w, 10)), w_p90=float(np.percentile(w, 90)),
                             frac_pool_from_first100=float(h[:100].sum() / h.sum()), mean_age_frames=float(((i - np.arange(i + 1)) * h[:i + 1]).sum() / h.sum()), label_mean=float(z["pool_label"].mean()), range_mean_m=float(np.linalg.norm(z["pool_pos"] - path[pf], axis=1).mean()), range_p50_m=float(np.median(np.linalg.norm(z["pool_pos"] - path[pf], axis=1)))))
        np.savez_compressed(CACHE / f"pool_{k}.npz", frames=np.array(fr), hist=np.array(H)); print("pool", k, len(fr), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)); w = csv.DictWriter(open(CACHE / "pool_stats.csv", "w", newline=""), keys); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ stage 3: input support of the reference (H3 and failure cases)
def stage_inputs():
    from scipy.spatial import cKDTree
    ref = load_ref(); P = np.loadtxt(RUNS / "input/poses.txt").reshape(-1, 3, 4); sc = sorted(glob.glob(str(RUNS / "input/scans/*.bin"))); pts, keys = [], []; nel = []; vox = 0.1; t0 = time.time()
    for i, f in enumerate(sc):
        s = np.fromfile(f, "<f4").reshape(-1, 4)[:, :3].astype(np.float64); r = np.linalg.norm(s, axis=1); s = s[(r > 1.5) & (r < 40.0)]            # same range window as the shipped config
        if i in (0, 100, 300, 500): nel.append(len(np.unique(np.round(np.degrees(np.arctan2(s[:, 2], np.hypot(s[:, 0], s[:, 1]))), 1))))
        w = s @ P[i, :, :3].T + P[i, :, 3]; pts.append(np.unique(np.floor(w / 0.03).astype(np.int64), axis=0)); k = np.floor(w / vox).astype(np.int64)
        keys.append(np.unique((k[:, 0] + 4096) * 16777216 * 4096 + (k[:, 1] + 4096) * 4096 + (k[:, 2] + 4096)))                                    # frame-unique voxel keys
    A = np.unique(np.vstack(pts), axis=0).astype(np.float64) * 0.03 + 0.015; print("accumulated scan points", len(A), f"{time.time() - t0:.0f}s", flush=True)
    d_scan = cKDTree(A).query(ref, workers=8)[0]; allk = np.concatenate(keys); uk, cnt = np.unique(allk, return_counts=True); rk = np.floor(ref / vox).astype(np.int64)
    rkey = (rk[:, 0] + 4096) * 16777216 * 4096 + (rk[:, 1] + 4096) * 4096 + (rk[:, 2] + 4096); j = np.clip(np.searchsorted(uk, rkey), 0, len(uk) - 1); obs = np.where(uk[j] == rkey, cnt[j], 0)
    nd, ni = cKDTree(load_path()).query(ref)
    # local geometry on a 600k random subsample (reference density 2 cm; r = 0.15 m neighbourhood)
    rng = np.random.default_rng(0); sub = np.sort(rng.choice(len(ref), 600_000, replace=False)); R = ref[sub].astype(np.float64); tr = cKDTree(R); d, nb = tr.query(R, k=40, distance_upper_bound=0.15, workers=8)
    lin = np.zeros(len(R), np.float32); pla = np.zeros(len(R), np.float32); ok = np.zeros(len(R), bool)
    for a in range(0, len(R), 100_000):
        n_ = nb[a:a + 100_000]; msk = np.isfinite(d[a:a + 100_000]); cnts = msk.sum(1); X = R[np.minimum(n_, len(R) - 1)] * msk[..., None]; mu = X.sum(1) / np.maximum(cnts, 1)[:, None]
        C = np.einsum("nki,nkj->nij", (X - mu[:, None]) * msk[..., None], (X - mu[:, None]) * msk[..., None]) / np.maximum(cnts, 1)[:, None, None]; ev = np.linalg.eigvalsh(C)[:, ::-1]; l1 = np.maximum(ev[:, 0], 1e-12)
        lin[a:a + 100_000] = (ev[:, 0] - ev[:, 1]) / l1; pla[a:a + 100_000] = (ev[:, 1] - ev[:, 2]) / l1; ok[a:a + 100_000] = cnts >= 8
    np.savez_compressed(CACHE / "ref_features.npz", d_scan=d_scan.astype(np.float16), obs=obs.astype(np.int32), near_idx=ni.astype(np.int16), near_dist=nd.astype(np.float16), sub=sub, linearity=lin, planarity=pla, geom_ok=ok, n_unique_elevations=np.array(nel))
    print("inputs done", f"{time.time() - t0:.0f}s", "elevation rings", nel)

# ------------------------------------------------------------------ stage 3b: is the retention weight informative on this data? (repo's own normal estimate + weight formula on the raw scans)
def stage_normals():
    import open3d as o3d; rows = []
    for i in range(0, 589, 60):
        P = np.fromfile(RUNS / f"input/scans/{i:06d}.bin", "<f4").reshape(-1, 4)[:, :3].astype(np.float64); pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pc.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=20))                       # exactly utils/data_loader.py _load_scan
        N = np.asarray(pc.normals); r = np.linalg.norm(P, axis=1); c = np.abs((P / r[:, None] * N).sum(1)); ok = (r > 1.5) & (r < 40.0); w = (r / 40.0) ** 2 + (1 - c) ** 2     # utils/data_sampler.py: sigma_dist^2 + bias_ang^2
        rows.append(dict(frame=i, median_abs_cos=float(np.median(c[ok])), frac_abs_cos_lt_0p2=float((c[ok] < 0.2).mean()), weight_mean=float(w[ok].mean()), weight_std=float(w[ok].std()), range_term_mean=float(((r / 40) ** 2)[ok].mean()), angle_term_mean=float(((1 - c) ** 2)[ok].mean()),
                         spearman_w_range=float(__import__("scipy.stats").stats.spearmanr(w[ok], r[ok])[0])))
    import pandas as pd; df = pd.DataFrame(rows); df.to_csv(CACHE / "normals_check.csv", index=False); print(df.describe().loc[["mean", "min", "max"]].T)

# ------------------------------------------------------------------ stage 4: tables
def load_snapshot_metrics():
    import pandas as pd
    if (CACHE / "snapshot_metrics.csv").exists(): return pd.read_csv(CACHE / "snapshot_metrics.csv")
    return pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(str(CACHE / "snap/*/snap_*.json")))])        # partial assembly while the snapshots stage is still running
def forgetting(run):
    """per-run forgetting numbers from the cached per-reference-point errors (dr).
    persistence(t) = P(ref point of the early region is within 10 cm of the mesh at snapshot t | it was at the snapshot right after frame 100, i.e. frame 104);  forgetting(t) = 1 - persistence.
    CL-style average forgetting over the 10 age bins: mean_b ( max_{t0_b <= t < T} R[b,t] - R[b,T] ), R = recall@10 cm of the reference points of bin b, t0_b = first snapshot after the bin was mapped, T = final."""
    import pandas as pd
    d = CACHE / "snap" / run; fs = sorted(d.glob("snap_*.npz")); frames = [int(f.stem.split("_")[1]) for f in fs]; _init(); early = _G["early"]; good0 = None; out = {}
    D = {fr: np.load(f)["dr"].astype(np.float32) for fr, f in zip(frames, fs) if fr <= FINAL}
    base = D[T0]; g10 = early & (base < 0.10); g5 = early & (base < 0.05); curve = []
    for fr in sorted(D):
        if fr < T0: continue
        curve.append(dict(run=run, frame=fr, early_recall10=float((D[fr][early] < .1).mean()), persist10=float((D[fr][g10] < .1).mean()), persist5=float((D[fr][g5] < .05).mean()),
                          lost10=float(1 - (D[fr][g10] < .1).mean()), early_median_err_m=float(np.median(D[fr][early]))))
    cv = pd.DataFrame(curve); sm = load_snapshot_metrics(); sm = sm[sm.run == run].sort_values("frame"); R = np.array([[sm[f"rec10_bin{b}"].values[i] for i in range(len(sm))] for b in range(NB)]); fr_ = sm.frame.values
    fgt = []
    for b in range(NB):
        end = int((b + 1) * 589 / NB); j0 = int(np.argmax(fr_ >= end)); fin = len(fr_) - 1
        if j0 >= fin: continue
        fgt.append(R[b, j0:fin].max() - R[b, fin])
    last = cv.iloc[-1]
    return cv, dict(run=run, persist10_final=last.persist10, persist5_final=last.persist5, persist10_min=cv.persist10.min(), forgetting10_final=1 - last.persist10, forgetting10_max=1 - cv.persist10.min(),
                    early_recall10_t0=cv.early_recall10.iloc[0], early_recall10_final=last.early_recall10, avg_forgetting_bins=float(np.mean(fgt)), max_forgetting_bin=float(np.max(fgt)),
                    persist10_mean_over_time=float(cv.persist10.mean()))
def stage_tables():
    import pandas as pd
    sm = load_snapshot_metrics(); fg_rows, curves = [], []
    for k in KEY:
        cv, s = forgetting(k); curves.append(cv); fg_rows.append(s)
    pd.concat(curves).to_csv(CACHE / "forgetting_curves.csv", index=False); fg = pd.DataFrame(fg_rows); fg.to_csv(CACHE / "forgetting_summary.csv", index=False)
    # final-mesh table from the official evaluation json of every run (seeds included)
    runs = [(k, lab, d) for k, (lab, d) in KEY.items()] + [(f"seed_{Path(p).parent.name}", "seed run", f"seeds/{Path(p).parent.name}") for p in sorted(glob.glob(str(RUNS / "seeds/*/metrics.json")))]
    rows = []
    for k, lab, d in runs:
        mj = RUNS / d / "metrics.json"
        if not mj.exists(): continue
        m = json.load(open(mj)); o = m["official"]; s = json.load(open(RUNS / d / "run_summary.json")); fm = pd.read_csv(RUNS / d / "frames.csv")
        r = dict(run=k, description=lab, dir=d, seed=(int(re.findall(r"_s(\d+)", d)[0]) if "seeds/" in d else 42), uncertainty_threshold=(50.0 if "T50" in d or k == "t50" else 980.0),
                 retention=("random" if k in ("randret", "randboth") else "reliability"), uncertainty_sampling_flag=("off" if k in ("sampoff", "randboth") else "on"), n_triangles=m["n_triangles"])
        for kk in ("precision_5cm", "recall_5cm", "fscore_5cm", "precision_10cm", "recall_10cm", "fscore_10cm", "accuracy_mean_m", "accuracy_median_m", "accuracy_rmse_m", "completeness_mean_m", "completeness_median_m", "chamfer_l1_m"): r[kk] = o[kk]
        r.update(proxy_fscore_10cm=m["proxy"]["fscore_10cm"], mapping_wall_s=s["mapping_wall_s"], mean_frame_s=s["mean_frame_s"], peak_gpu_alloc_MB=s["peak_mem_alloc_MB"], final_pool_samples=s["final_pool"], end_gpu_alloc_MB=float(fm.mem_alloc_MB.iloc[-1]))
        f = fg[fg.run == k]
        if len(f):
            for c in ("persist10_final", "forgetting10_final", "forgetting10_max", "early_recall10_t0", "early_recall10_final", "avg_forgetting_bins", "max_forgetting_bin"): r[c] = float(f[c].iloc[0])
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(DEL / "metrics.csv", index=False)
    defs = [("precision_Xcm / accuracy", "fraction of mesh samples (area-uniform; only samples within 12 m of a trajectory pose, the region the reference exists for) within X cm of the official reference cloud"),
            ("recall_Xcm / completeness", "fraction of reference points (official global cloud within 12 m of the trajectory = observable region, DERIVED subset) within X cm of a mesh sample"),
            ("fscore_Xcm", "2PR/(P+R)"), ("accuracy_mean/median/rmse_m", "mesh sample -> reference distance statistics (same sample set as precision)"), ("completeness_mean/median_m", "reference -> mesh distance statistics"),
            ("chamfer_l1_m", "0.5 (accuracy_mean + completeness_mean)"), ("proxy_fscore_10cm", "legacy score against the depth-derived proxy GT (front camera region only); kept for continuity, not used for conclusions"),
            ("persist10_final", "forgetting metric: of the early-region reference points (nearest pose index < 100) that were within 10 cm of the mesh at the snapshot after frame 100 (frame 104), the fraction still within 10 cm at the final mesh"),
            ("forgetting10_final / _max", "1 - persist10 at the final mesh / at its worst snapshot"), ("avg_forgetting_bins / max_forgetting_bin", "continual-learning forgetting over 10 trajectory-age bins: max over later snapshots of bin recall@10cm minus final recall@10cm, averaged / maximised over bins"),
            ("early_recall10_t0 / _final", "recall@10 cm of the early region at frame 104 / final (net change = forgetting minus later improvement)"),
            ("mapping_wall_s, mean_frame_s", "per-frame wall time of process_frame + train_frame summed over 589 frames (excludes snapshot meshing); the GPU was shared with other jobs, so ABSOLUTE times are upper bounds and cross-run time differences are NOT attributable to the method"),
            ("peak_gpu_alloc_MB / end_gpu_alloc_MB", "torch.cuda max_memory_allocated over the run / memory_allocated after the last frame (excludes the CUDA context)"),
            ("seed", "random_seed of the run (42 = main runs; seeds 1 and 2 = repeat runs without snapshots)")]
    pd.DataFrame(defs, columns=["column", "definition"]).to_csv(DEL / "metrics_definitions.csv", index=False); print(df[["run", "fscore_10cm", "fscore_5cm", "forgetting10_final"]].to_string())

if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True); DEL.mkdir(exist_ok=True); st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("snapshots", stage_snapshots), ("pools", stage_pools), ("inputs", stage_inputs), ("normals", stage_normals), ("tables", stage_tables)):
        if st in ("all", name): fn()
