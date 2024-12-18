"""FoundationVIO v2 data prep: builds the cached arrays the v2 renderers share (display frame = world NED * diag(1,-1,-1) => z up).
 ref     : OFFICIAL reference cloud (RGB, region <= 12 m of the path), 4 cm voxel, normals, upper storey clipped for display (z > 3.4 m) = PROVIDED geometry, DERIVED subset
 clouds  : per run, per-frame clouds of the repo output, SE(3)-aligned to GT (scale not absorbed), 12 cm voxel dedupe keeping the first frame that saw each voxel
 batches : the 6 logged before/after fusion batches, 'before' = model units rigidly fitted to GT positions, 'after' = metric cloud, Sim(3) between them for the morph
python fvio_v2_prep.py -> $FVIO_V2_CACHE/*.npz"""
import sys, os, glob, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import fvio_analysis as A, tg_data as T, tg_geom as G, tg_gt
from tg_metrics import umeyama
CACHE = Path(os.environ.get("FVIO_V2_CACHE", "/tmp/tg_scratch/fvio_v2/cache")); CACHE.mkdir(parents=True, exist_ok=True); D = np.array([1, -1, -1.0])

def build_ref():
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(ROOT / "data/official_gt/HQWesternSaloon_rgb_pcd/HQWesternSaloon_rgb.pcd")); X = np.asarray(pc.points); C = np.asarray(pc.colors)
    P = G.T_world_body(T.TartanGroundSeq().pose7())[:, :3, 3]; m = cKDTree(P).query(X)[0] < 12.0; Xd = X[m] * D
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Xd)); p.colors = o3d.utility.Vector3dVector(C[m]); p = p.voxel_down_sample(0.04)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.2, 24)); p.orient_normals_towards_camera_location(((P * D).mean(0)) + [0, 0, 3])
    Xr, Cr, Nr = np.asarray(p.points), np.asarray(p.colors), np.asarray(p.normals); k = Xr[:, 2] < 3.4
    np.savez(CACHE / "ref.npz", X=Xr[k].astype(np.float32), C=Cr[k].astype(np.float32), N=Nr[k].astype(np.float32)); print("ref", k.sum())

def build_clouds(run, vox=0.12):
    import open3d as o3d
    r = A.load_run(run); m, al = A.metrics_for(r); fs = sorted(glob.glob(str(r["dir"] / "slam_clouds_downsampled/cloud_*.ply"))); Xs, Cs, Ks = [], [], []
    for f in fs:
        _, s, ns = Path(f).stem.split("_"); k = int(round((int(s) + int(ns) * 1e-9) * T.IMG_HZ)); pc = o3d.io.read_point_cloud(f); X = np.asarray(pc.points) @ al["R"].T + al["t"]
        Xs.append((X * D).astype(np.float32)); Cs.append((np.asarray(pc.colors) if pc.has_colors() else np.full((len(X), 3), .7)).astype(np.float32)); Ks.append(np.full(len(X), k, np.int16))
    X, C, K = np.concatenate(Xs), np.concatenate(Cs), np.concatenate(Ks); keep = np.linalg.norm(X - X.mean(0), axis=1) < 40
    X, C, K = X[keep], C[keep], K[keep]; _, u = np.unique(np.floor(X / vox).astype(np.int64), axis=0, return_index=True); u.sort(); X, C, K = X[u], C[u], K[u]
    ref = np.load(CACHE / "ref_full.npy"); d = cKDTree(ref).query(X)[0].astype(np.float32)          # accuracy: distance to the OFFICIAL reference (region <= 12 m)
    np.savez(CACHE / f"cloud_{run}.npz", X=X, C=C, K=K, dist=d); print(run, len(X), "median dist", np.median(d)); return X

def build_batches():
    r = A.load_run("slam"); m, al = A.metrics_for(r); ref = np.load(CACHE / "ref_full.npy"); tree = cKDTree(ref); seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); P_w = Twb[:, :3, 3]; out = {}
    for f in sorted(glob.glob(str(A.RUNS / "slam/before_after/batch_*.npz"))):
        z = np.load(f); b = int(Path(f).stem.split("_")[1]); after = z["after_world_m"] @ al["R"].T + al["t"]; pl = z["T_local_bodies_model_units"][:, :3, 3]; k0 = int(round(z["t_ns"][0] / 1e9 * 10)); pg = P_w[np.clip(k0 + 2 * np.arange(len(pl)), 0, seq.n - 1)]
        s_, R_, t_ = umeyama(pl, pg); before = z["raw_model_units"] @ R_.T + t_; sub = np.arange(0, len(after), 3)
        sc, Rs, ts_ = umeyama(before[sub], after[sub], True); res = np.linalg.norm(sc * before[sub] @ Rs.T + ts_ - after[sub], axis=1)
        db = tree.query(before[sub])[0]; da = tree.query(after[sub])[0]
        out[f"b{b}"] = dict(before=(before[sub] * D).astype(np.float32), after=(after[sub] * D).astype(np.float32), C=(z["colors"][sub] / 255.0).astype(np.float32), db=db.astype(np.float32), da=da.astype(np.float32), s=sc, Rs=Rs, ts=ts_, resid_med=float(np.median(res)),
                          S_model_per_m=float(z["scale_model_units_per_m"]), pg=(pg * D).astype(np.float32), pa=(z["T_world_body_fused"][:, :3, 3] @ al["R"].T + al["t"]) * D, k0=k0)
        print(f"batch {b}: S={float(z['scale_model_units_per_m']):.3f} sim3 scale before->after {sc:.2f} (1/S={1 / float(z['scale_model_units_per_m']):.2f}) resid med {np.median(res):.3f} m; dist med before {np.median(db):.2f} after {np.median(da):.2f}")
    np.save(CACHE / "batches.npy", out, allow_pickle=True)

if __name__ == "__main__":
    what = sys.argv[1:] or ["ref", "clouds", "batches"]
    if "ref" in what:
        build_ref(); import open3d as o3d, tg_gt
        np.save(CACHE / "ref_full.npy", tg_gt.reference(12.0, "world").astype(np.float32))                       # NED world, for distance queries
    if "clouds" in what:
        for run in ("slam", "noimu_slam", "odom", "noimu_odom"): build_clouds(run)
        # completeness heat on the reference surface: distance from each displayed reference point to the nearest reconstructed point of the full run
        ref = np.load(CACHE / "ref.npz"); cl = np.load(CACHE / "cloud_slam.npz"); dd = cKDTree(cl["X"]).query(ref["X"])[0].astype(np.float32); np.save(CACHE / "ref_heat_slam.npy", dd); print("ref heat median", np.median(dd))
        cl = np.load(CACHE / "cloud_noimu_slam.npz"); np.save(CACHE / "ref_heat_noimu.npy", cKDTree(cl["X"]).query(ref["X"])[0].astype(np.float32))
    if "batches" in what: build_batches()
