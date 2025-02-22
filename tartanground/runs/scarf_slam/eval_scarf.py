"""Evaluate a ScaRF-SLAM run on TartanGround P0000. Usage: python eval_scarf.py <recon_dir> <out_json> [input_poses_tum]
World = the NED pose world (the world of the exported poses AND of the official cloud). Method world -> GT world by Sim(3) (Umeyama) from pseudo-correspondences built
from the GT camera poses (camera centre and centre + 1 m along each camera axis, per mapped keyframe; with GT input poses this is the identity).
Reference sets (accuracy: recon points -> nearest reference point; completeness: reference points -> nearest recon point; F1 = 2PR/(P+R); Chamfer-L1 = 0.5*(mean acc + mean comp)):
 ref        OFFICIAL TartanGround global RGB cloud restricted to <= 12 m (3D) of the trajectory (tg_gt.reference(12,'world')); recon points restricted to the same region
            (<= 12 m of any GT trajectory position) so that recon outside the reference region is not scored; completeness over the WHOLE region.
 ref_viewed same, completeness only over reference points visible in the mapped keyframes (exact depth image, |dz| < 0.15 m, depth <= 12 m)
 proxy      depth-derived proxy GT (front FOV only, <= 40 m; data/proxy_gt/front_depth_gt.npy, frame-0 LiDAR axes -> converted to the world); recon within 40 m of a keyframe; completeness over proxy points visible in the keyframes (|dz| < 0.1 m)"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/common")
import tg_data as T, tg_geom as G, tg_metrics as M, tg_gt
ROOT = Path("/home/arman/project/slam_paper/tartanground"); TH = (0.03, 0.05, 0.10)

def visible(pts, ids, Tcam, seq, zmax, tol):
    vis = np.zeros(len(pts), bool)
    for k in ids:
        Tk = Tcam[k]; d = seq.depth(k); Pc = (pts - Tk[:3, 3]) @ Tk[:3, :3]; z = Pc[:, 2]; ok = (z > 0.3) & (z < zmax); zz = np.where(ok, z, 1)
        u = np.round(Pc[:, 0] / zz * T.FX + T.CX).astype(int); v = np.round(Pc[:, 1] / zz * T.FY + T.CY).astype(int); ok &= (u >= 0) & (u < T.IMG_W) & (v >= 0) & (v < T.IMG_H)
        vis |= ok & (np.abs(d[np.clip(v, 0, T.IMG_H - 1), np.clip(u, 0, T.IMG_W - 1)] - z) < tol)
    return vis

def dists(X, ref):
    return cKDTree(ref).query(X, workers=8)[0], cKDTree(X).query(ref, workers=8)[0]       # recon->ref, ref->recon

def scores(dA, dC, sfx=""):
    r = {f"n_recon{sfx}": int(len(dA)), f"n_ref_completeness{sfx}": int(len(dC)), f"accuracy_mean_m{sfx}": float(dA.mean()), f"accuracy_median_m{sfx}": float(np.median(dA)),
         f"completeness_mean_m{sfx}": float(dC.mean()), f"completeness_median_m{sfx}": float(np.median(dC))}
    for th in TH:
        n = f"{int(round(th * 100))}cm"; p, q = float((dA < th).mean()), float((dC < th).mean()); r[f"precision_{n}{sfx}"] = p; r[f"recall_{n}{sfx}"] = q; r[f"f1_{n}{sfx}"] = 2 * p * q / (p + q) if p + q else 0.0
    r[f"chamfer_l1_m{sfx}"] = 0.5 * (r[f"accuracy_mean_m{sfx}"] + r[f"completeness_mean_m{sfx}"]); r[f"chamfer_l1_median_m{sfx}"] = 0.5 * (r[f"accuracy_median_m{sfx}"] + r[f"completeness_median_m{sfx}"])
    return r

def main(recon, out, in_poses=None):
    import open3d as o3d
    recon = Path(recon); seq = T.TartanGroundSeq(); Tcam = G.T_world_cam(G.T_world_body(seq.pose7()))        # GT camera poses, NED world
    path = Tcam[:, :3, 3]; P = np.loadtxt(recon / "poses_da.txt" if (recon / "poses_da.txt").exists() else next(recon.glob("pts_local*/poses_da.txt")))
    ids = np.array([int(np.argmin(np.abs(seq.t - t))) for t in P[:, 0]]); assert np.abs(seq.t[ids] - P[:, 0]).max() < 2e-3
    Tm = np.tile(np.eye(4), (len(P), 1, 1)); Tm[:, :3, :3] = Rot.from_quat(P[:, 4:8]).as_matrix(); Tm[:, :3, 3] = P[:, 1:4]
    pc = lambda T_: np.concatenate([T_[:, :3, 3]] + [T_[:, :3, 3] + T_[:, :3, a] for a in range(3)])
    s, R, t = M.umeyama(pc(Tm), pc(Tcam[ids]), with_scale=True); fit = float(np.sqrt(((s * pc(Tm) @ R.T + t - pc(Tcam[ids])) ** 2).sum(1).mean()))
    inp = np.loadtxt(in_poses or Path(__file__).parent / "input/poses_tum.txt")
    res = dict(n_keyframes=len(ids), alignment=dict(sim3_scale=float(s), sim3_fit_rmse_m=fit, output_vs_input_pose_trans_max_m=float(np.abs(Tm[:, :3, 3] - inp[ids, 1:4]).max())),
               ate_rmse_input_poses_vs_gt_sim3_m=fit)
    X = np.asarray(o3d.io.read_point_cloud(str(next(recon.glob("pts_global*.pcd")))).points) @ R.T * s + t; res["n_recon_total"] = int(len(X))
    # --- official reference
    ref = tg_gt.reference(12.0, "world"); Xr = X[cKDTree(path).query(X)[0] <= 12.0]
    vref = visible(ref, ids, Tcam, seq, 12.0, 0.15)
    dA, dC = dists(Xr, ref); res.update(scores(dA, dC)); res.update({k: v for k, v in scores(dA, dC[vref], "_viewed").items() if "completeness" in k or "recall" in k or k.startswith(("f1", "chamfer")) or "n_ref" in k})
    # --- proxy (kept as extra)
    Tl0 = G.T_world_lidar(G.T_world_body(seq.pose7()))[0]; proxy = np.load(ROOT / "data/proxy_gt/front_depth_gt.npy").astype(np.float64) @ Tl0[:3, :3].T + Tl0[:3, 3]   # lidar0 -> world
    Xp = X[cKDTree(path[ids]).query(X)[0] <= 40.0]; vp = visible(proxy, ids, Tcam, seq, 40.0, 0.1); dAp, dCp = dists(Xp, proxy); res.update(scores(dAp, dCp[vp], "_proxy"))
    res["note"] = "ref = official cloud within 12 m of the trajectory; *_viewed = completeness over reference points visible in the mapped keyframes; *_proxy = depth-derived proxy GT (extra)."
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "note"}, indent=0))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
