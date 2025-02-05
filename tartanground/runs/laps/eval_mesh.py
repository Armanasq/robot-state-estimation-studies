"""Evaluate a LAPS mesh against (a) the OFFICIAL TartanGround reference cloud (tg_gt.reference(12,'lidar0') = global RGB cloud within 12 m of the trajectory) and (b) the depth-derived proxy GT.
usage: python eval_mesh.py mesh.ply out.json
Mesh -> 3 M area-uniform samples. accuracy/precision: mesh samples vs reference; official: only mesh samples within 12 m (3D) of a trajectory position (= the region the reference exists for;
samples elsewhere have no reference and would be counted as errors), all-sample numbers reported as *_all. completeness/recall: reference points (whole observable region) -> nearest mesh sample.
proxy: front-FOV depth GT only (old protocol): completeness only for GT points within 0.5 m of the mesh, accuracy for mesh samples within 1 m of the proxy."""
import sys, json, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
R = "/home/arman/project/slam_paper/tartanground"
mesh = o3d.io.read_triangle_mesh(sys.argv[1]); n = int(min(3_000_000, max(200_000, mesh.get_surface_area() / 0.02**2)))
S = np.asarray(mesh.sample_points_uniformly(n).points); tS = cKDTree(S)
path = np.loadtxt(f"{R}/runs/laps/input/poses.txt")[:, [3, 7, 11]]   # pose translations (frame-0 LiDAR world)
def prf(p, r): return 2 * p * r / (p + r) if p + r else 0.0
def score(ref, acc_mask, comp_mask=None):
    d_ms, _ = cKDTree(ref).query(S); d_rm, _ = tS.query(ref); c = np.ones(len(ref), bool) if comp_mask is None else comp_mask; a = acc_mask; out = {}
    out.update(n_ref=int(len(ref)), n_ref_scored=int(c.sum()), n_mesh_samples=n, n_mesh_samples_scored=int(a.sum()),
      accuracy_mean_m=float(d_ms[a].mean()), accuracy_median_m=float(np.median(d_ms[a])), accuracy_rmse_m=float(np.sqrt((d_ms[a] ** 2).mean())),
      completeness_mean_m=float(d_rm[c].mean()), completeness_median_m=float(np.median(d_rm[c])))
    for k in (5, 10):
        p, r = float((d_ms[a] < k / 100).mean()), float((d_rm[c] < k / 100).mean()); out.update({f"precision_{k}cm": p, f"recall_{k}cm": r, f"fscore_{k}cm": prf(p, r)})
    out["chamfer_l1_m"] = 0.5 * (out["accuracy_mean_m"] + out["completeness_mean_m"]); out["_d_ms_all_mean"] = float(d_ms.mean()); return out
sys.path.insert(0, f"{R}/common"); import tg_gt
ref = tg_gt.reference(12.0, "lidar0")
near = cKDTree(path).query(S)[0] < 12.0
off = score(ref, near); off["accuracy_mean_all_samples_m"] = off.pop("_d_ms_all_mean"); off["precision_10cm_all_samples"] = float((cKDTree(ref).query(S)[0] < .1).mean())
off["mesh_samples_within_12m_frac"] = float(near.mean()); off["ref"] = "tg_gt.reference(12.0,'lidar0'), official global RGB cloud within 12 m of trajectory"
gt = np.load(f"{R}/data/proxy_gt/front_depth_gt.npy").astype(np.float64); d_ms = cKDTree(gt).query(S)[0]; d_gm = tS.query(gt)[0]
px = score(gt, d_ms < 1.0, d_gm < 0.5); px["accuracy_mean_all_samples_m"] = px.pop("_d_ms_all_mean"); px["ref"] = "proxy depth GT; accuracy over mesh samples within 1 m of proxy, completeness over proxy points within 0.5 m of mesh"
res = dict(mesh=sys.argv[1], n_vertices=len(mesh.vertices), n_triangles=len(mesh.triangles), official=off, proxy=px)
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps({k: res[k] for k in ("official",)}, indent=1))
