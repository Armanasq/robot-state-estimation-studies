"""shared v2 data access (videos, interactive HTML, figures, Rerun): everything comes from the existing dumps / caches, nothing is re-run."""
import sys, json
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(HERE))
import scarf_analysis as A
SCR = Path("/tmp/tg_scratch"); AS = SCR / "assets"; AS.mkdir(exist_ok=True, parents=True)
V2 = A.DEL / "v2"; DEL, CACHE, E, seq, Tcam, path = A.DEL, A.CACHE, A.E, A.seq, A.Tcam, A.path
DISP = np.array([1, -1, -1.0]); D3 = lambda P: np.asarray(P, np.float64) * DISP
RUNS = list(A.NAMES); LAB = {"gt_main": "frame + submap scale", "gt_no_submap_scale": "frame scale only", "gt_no_scale_opt": "no scale optimisation", "pert_0.1m_1deg": "GT + noise 0.1 m / 1 deg", "pert_0.3m_3deg": "GT + noise 0.3 m / 3 deg", "kiss": "KISS-ICP poses"}
met = pd.read_csv(DEL / "metrics.csv").set_index("run"); kd = pd.read_csv(DEL / "per_keyframe_depth.csv"); smt = pd.read_csv(DEL / "per_submap.csv"); lk = pd.read_csv(DEL / "per_link.csv"); cls = pd.read_csv(DEL / "error_by_class.csv"); fcur = pd.read_csv(DEL / "f_curves.csv")
@lru_cache(None)
def poses(run): ts, ids, Tm = A.load_poses(run); al = A.sim3_align(Tm, ids); s, R, t = al; Ta = np.tile(np.eye(4), (len(Tm), 1, 1)); Ta[:, :3, :3] = R @ Tm[:, :3, :3]; Ta[:, :3, 3] = A.apply(Tm[:, :3, 3], al); return ts, ids, Ta     # aligned to the GT world
@lru_cache(None)
def ref(): return A.ref_data()
@lru_cache(None)
def ref_thin():
    """0.08 m voxel-thinned reference (index into ref()), same as the report"""
    X = ref()["xyz"].astype(np.float64); k = np.unique(np.floor(X / 0.08).astype(np.int64), axis=0, return_index=True)[1]; return k
@lru_cache(None)
def first_visible(): return np.load(CACHE / "ref_first_visible.npy")           # keyframe index at which each thinned reference point is first seen (999 = never)
@lru_cache(None)
def recon_cache(run): z = np.load(CACHE / f"recon_{run}.npz"); return dict(z)
@lru_cache(None)
def disp(run): z = np.load(AS / f"disp_{run}.npz"); return dict(z)
@lru_cache(None)
def submap_display(cap=1_800_000, rad=7.0):
    f = AS / "sub_display.npz"
    if f.exists(): return dict(np.load(f))
    import open3d as o3d
    z = np.load(E / "gt_main/submaps.npz"); idx = z["submap_idx"]; Pb, Pa, C = z["pts_before"].astype(np.float64), z["pts_after"].astype(np.float64), z["colors"]; ok = cKDTree(path).query(Pa, workers=16)[0] <= rad
    sel = np.flatnonzero(ok); rng = np.random.default_rng(0); sel = np.sort(rng.choice(sel, min(cap, len(sel)), replace=False)); Pb, Pa, C, idx = Pb[sel], Pa[sel], C[sel] / 255.0, idx[sel]
    ts, ids, Tm = poses("gt_main"); kpos = Tm[:, :3, 3]; kf = np.zeros(len(Pb), np.int32)
    for j in range(29):
        m = np.flatnonzero(idx == j); cand = np.arange(5 * j, min(5 * j + 6, 146)); d = np.linalg.norm(Pb[m][:, None] - kpos[cand][None], axis=2); kf[m] = cand[np.argmin(d, 1)]
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pb)); p.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20)); N = np.asarray(p.normals); c = kpos[kf]; flip = np.sum(N * (c - Pb), 1) < 0; N[flip] *= -1
    d = dict(before=Pb.astype(np.float32), after=Pa.astype(np.float32), rgb=C.astype(np.float32), idx=idx.astype(np.int32), kf=kf, nrm=N.astype(np.float32), scales=z["scales"], sel=sel); np.savez(f, **d); return d
@lru_cache(None)
def ref_mesh_mats():
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(str(AS / "ref_mesh.ply")); ii = np.load(AS / "ref_mesh_map.npz")["ii"]; return m, ii
@lru_cache(None)
def mesh_fields():
    """per display-surface vertex: RGB of the reference, completeness distance (reference -> final recon, gt_main), viewed flag, first-visible keyframe (nearest 0.08 m thinned reference point)"""
    m, ii = ref_mesh_mats(); r = ref(); rc = recon_cache("gt_main"); t = ref_thin(); fv = first_visible(); V = np.asarray(m.vertices); _, jt = cKDTree(r["xyz"][t]).query(V, workers=16)
    return dict(rgb=r["rgb"][ii] / 255.0, dC=rc["dC"][ii].astype(np.float32), vis=rc["vis"][ii], first=fv[jt].astype(np.int32), cls=r["cls"][ii])
def dep_pair(k, run="gt_main"):
    """back-project DA3 depth (x frame scale) and PROVIDED planar depth of frame k with the GT pose -> (world pts pred, world pts gt, rgb, relative error, row)"""
    row = kd[(kd.run == run) & (kd.frame == k)].iloc[0]; z = np.load(E / run / "depth" / f"depth_{row.key}.npz"); p = z["depth"].astype(np.float32) * A.fscale(z); g = cv2.resize(seq.depth(k), (504, 504), interpolation=cv2.INTER_NEAREST)
    K = z["K"]; v, u = np.mgrid[0:504, 0:504]; rgb = cv2.resize(seq.image(k), (504, 504)); Tk = Tcam[k]
    def bp(d): X = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1); return X @ Tk[:3, :3].T + Tk[:3, 3]
    valid = (g > 0.3) & (g < A.SKY); rel = np.abs(p - g) / np.maximum(g, 0.3); return bp(p), bp(g), rgb[:, :, ::-1] / 255.0, rel, valid, p, g, row
def pose_err(run): ts, ids, Ta = poses(run); return np.linalg.norm(Ta[:, :3, 3] - path[ids], axis=1)
