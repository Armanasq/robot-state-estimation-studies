"""v2 display assets (scratch only, regenerable): Poisson display surface of the official reference + lit display clouds of each run.   python3 scarf_v2_assets.py <ref|run name|all>
The Poisson surface is a DISPLAY device, not part of the method."""
import sys, time
from pathlib import Path
import numpy as np, open3d as o3d
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scarf_analysis as A
SCR = Path("/tmp/tg_scratch"); AS = SCR / "assets"; AS.mkdir(exist_ok=True)
DISP = np.array([1, -1, -1.0])
def pr(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def orient(P, N):
    """flip normals towards the nearest trajectory sample (the scene was scanned from the free space around it)"""
    c = A.path[cKDTree(A.path).query(P)[1]]; f = np.sum(N * (c - P), 1) < 0; N[f] *= -1; return N
def vox_idx(P, v): return np.unique(np.floor(P / v).astype(np.int64), axis=0, return_index=True)[1]
def build_ref():
    r = A.ref_data(); X = r["xyz"].astype(np.float64); pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); pc.colors = o3d.utility.Vector3dVector(r["rgb"] / 255.0)
    d = pc.voxel_down_sample(0.05); pr("ref voxel 5 cm", len(d.points)); d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.25, 40)); N = orient(np.asarray(d.points), np.asarray(d.normals)); d.normals = o3d.utility.Vector3dVector(N)
    m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(d, depth=10, linear_fit=True); dens = np.asarray(dens); m.remove_vertices_by_mask(dens < np.quantile(dens, 0.06)); m.compute_vertex_normals(); pr("poisson", len(m.vertices), len(m.triangles))
    o3d.io.write_triangle_mesh(str(AS / "ref_mesh.ply"), m); V = np.asarray(m.vertices); rr = cKDTree(X)
    # per-vertex values for colouring: NN reference point index (rgb, class, completeness, visibility are looked up from it)
    _, ii = rr.query(V, workers=16); np.savez(AS / "ref_mesh_map.npz", ii=ii.astype(np.int64)); np.savez(AS / "ref_pts.npz", xyz=np.asarray(d.points).astype(np.float32), rgb=np.asarray(d.colors).astype(np.float32), nrm=N.astype(np.float32))
def build_run(run):
    import glob
    ts, ids, Tm = A.load_poses(run); al = A.sim3_align(Tm, ids); pc = o3d.io.read_point_cloud(str(next((A.E / run / "recon/gt").glob("pts_global*.pcd")))); X = A.apply(np.asarray(pc.points), al); C = np.asarray(pc.colors).astype(np.float32); pr(run, "loaded", len(X))
    k = cKDTree(A.path).query(X, workers=8)[0] <= A.REF_R; X, C = X[k], C[k]; j = vox_idx(X, 0.04); X, C = X[j], C[j]; pr(run, "voxel 4 cm <=12 m", len(X))
    e = cKDTree(A.ref_data()["xyz"]).query(X, workers=8)[0]; p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); p.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(24)); N = orient(X, np.asarray(p.normals))
    np.savez(AS / f"disp_{run}.npz", xyz=X.astype(np.float32), rgb=C.astype(np.float32), err=e.astype(np.float32), nrm=N.astype(np.float32)); pr(run, "saved")
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "ref": build_ref()
    elif w == "all":
        from multiprocessing import Pool
        with Pool(3) as p: p.map(build_run, list(A.NAMES))
    else: build_run(w)
