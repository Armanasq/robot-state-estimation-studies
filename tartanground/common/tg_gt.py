"""OFFICIAL TartanGround reference data for P0000 (environment HQWesternSaloon, Data_omni), identified by byte-exact size match of all 7 archives.
Provided by the dataset (NOT derived): global RGB point cloud, global semantic point cloud, seg_label_map.json (name -> id used in the segmentation PNGs).
DERIVED here (labelled as such everywhere): the region-of-interest subset (points within R m of the trajectory), the color->id table of the semantic cloud
(learned by voting against the provided per-frame segmentation images, purity 0.999), and the frame conversion to the frame-0 LiDAR world.
World frame of the clouds == world frame of the poses (identity; median 1.7 cm between a LiDAR scan placed with GT poses and the cloud)."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; OG = ROOT / "data/official_gt"
def label_map(): return json.load(open(OG / "seg_labels/seg_label_map.json"))["name_map"]          # name -> png id
def id_to_name(): return {v: k for k, v in label_map().items()}
def region(radius=30.0, frame="lidar0"):
    """(xyz float32 (N,3), class_id uint8 (N,)) of the official SEMANTIC cloud within `radius` m (horizontal) of the trajectory, in frame-0 LiDAR axes ('lidar0') or the pose world ('world')"""
    f = OG / f"region_{int(radius)}m.npz"
    if not f.exists(): raise FileNotFoundError(f"run: python3 {Path(__file__).name} {int(radius)}")
    d = np.load(f); X, c = d["world_xyz"], d["cls"]
    if frame == "world": return X, c
    return ((X - d["t0"]) @ d["R0"]).astype(np.float32), c        # p_l0 = R0^T (p_w - t0)

def reference(radius=12.0, frame="lidar0"):
    """OFFICIAL reference geometry for reconstruction metrics: the global RGB cloud restricted to points within `radius` m (3D) of any trajectory position = the OBSERVABLE REGION (derived subset).
    xyz float32 in 'lidar0' (frame-0 LiDAR axes, the frame of the exported LAPS poses) or 'world'."""
    f = OG / f"ref_rgb_{int(radius)}m.npy"
    if not f.exists():
        import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
        import open3d as o3d, tg_data as T, tg_geom as G
        from scipy.spatial import cKDTree
        X = np.asarray(o3d.io.read_point_cloud(str(OG / "HQWesternSaloon_rgb_pcd/HQWesternSaloon_rgb.pcd")).points); path = G.T_world_body(T.TartanGroundSeq().pose7())[:, :3, 3]
        np.save(f, X[cKDTree(path).query(X)[0] < radius].astype(np.float32))
    X = np.load(f)
    if frame == "world": return X
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); import tg_data as T, tg_geom as G
    Tl0 = G.T_world_lidar(G.T_world_body(T.TartanGroundSeq().pose7()))[0]; return ((X - Tl0[:3, 3]) @ Tl0[:3, :3]).astype(np.float32)

def build(radius=30.0):
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
    import open3d as o3d, tg_data as T, tg_geom as G
    from scipy.spatial import cKDTree
    pc = o3d.io.read_point_cloud(str(OG / "HQWesternSaloon_sem_pcd/HQWesternSaloon_sem.pcd")); X = np.asarray(pc.points); C = np.round(np.asarray(pc.colors) * 255).astype(int); key = C[:, 0] * 65536 + C[:, 1] * 256 + C[:, 2]
    seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); Tcam = G.T_world_cam(Twb); tree = cKDTree(X); votes = {}
    for k in range(0, seq.n, 15):                                                                  # learn colour -> png id by voting over depth-verified visible points
        Tc = Tcam[k]; Xc = (X - Tc[:3, 3]) @ Tc[:3, :3]; m = (Xc[:, 2] > 0.5) & (Xc[:, 2] < 20) & (np.abs(Xc[:, 0]) < Xc[:, 2] * .95) & (np.abs(Xc[:, 1]) < Xc[:, 2] * .95); P = Xc[m]; kk = key[m]
        u = np.round(T.FX * P[:, 0] / P[:, 2] + T.CX).astype(int); v = np.round(T.FY * P[:, 1] / P[:, 2] + T.CY).astype(int); ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 640); z = seq.depth(k)[v[ok], u[ok]]; vis = np.abs(z - P[ok, 2]) < 0.15
        for c_, sg in zip(kk[ok][vis], seq.seg(k)[v[ok], u[ok]][vis]): votes.setdefault(int(c_), {}); votes[int(c_)][int(sg)] = votes[int(c_)].get(int(sg), 0) + 1
    table = {c_: max(d, key=d.get) for c_, d in votes.items()}; json.dump({str(k): v for k, v in table.items()}, open(OG / "sem_color_to_id.json", "w"))
    cls = np.array([table.get(int(c_), 0) for c_ in np.unique(key)]); lut = dict(zip(np.unique(key), cls)); ids = np.array([lut[int(k_)] for k_ in key], np.uint8)
    path = Twb[:, :3, 3]; near = cKDTree(path[:, :2]).query(X[:, :2])[0] < radius; Tl0 = G.T_world_lidar(Twb)[0]
    np.savez_compressed(OG / f"region_{int(radius)}m.npz", world_xyz=X[near].astype(np.float32), cls=ids[near], t0=Tl0[:3, 3], R0=Tl0[:3, :3])
    print(f"semantic cloud {len(X)} pts; {len(table)}/{len(np.unique(key))} colours mapped; region {int(radius)} m: {int(near.sum())} points; classes present {len(np.unique(ids[near]))}")

if __name__ == "__main__":
    import sys; build(float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
