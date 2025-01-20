"""PROXY dense ground truth from the simulator's exact depth + ground-truth poses (front 90 deg FOV only, depth <= 40 m).
This is NOT the official TartanGround global cloud (not in the download): it covers only what the front camera saw, so use it for ACCURACY (and for completeness
restricted to the viewed region), never as an absolute completeness reference. Output: data/proxy_gt/front_depth_gt.npy (N,3) float32 in the frame-0 LiDAR/world frame
(the same frame as the exported LAPS poses), voxel 0.05 m. Usage: python3 build_proxy_gt.py [pixel_stride=8]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_data as T, tg_geom as G

def build(stride=8, voxel=0.05, zmax=40.0):
    seq = T.TartanGroundSeq(); Tc = G.rel0(G.T_world_cam(G.T_world_body(seq.pose7()))); pts = []      # camera poses relative to frame 0 (frame-0 CAMERA frame)
    for k in seq.frame_ids:
        z = seq.depth(k)[::stride, ::stride]; h, w = z.shape; u, v = np.meshgrid(np.arange(w) * stride, np.arange(h) * stride)
        m = (z > 0.3) & (z < zmax); X = np.stack([(u - T.CX) * z / T.FX, (v - T.CY) * z / T.FY, z], -1)[m]
        pts.append((X @ Tc[k, :3, :3].T + Tc[k, :3, 3]) @ G.R_CAM_LIDAR)       # -> frame-0 LiDAR axes (x right, y forward, z up): row form of R_CAM_LIDAR^T p
    P = np.concatenate(pts); _, first = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)       # one global voxel pass
    return P[first].astype(np.float32)

if __name__ == "__main__":
    d = Path(__file__).resolve().parents[1] / "data/proxy_gt"; d.mkdir(parents=True, exist_ok=True)
    P = build(int(sys.argv[1]) if len(sys.argv) > 1 else 8); np.save(d / "front_depth_gt.npy", P); print(len(P), "points ->", d / "front_depth_gt.npy")
