"""Writes input/poses_{kiss,pert01,pert03}.txt (TUM, camera optical frame, NED world). Run with python3 (numpy+scipy)."""
import sys; sys.path.insert(0, '/home/arman/project/slam_paper/tartanground/common')
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import tg_data as T, tg_geom as G
seq = T.TartanGroundSeq(); Tgt = G.T_world_cam(G.T_world_body(seq.pose7())); Tl0 = G.T_world_lidar(G.T_world_body(seq.pose7()))[0]
kiss = np.load('/home/arman/project/slam_paper/tartanground/08_baselines/runs/kiss_r100.npy'); out = '/home/arman/project/slam_paper/tartanground/runs/scarf_slam/input/'
def save(Tc, name): np.savetxt(out + name, np.c_[seq.t, Tc[:, :3, 3], Rot.from_matrix(Tc[:, :3, :3]).as_quat()], fmt="%.9f")
Twl = np.array([Tl0 @ k for k in kiss]); Tkc = Twl.copy(); Tkc[:, :3, :3] = Twl[:, :3, :3] @ G.R_CAM_LIDAR.T; save(Tkc, 'poses_kiss.txt')
rng = np.random.default_rng(0)
for tag, (dt, dr) in {'pert01': (0.1, 1.0), 'pert03': (0.3, 3.0)}.items():
    P = Tgt.copy(); n = len(P); P[:, :3, 3] += rng.normal(0, dt / np.sqrt(3), (n, 3))
    P[:, :3, :3] = P[:, :3, :3] @ Rot.from_rotvec(np.radians(rng.normal(0, dr / np.sqrt(3), (n, 3)))).as_matrix(); save(P, f'poses_{tag}.txt')
