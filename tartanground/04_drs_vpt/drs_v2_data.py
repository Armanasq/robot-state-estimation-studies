"""Shared data layer for the DRS-VPT v2 visualisations (read-only on runs/ and deliverables/metrics.csv; never re-runs the method).
Everything is expressed in the *robot LiDAR frame* of each frame (x right, y forward, z up; the camera sits at its origin), i.e. the random
rigid transform of the paper protocol is undone so that scenes are comparable across frames.  x_cam = T @ x_lidar for every stage pose.
Provenance: scan / image / depth / segmentation = PROVIDED; GT extrinsic = DERIVED (validated, 00_data_audit); stage poses + confidences = ESTIMATED."""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G
HERE = Path(__file__).resolve().parent; V2 = HERE / "deliverables" / "v2"; V2.mkdir(parents=True, exist_ok=True); (V2 / "figures").mkdir(exist_ok=True)

# Okabe-Ito based, colour-blind safe, shared by figures / video / html / rerun
COL = dict(gt="#FFFFFF", transformer="#E69F00", L0="#F0E442", L1="#56B4E9", final="#009E73", ink="#222222",
           success="#009E73", degraded="#F0E442", translation="#56B4E9", rotation="#D55E00", flip="#CC79A7")
STAGES = ["transformer", "align L0", "align L1", "align L2 (final)"]
OUTCOMES = ["success (<0.5 m, <5 deg)", "degraded (0.5-2 m)", "translation failure (>=2 m)", "rotation failure (5-90 deg)", "rotation flip (>=90 deg)"]
OUT_COL = dict(zip(OUTCOMES, [COL["success"], COL["degraded"], COL["translation"], COL["rotation"], COL["flip"]]))
def hex2rgb(h, f=1.0): h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / (255.0 if f == 1.0 else 1.0) for i in (0, 2, 4))

def load_df():
    df = pd.read_csv(HERE / "deliverables" / "metrics.csv")
    df["open_field"] = (df.sky_frac > 0.4) & (df.ground_frac > 0.4); df["close_wall"] = (df.median_scene_depth < 2.0) & (df.sky_frac < 0.02) & (df.ground_frac < 0.02)
    df["regime"] = np.select([df.open_field, df.close_wall], ["open field", "close wall"], "other"); return df

_I = None
def internals():
    global _I
    if _I is None: _I = pickle.load(open(ROOT / "runs/drs_vpt/internals.pkl", "rb"))
    return _I

def metrics_json(): return json.load(open(ROOT / "runs/drs_vpt/metrics.json"))

def poses_lidar(it):
    """4 stage poses + GT as (5,4,4) w2c in the LiDAR frame: [transformer, L0, L1, L2, GT]. x_cam = T x_lidar."""
    Rp, tp, cen = it["Tp"][:3, :3], it["Tp"][:3, 3], it["cen"]; M = np.eye(4); M[:3, :3] = Rp; M[:3, 3] = tp - cen            # x_in = M x_lidar
    P = np.array([s @ M for s in it["stages"]] + [it["Tg"] @ M]); return P, M

def cam_pose(Tw2c):
    """camera-in-lidar pose (centre, 3x3 R_lidar_from_cam) from a w2c matrix"""
    R = Tw2c[:3, :3]; return -(R.T @ Tw2c[:3, 3]), R.T

def interp_pose(Ta, Tb, s):
    """slerp (rotation) + lerp (camera centre) between two w2c poses, returns w2c"""
    ca, Ra = cam_pose(Ta); cb, Rb = cam_pose(Tb); R = Slerp([0, 1], Rotation.from_matrix(np.stack([Ra, Rb])))(s).as_matrix(); c = (1 - s) * ca + s * cb
    Tm = np.eye(4); Tm[:3, :3] = R.T; Tm[:3, 3] = -R.T @ c; return Tm

def interp_chain(Ts, u):
    """u in [0, len(Ts)-1] -> interpolated pose along the chain of poses"""
    i = int(np.clip(np.floor(u), 0, len(Ts) - 2)); return interp_pose(Ts[i], Ts[i + 1], float(np.clip(u - i, 0, 1)))

class Frame:
    """everything about one registration problem (paper protocol), in the LiDAR frame"""
    def __init__(self, i, seq=None):
        self.i = i; it = internals()[i]; self.k = it["idx"]; self.seq = seq or T.TartanGroundSeq()
        self.P, M = poses_lidar(it); self.err = it["err"]; self.conf_pts = it["conf"]
        Minv = np.linalg.inv(M); Xl = it["X"].astype(np.float64); self.X = Xl @ Minv[:3, :3].T + Minv[:3, 3]       # model's resampled cloud, lidar frame
        self.scan = self.seq.lidar(self.k).astype(np.float64)                                                       # full PROVIDED scan, lidar frame
        d, nn = cKDTree(self.X).query(self.scan); self.conf = it["conf"][nn].astype(np.float64); self.nn_dist = d  # display only: conf of the nearest model point
        self.img = self.seq.image(self.k)[..., ::-1]                                                                # RGB 640x640 PROVIDED
        self.K = T.K.copy()
    def depth(self): return self.seq.depth(self.k)
    def seg(self): return self.seq.seg(self.k)

def project(P_l, Tw2c, K=T.K, W=640, H=640, zmin=0.3):
    """lidar-frame points -> (u, v, z, mask-inside-image)"""
    Xc = P_l @ Tw2c[:3, :3].T + Tw2c[:3, 3]; z = Xc[:, 2]; zz = np.where(z > zmin, z, np.nan)
    u = K[0, 0] * Xc[:, 0] / zz + K[0, 2]; v = K[1, 1] * Xc[:, 1] / zz + K[1, 2]
    ok = (z > zmin) & (u >= 0) & (u < W) & (v >= 0) & (v < H); return u, v, z, ok

def colormap(name, x):
    import matplotlib; return matplotlib.colormaps[name](np.clip(x, 0, 1))[:, :3] if np.ndim(x) else matplotlib.colormaps[name](float(np.clip(x, 0, 1)))[:3]

def world_path():
    """camera-rig path in a z-up display frame (ENU from the NED poses), for every frame of the sequence"""
    seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); p = Twb[:, :3, 3]; return seq, Twb, np.stack([p[:, 1], p[:, 0], -p[:, 2]], 1)

def outcome_colors(df): return np.array([hex2rgb(OUT_COL[m]) for m in df["mode"]])
