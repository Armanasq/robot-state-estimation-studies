"""Trajectory metrics shared by all tests: ATE (anchored / SE(3)-aligned / Sim(3) scale), RPE, path ratio. Poses are (N,4,4)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

def umeyama(src, dst, with_scale=False):
    mu_s, mu_d = src.mean(0), dst.mean(0); S, D = src - mu_s, dst - mu_d
    U, sv, Vt = np.linalg.svd(D.T @ S / len(src)); E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ E @ Vt
    s = (sv * np.diag(E)).sum() / (S ** 2).sum(1).mean() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s

def path_length(P): return float(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum())

def ate(est, gt):
    pe, pg = est[:, :3, 3], gt[:, :3, 3]; rm = lambda e: float(np.sqrt((e ** 2).sum(1).mean()))
    s, R, t = umeyama(pe, pg); sc, Rs, ts = umeyama(pe, pg, True)
    return dict(anchored=rm(pe - pg), se3=rm(pe @ R.T + t - pg), sim3=rm(sc * pe @ Rs.T + ts - pg), sim3_scale=float(sc), final_drift=float(np.linalg.norm(pe[-1] - pg[-1])),
                path_ratio=path_length(est) / path_length(gt))

def rot_error_deg(est, gt): return np.array([np.degrees(Rot.from_matrix(g[:3, :3].T @ e[:3, :3]).magnitude()) for e, g in zip(est, gt)])

def rpe(est, gt, delta=10):
    te, re = [], []
    for i in range(len(est) - delta):
        E = np.linalg.inv(np.linalg.inv(gt[i]) @ gt[i + delta]) @ (np.linalg.inv(est[i]) @ est[i + delta]); te.append(np.linalg.norm(E[:3, 3])); re.append(np.degrees(Rot.from_matrix(E[:3, :3]).magnitude()))
    return dict(trans_rmse=float(np.sqrt(np.mean(np.square(te)))), rot_mean_deg=float(np.mean(re)))

def registration_error(T_est, T_gt):
    """camera<->LiDAR (or any rigid) registration error: (translation m, rotation deg) of inv(T_gt) @ T_est"""
    E = np.linalg.inv(T_gt) @ T_est; return float(np.linalg.norm(E[:3, 3])), float(np.degrees(Rot.from_matrix(E[:3, :3]).magnitude()))
