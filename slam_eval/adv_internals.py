"""Instrumented re-run of the two hand-written baselines (same algorithms as run_slam.py, imported read-only) that records the
internals needed by the per-method videos. python3 adv_internals.py -> out_adv/internals.pkl, and checks poses == stored trajectories.
"""
import pickle, glob, time
import numpy as np, cv2, open3d as o3d
import adv_data as A
import run_slam as RS   # read-only: detect/track/triangulate/load_scan/K/T

drive = A.DRIVE

def stereo_vo_internals():
    Ls = sorted(glob.glob(str(drive / "image_00/data/*.png"))); Rs = sorted(glob.glob(str(drive / "image_01/data/*.png")))
    poses = [np.eye(4)]; frames = []; prev = None
    for i in range(len(Ls)):
        L = cv2.imread(Ls[i], 0); R = cv2.imread(Rs[i], 0); rec = None
        if prev is not None:
            pb, ok = RS.track(prev[0], L, prev[2]); obj, img = prev[3][ok].astype(np.float64), pb[ok].astype(np.float64)
            okp, rv, tv, idx = cv2.solvePnPRansac(obj, img, RS.K, None, iterationsCount=300, reprojectionError=1.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
            mask = np.zeros(len(obj), bool); reproj = np.nan
            if okp and idx is not None and len(idx) >= 10:
                idx = idx[:, 0]; rv, tv = cv2.solvePnPRefineLM(obj[idx], img[idx], RS.K, None, rv, tv); mask[idx] = True
                pr, _ = cv2.projectPoints(obj[idx], rv, tv, RS.K, None); reproj = float(np.median(np.linalg.norm(pr[:, 0] - img[idx], axis=1)))
                Tk = RS.T(cv2.Rodrigues(rv)[0], tv[:, 0])
            else: Tk = np.eye(4)
            poses.append(poses[-1] @ np.linalg.inv(Tk))
            rec = dict(p_prev=prev[2][ok], p_cur=pb[ok], X_prev=prev[3][ok], inlier=mask, ntracked=int(ok.sum()), ninl=int(mask.sum()), reproj=reproj, nkeypts=len(prev[2]))
        p, X = RS.triangulate(L, R); prev = (L, R, p, X)
        frames.append(dict(tri_p=p, tri_z=X[:, 2], **(rec or dict(p_prev=np.zeros((0, 2)), p_cur=np.zeros((0, 2)), X_prev=np.zeros((0, 3)), inlier=np.zeros(0, bool), ntracked=0, ninl=0, reproj=np.nan, nkeypts=0))))
    return np.array(poses), frames

def icp_internals(mode, window=10):
    fs = sorted(glob.glob(str(drive / "velodyne_points/data/*.bin"))); reg = o3d.pipelines.registration
    poses = [np.eye(4)]; scans = []; vel = np.eye(4); frames = []; rng = np.random.default_rng(0); ids = A.SCAN_IDS
    cap = lambda x, m: x if len(x) <= m else x[rng.permutation(len(x))[:m]]
    for i, f in enumerate(fs):
        sc = RS.load_scan(f); rec = None
        if i > 0:
            if mode == "scan2scan": tgt = scans[-1]; tgt_pose = poses[-1]
            else:
                tgt = o3d.geometry.PointCloud()
                for pj, pcj in zip(poses[-window:], scans[-window:]): tgt += o3d.geometry.PointCloud(pcj).transform(pj)
                tgt = tgt.voxel_down_sample(0.5); tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=30)); tgt_pose = np.eye(4)
            gap = int(ids[i] - ids[i - 1])  # scans can be missing (0009: 177-180): extrapolate the constant-velocity prior over the gap, as run_slam.lidar_odom does
            init = np.linalg.inv(tgt_pose) @ poses[-1] @ np.linalg.matrix_power(vel, gap)
            res = reg.registration_icp(sc, tgt, 1.0, init, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=50))
            new = tgt_pose @ res.transformation; vel = RS.per_step(np.linalg.inv(poses[-1]) @ new, gap); poses.append(new)
            s_pts = np.asarray(sc.points); t_pts = np.asarray(tgt.points)
            rec = dict(src_local=cap(s_pts, 15000).astype(np.float32), tgt_world=cap(t_pts @ tgt_pose[:3, :3].T + tgt_pose[:3, 3], 25000).astype(np.float32), tgt_pose=tgt_pose, init=init, final=res.transformation,
                       fitness=res.fitness, rmse=res.inlier_rmse, ncorr=len(res.correspondence_set), nsrc=len(s_pts), ntgt=len(t_pts))
        scans.append(sc)
        frames.append(rec or dict(src_local=cap(np.asarray(sc.points), 15000).astype(np.float32), tgt_world=np.zeros((0, 3), np.float32), tgt_pose=np.eye(4), init=np.eye(4), final=np.eye(4), fitness=np.nan, rmse=np.nan, ncorr=0, nsrc=len(sc.points), ntgt=0))
    return np.array(poses), frames

if __name__ == "__main__":
    out = {}; t0 = time.time()
    P, fr = stereo_vo_internals(); ref = np.load(A.OUT / "stereo_vo.npy"); print("stereo VO max pose diff vs stored: %.2e m (%.0fs)" % (np.abs(P[:, :3, 3] - ref[:, :3, 3]).max(), time.time() - t0)); out["vo"] = (P, fr)
    for mode, name in (("scan2submap", "icp_s2m"), ("scan2scan", "icp_s2s")):
        P, fr = icp_internals(mode); ref = np.load(A.OUT / f"lidar_{mode}.npy"); print(f"{name} max pose diff vs stored: %.2e m (%.0fs)" % (np.abs(P[:, :3, 3] - ref[:, :3, 3]).max(), time.time() - t0)); out[name] = (P, fr)
    pickle.dump(out, open(A.ADV / "internals.pkl", "wb")); print("wrote", A.ADV / "internals.pkl")
