"""Reconstruction error vs the OFFICIAL TartanGround RGB cloud (tg_gt.reference(12,'world')), clouds aligned with the SE(3) (NO scale) fitted to the trajectory (est->GT, Umeyama on positions).
accuracy@tau = % of (5 cm voxel-downsampled) estimated points within tau of the reference; completeness@tau = % of reference points within tau of the estimate, over the reference subset within
5 m of the GT positions of the frames used (= what the 5 m export range can possibly cover). Writes ablation/<run>/recon.json; python recon_metrics.py <run> [<run>...]"""
import sys, json, glob, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/common")
import tg_metrics as M, tg_gt, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
H = Path(__file__).parent
def traj(p):
    a = np.loadtxt(p, comments="#"); return a[:, 0], a[:, 1:4]
tg, Pg = traj(H / "input/P0000/gt_tum_imu.txt"); idx = {round(t, 6): i for i, t in enumerate(tg)}
REF = tg_gt.reference(12.0, "world")
for name in sys.argv[1:]:
    d = H / "ablation" / name; info = json.load(open(d / "run_info.json")); rd = Path(info["result_path"]); te, Pe = traj(rd / "tum_poses.csv"); Pgt = Pg[[idx[round(t, 6)] for t in te]]
    s, Rm, t = M.umeyama(Pe, Pgt)                                    # SE(3), scale fixed to 1
    pts = []
    for f in sorted(glob.glob(str(rd / "slam_clouds_downsampled/*.ply"))):
        pc = o3d.io.read_point_cloud(f).voxel_down_sample(0.05); pts.append(np.asarray(pc.points))
    X = np.concatenate(pts) @ Rm.T + t; pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); X = np.asarray(pc.voxel_down_sample(0.05).points)
    near = cKDTree(Pgt).query(REF)[0] < 5.0; R5 = REF[near]
    da = cKDTree(REF).query(X)[0]; dc = cKDTree(X).query(R5)[0]
    out = dict(n_est_points=len(X), n_ref_points_5m=int(near.sum()), acc_mean_m=float(da.mean()), acc_median_m=float(np.median(da)),
               acc_at_5cm=float((da < .05).mean() * 100), acc_at_10cm=float((da < .10).mean() * 100), comp_at_5cm=float((dc < .05).mean() * 100), comp_at_10cm=float((dc < .10).mean() * 100), comp_median_m=float(np.median(dc)))
    json.dump(out, open(d / "recon.json", "w"), indent=1); print(name, {k: round(v, 3) for k, v in out.items()})
