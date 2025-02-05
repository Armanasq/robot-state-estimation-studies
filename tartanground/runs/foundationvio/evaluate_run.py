"""python evaluate_run.py <run_dir> <out_metrics.json> : tum_poses.csv (T_world_imu, gravity-aligned z-up world) vs gt_tum_imu.txt (body-NED)."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/common")
import tg_metrics as M
from scipy.spatial.transform import Rotation as R
GT = Path(__file__).parent / "input/P0000/gt_tum_imu.txt"
def load(p):
    a = np.loadtxt(p, comments="#"); T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, :3] = R.from_quat(a[:, 4:8]).as_matrix(); T[:, :3, 3] = a[:, 1:4]; return a[:, 0], T
te, E = load(Path(sys.argv[1]) / "tum_poses.csv"); tg, G = load(GT)
idx = {round(t, 6): i for i, t in enumerate(tg)}; sel = [idx[round(t, 6)] for t in te]; G = G[sel]
A = G[0] @ np.linalg.inv(E[0]); Ea = A @ E            # anchored = first-pose-aligned
out = dict(n_frames=len(E), duration_s=float(te[-1] - te[0]), gt_path_m=M.path_length(G), est_path_m=M.path_length(E),
           ate=M.ate(Ea, G), rpe_delta10=M.rpe(Ea, G, 10), rpe_delta1=M.rpe(Ea, G, 1), rot_err_deg_after_first_pose_anchor_mean=float(M.rot_error_deg(Ea, G).mean()),
           note="est = T_world_imu; ate.anchored = first-pose alignment, se3/sim3 = Umeyama on positions; rpe delta in frames at 5 Hz (10 = 2 s)")
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
