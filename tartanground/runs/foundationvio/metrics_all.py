"""metrics_all.csv from ablation/<run>/ (tum_poses.csv + run_info.json) vs gt_tum_imu.txt. ATE main = SE(3) (Umeyama, no scale); Sim(3) only for the scale error."""
import sys, json, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/common")
import tg_metrics as M
from scipy.spatial.transform import Rotation as R
H = Path(__file__).parent
def load(p):
    a = np.loadtxt(p, comments="#"); T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, :3] = R.from_quat(a[:, 4:8]).as_matrix(); T[:, :3, 3] = a[:, 1:4]; return a[:, 0], T
tg, G0 = load(H / "input/P0000/gt_tum_imu.txt"); idx = {round(t, 6): i for i, t in enumerate(tg)}
LABEL = {"slam": "SLAM (IMU+GFM, loop closure)", "odom": "odometry (IMU+GFM)", "noimu_odom": "no IMU, odometry (GFM only)", "noimu_slam": "no IMU, SLAM (GFM only, loop closure)",
         "consumer_odom": "consumer IMU, odometry", "consumer_slam": "consumer IMU, SLAM"}
rows = []
for name in LABEL:
    d = H / "ablation" / name
    if not (d / "run_info.json").exists(): continue
    info = json.load(open(d / "run_info.json")); te, E = load(Path(info["result_path"]) / "tum_poses.csv"); G = G0[[idx[round(t, 6)] for t in te]]
    a = M.ate(E, G); Ea = (G[0] @ np.linalg.inv(E[0])) @ E; anch = M.ate(Ea, G)["anchored"]
    s, Rm, t = M.umeyama(E[:, :3, 3], G[:, :3, 3]); Er = E.copy(); Er[:, :3, :3] = Rm @ E[:, :3, :3]; re = M.rot_error_deg(Er, G)
    r1, r2 = M.rpe(E, G, 5), M.rpe(E, G, 10)
    rows.append(dict(run=name, description=LABEL[name], n_frames=len(E), ate_anchored_m=anch, ate_se3_m=a["se3"], rot_err_mean_deg=re.mean(), rot_err_median_deg=np.median(re), rot_err_max_deg=re.max(),
                     rpe1s_trans_rmse_m=r1["trans_rmse"], rpe1s_rot_mean_deg=r1["rot_mean_deg"], rpe2s_trans_rmse_m=r2["trans_rmse"], rpe2s_rot_mean_deg=r2["rot_mean_deg"],
                     sim3_scale=a["sim3_scale"], scale_error=a["sim3_scale"] - 1, ate_sim3_m_for_reference_only=a["sim3"], path_ratio=a["path_ratio"], final_drift_m=a["final_drift"],
                     runtime_total_s=info["total_wall_s"], runtime_batch_loop_s=info["loop_s"], gpu_peak_alloc_MB=info["gpu_peak_alloc_MB"], gpu_peak_reserved_MB=info["gpu_peak_reserved_MB"]))
df = pd.DataFrame(rows); df.to_csv(H / "metrics_all.csv", index=False, float_format="%.4f"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(df.drop(columns="description").round(3).to_string())
