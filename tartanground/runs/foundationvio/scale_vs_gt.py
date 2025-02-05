"""Per-batch metric-scale check: fused (final) path length inside each batch / GT path length of the same frames (1.0 = metric). -> scale_vs_gt.csv"""
import json, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).parent; gt = np.loadtxt(H / "input/P0000/gt_tum_imu.txt")[:, 1:4]; out = []
for n in ["slam", "odom", "noimu_odom", "noimu_slam", "consumer_odom", "consumer_slam"]:
    d = H / "ablation" / n
    if not (d / "run_info.json").exists(): continue
    P = np.loadtxt(Path(json.load(open(d / "run_info.json"))["result_path"]) / "tum_poses.csv", comments="#")[:, 1:4]; s = pd.read_csv(d / "scale_over_time.csv")
    for _, r in s.iterrows():
        a, b = int(r.first_img), int(r.last_img); pe = np.linalg.norm(np.diff(P[a:b + 1], axis=0), axis=1).sum(); pg = np.linalg.norm(np.diff(gt[a:b + 1], axis=0), axis=1).sum()
        out.append(dict(run=n, batch=int(r.batch), t_start=r.t_start, t_end=r.t_end, final_b2m_scale=r.final_b2m_scale, online_b2m_scale=r.get("online_b2m_scale"), est_path_m=pe, gt_path_m=pg, est_over_gt=pe / pg))
df = pd.DataFrame(out); df.to_csv(H / "scale_vs_gt.csv", index=False, float_format="%.4f")
print(df.groupby("run").est_over_gt.agg(["mean", "median", "min", "max"]).round(2))
for n in ["slam", "noimu_odom"]: print(n, df[df.run == n].est_over_gt.round(2).tolist())
