"""Own script: consumer-grade corrupted IMU copy of input/P0000 (common/tg_imu_noise PRESETS['consumer'], seed 0) + matching Kalibr chain."""
import sys, shutil, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/common")
import tg_imu_noise as N
src = Path(__file__).parent / "input/P0000"; dst = Path(__file__).parent / "input/P0000_consumer"; dst.mkdir(exist_ok=True)
for f in ["intrinsics.yaml", "kalibr_imucam_chain.yaml", "gt_tum_imu.txt", "gt_tum_cam.txt"]: shutil.copy(src / f, dst / f)
if not (dst / "images").exists(): (dst / "images").symlink_to(src / "images")
d = pd.read_csv(src / "imu.csv"); P = N.PRESETS["consumer"]
g, a = N.corrupt(d[["gx", "gy", "gz"]].to_numpy(), d[["ax", "ay", "az"]].to_numpy(), rate_hz=100.0, seed=0, **P)
d[["gx", "gy", "gz"]] = g; d[["ax", "ay", "az"]] = a; d.to_csv(dst / "imu.csv", index=False, float_format="%.9f")
(dst / "kalibr_imu_chain.yaml").write_text("imu0:\n" + "".join(f"  {k}: {v:.6e}\n" for k, v in dict(accelerometer_noise_density=P["acc_density"], accelerometer_random_walk=P["acc_rw"], gyroscope_noise_density=P["gyro_density"], gyroscope_random_walk=P["gyro_rw"]).items()) + "  update_rate: 1.000000e+02\n")
print(open(dst / "kalibr_imu_chain.yaml").read())
