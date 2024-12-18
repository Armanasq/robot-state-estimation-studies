"""TartanGround -> FoundationVIO input layout (V: repo README 'Custom dataset', foundation_vio/io/load.py as read by the repo reader).
  <dst>/images/<sec>_<nsec>.png      left camera (pinhole, monocular: FoundationVIO has no stereo path)
  <dst>/imu.csv                      timestamp_ns,gx,gy,gz,ax,ay,az   (gyro rad/s, accel = SPECIFIC FORCE incl. gravity, both in the body frame)
  <dst>/intrinsics.yaml              pinhole_intrinsics: [fu, fv, pu, pv]
  <dst>/kalibr_imucam_chain.yaml     cam0: T_cam_imu (4x4), intrinsics, resolution, timeshift_cam_imu
  <dst>/kalibr_imu_chain.yaml        noise densities / random walks (ASSUMED values: the dataset IMU is noise-free, see 00_data_audit; sweep them in E2)
  <dst>/gt_tum_imu.txt, gt_tum_cam.txt   ground truth as TUM 'ts tx ty tz qx qy qz qw' (T_world_body = IMU, T_world_cam = optical)
The exact YAML key spelling is validated at T1 (first real run), not yet exercised against the repo's parser.
Usage: python3 adapter.py <dst> [stride=1] [max_frames]"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import tg_data as T, tg_geom as G

NOISE = dict(accelerometer_noise_density=1e-2, accelerometer_random_walk=1e-4, gyroscope_noise_density=1e-3, gyroscope_random_walk=1e-5)

def _tum(path, ts, Tm):
    q = Rot.from_matrix(Tm[:, :3, :3]).as_quat()
    np.savetxt(path, np.c_[ts, Tm[:, :3, 3], q], fmt="%.9f")

def export(dst, stride=1, max_frames=None):
    dst = Path(dst); (dst / "images").mkdir(parents=True, exist_ok=True); seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7())
    ids = seq.frame_ids[::stride][:max_frames]
    for k in ids:
        s, ns = T.stamp(seq.t[k]); link = dst / "images" / f"{s}_{ns:09d}.png"; src = seq.root / f"image_lcam_front/image_lcam_front/{k:06d}_lcam_front.png"
        if not link.exists(): link.symlink_to(src)
    imu = seq.imu(); t_end = seq.t[ids[-1]]; m = seq.imu_t <= t_end + 1e-9
    rows = np.c_[np.round(seq.imu_t[m] * 1e9).astype(np.int64), imu["gyro"][m], G.specific_force_body(imu)[m]]
    with open(dst / "imu.csv", "w") as f:
        f.write("timestamp_ns,gx,gy,gz,ax,ay,az\n")
        for r in rows: f.write(f"{int(r[0])}," + ",".join(f"{v:.9f}" for v in r[1:]) + "\n")
    (dst / "intrinsics.yaml").write_text(f"pinhole_intrinsics: [{T.FX}, {T.FY}, {T.CX}, {T.CY}]\n")
    Tci = np.eye(4); Tci[:3, :3] = G.R_CB            # points: p_cam = T_cam_imu p_imu (IMU frame = body, no lever arm)
    (dst / "kalibr_imucam_chain.yaml").write_text("cam0:\n  T_cam_imu: " + str(Tci.tolist()) + f"\n  intrinsics: [{T.FX}, {T.FY}, {T.CX}, {T.CY}]\n  resolution: [{T.IMG_W}, {T.IMG_H}]\n  camera_model: pinhole\n  distortion_model: none\n  distortion_coeffs: []\n  timeshift_cam_imu: 0.0\n")
    (dst / "kalibr_imu_chain.yaml").write_text("imu0:\n" + "".join(f"  {k}: {v}\n" for k, v in NOISE.items()) + f"  update_rate: {T.IMU_HZ}\n")
    _tum(dst / "gt_tum_imu.txt", seq.t[ids], Twb[ids]); _tum(dst / "gt_tum_cam.txt", seq.t[ids], G.T_world_cam(Twb)[ids])
    return dst

if __name__ == "__main__":
    export(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, int(sys.argv[3]) if len(sys.argv) > 3 else None)
