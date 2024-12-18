"""IMU characterisation. The IMU is DERIVED from the ground-truth trajectory (paper: generated in post-processing), not a sensor model."""
import numpy as np, pytest
from scipy.spatial.transform import Rotation as Rot
import tg_geom as G
pytestmark = pytest.mark.imu

def test_imu_states_equal_ground_truth_at_camera_instants(seq, imu):
    P = seq.pose7(); m = 588
    assert np.abs(imu["pos_global"][::10][:m] - P[:m, :3]).max() < 1e-4
    assert np.abs(imu["ori_global"][::10][:m] - Rot.from_quat(P[:m, 3:7]).as_euler("xyz")).max() < 1e-4

def test_specific_force_is_body_frame_with_gravity_on_z(imu):
    assert np.abs(imu["acc"] - imu["acc_nograv_body"] - np.array([0, 0, -9.8])).max() < 1e-9

def test_orientation_is_yaw_only(seq, imu):
    assert np.abs(seq.pose7()[:, 3:5]).max() == 0 and np.abs(imu["gyro"][:, :2]).max() == 0     # no roll/pitch ever, although the robot climbs ~3.5 m

def test_gyro_is_noise_free_and_integrates_to_ground_truth(seq, imu, Twb):
    errs = []
    for k in range(0, 589 - 100, 100):
        R = Twb[k, :3, :3].copy()
        for j in range(k * 10, (k + 100) * 10): R = R @ Rot.from_rotvec(imu["gyro"][j] * 0.01).as_matrix()
        errs.append(np.degrees(Rot.from_matrix(Twb[k + 100, :3, :3].T @ R).magnitude()))
    assert max(errs) < 0.5       # measured 0.08 deg mean over 10 s: no noise, no bias random walk

def test_accelerometer_is_unrealistically_spiky(imu):
    """CHARACTERISATION (documents a defect): configured max acceleration is 2 m/s^2 but the derived accelerometer has 99th pct |a| ~ 36 m/s^2 and a start-up transient.
    If this fails the dataset was regenerated: re-run the IMU audit and every inertial experiment's conclusions."""
    a = np.linalg.norm(imu["acc_nograv_body"], axis=1); assert np.percentile(a, 99) > 10 and abs(imu["acc_nograv_body"][0, 2]) > 5
