"""DRS-VPT (zero-shot image <-> LiDAR scan registration). T0 = the known ground-truth extrinsic and the error metric the experiments will use."""
from pathlib import Path
import numpy as np, pytest
import tg_data as T, tg_geom as G, tg_metrics as M

@pytest.mark.geometry
@pytest.mark.parametrize("k", [0, 150, 300, 450])
def test_gt_extrinsic_reprojects_lidar_onto_the_depth_image(seq, k):
    """the GT T_cam_lidar (pure rotation R_CAM_LIDAR, zero translation) must put LiDAR depth within 10 cm of the rendered depth: this IS the registration ground truth"""
    P = G.lidar_to_cam(seq.lidar(k)); P = P[(P[:, 2] > 1) & (P[:, 2] < 30)]
    u = np.round(T.FX * P[:, 0] / P[:, 2] + T.CX).astype(int); v = np.round(T.FY * P[:, 1] / P[:, 2] + T.CY).astype(int)
    ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 640); z = seq.depth(k)[v[ok], u[ok]]
    assert ok.sum() > 300 and np.median(np.abs(z - P[ok, 2])) < 0.10

@pytest.mark.contract
def test_registration_error_metric_round_trips():
    Tg = np.eye(4); Tg[:3, :3] = T.R_CAM_LIDAR; assert M.registration_error(Tg, Tg) == (0.0, 0.0)
    from scipy.spatial.transform import Rotation as Rot
    Tp = Tg.copy(); Tp[:3, 3] = [0.3, 0, 0]; Tp[:3, :3] = Rot.from_rotvec([0, 0, np.radians(2)]).as_matrix() @ Tp[:3, :3]
    t, r = M.registration_error(Tp, Tg); assert abs(t - 0.3) < 0.02 and abs(r - 2.0) < 1e-6

@pytest.mark.gpu
def test_drs_vpt_environment_from_the_kitti_session_exists():
    p = Path(__file__).resolve().parents[2].parent / "slam_eval/.venv_drsvpt"
    if not p.exists(): pytest.skip("slam_eval/.venv_drsvpt not found (created by the KITTI DRS-VPT session)")
